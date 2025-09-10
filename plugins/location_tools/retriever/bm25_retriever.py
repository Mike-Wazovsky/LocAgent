# plugins/location_tools/retriever/bm25_retriever.py
import os
import fnmatch
import mimetypes
from pathlib import Path
from typing import Dict, Optional, List

import Stemmer
from llama_index.core import SimpleDirectoryReader, Document
from llama_index.core.node_parser import SimpleFileNodeParser

# BM25Retriever: поддержим старый/новый layout пакета
try:
    from llama_index.retrievers.bm25 import BM25Retriever  # стабильный путь для многих версий
except ImportError:
    from llama_index.core.retrievers import BM25Retriever  # fallback на core (если доступно)

# SimpleDocumentStore: тоже подстрахуемся
try:
    from llama_index.core.storage.docstore import SimpleDocumentStore
except ImportError:
    from llama_index.storage.docstore import SimpleDocumentStore

from repo_index.index.epic_split import EpicSplitter

from dependency_graph import RepoEntitySearcher
from dependency_graph.traverse_graph import is_test_file
from dependency_graph.build_graph import (
    NODE_TYPE_DIRECTORY,
    NODE_TYPE_FILE,
    NODE_TYPE_CLASS,
    NODE_TYPE_FUNCTION,
)

NTYPES = [
    NODE_TYPE_DIRECTORY,
    NODE_TYPE_FILE,
    NODE_TYPE_FUNCTION,
    NODE_TYPE_CLASS,
]


# ---------------- NEW: robust relpath factory ----------------
def _file_metadata_func_factory(repo_real: str):
    repo_real_path = Path(repo_real).resolve()

    def _file_metadata_func(file_path: str) -> Dict:
        # приводим всё к realpath
        fp_real = Path(file_path).resolve()
        try:
            rel = fp_real.relative_to(repo_real_path)
        except Exception:
            # если вдруг не вложен (симлинки/монты) — делаем os.path.relpath
            rel = Path(os.path.relpath(str(fp_real), str(repo_real_path)))

        rel_str = str(rel)
        test_patterns = ["**/test/**", "**/tests/**", "**/test_*.py", "**/*_test.py"]
        category = "test" if any(fnmatch.fnmatch(rel_str, p) for p in test_patterns) else "implementation"
        return {
            "file_path": rel_str,
            "file_name": os.path.basename(rel_str),
            "file_type": mimetypes.guess_type(rel_str)[0],
            "category": category,
        }
    return _file_metadata_func
# ------------------------------------------------------------


def build_code_retriever_from_repo(
    repo_path: str,
    similarity_top_k: int = 10,
    min_chunk_size: int = 100,
    chunk_size: int = 500,
    max_chunk_size: int = 2000,
    hard_token_limit: int = 2000,
    max_chunks: int = 200,
    persist_path: Optional[str] = None,
    show_progress: bool = False,
):
    """
    Строим BM25 по исходникам. Критично: единый realpath у reader/epic_splitter + ровно один аргумент для BM25.
    Есть фолбэк, если EpicSplitter вернул 0 узлов.
    """
    # единая "истина" по пути репозитория
    repo_real = str(Path(repo_path).resolve())
    persist_dir: Optional[Path] = Path(persist_path).resolve() if persist_path else None

    # ВЕТКА ЗАГРУЗКИ: persist уже есть
    if persist_dir and persist_dir.exists() and any(persist_dir.iterdir()):
        return BM25Retriever.from_persist_dir(str(persist_dir))

    # Ридер — тоже на realpath
    reader = SimpleDirectoryReader(
        input_dir=repo_real,
        exclude=["**/test/**", "**/tests/**", "**/test_*.py", "**/*_test.py"],
        file_metadata=_file_metadata_func_factory(repo_real),
        filename_as_id=True,
        required_exts=[".py"],
        recursive=True,
    )
    docs = reader.load_data()
    print(f"[bm25] loaded documents: {len(docs)} from {repo_real}")
    if not docs:
        raise RuntimeError(f"No documents found under {repo_real} after filters")

    # Пытаемся эпично порезать
    splitter = EpicSplitter(
        min_chunk_size=min_chunk_size,
        chunk_size=chunk_size,
        max_chunk_size=max_chunk_size,
        hard_token_limit=hard_token_limit,
        max_chunks=max_chunks,
        repo_path=repo_real,  # ВАЖНО: тот же realpath, что и в reader/metadata
    )
    nodes = splitter.get_nodes_from_documents(docs, show_progress=show_progress) or []
    print(f"[bm25] epic nodes: {len(nodes)}")

    # ---- ФОЛБЭК на простой парсер, если EpicSplitter вернул 0 ----
    if not nodes:
        print("[bm25] EpicSplitter produced 0 nodes — fallback to SimpleFileNodeParser")
        simple_parser = SimpleFileNodeParser()
        nodes = simple_parser.get_nodes_from_documents(docs) or []
        print(f"[bm25] fallback nodes: {len(nodes)}")
        if not nodes:
            raise RuntimeError("Both EpicSplitter and SimpleFileNodeParser produced 0 nodes")

    # Строим docstore и передаём РОВНО docstore в BM25
    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)

    retriever = BM25Retriever.from_defaults(
        docstore=docstore,
        similarity_top_k=similarity_top_k,
        stemmer=Stemmer.Stemmer("english"),
        language="english",
    )

    if persist_dir:
        persist_dir.mkdir(parents=True, exist_ok=True)
        retriever.persist(str(persist_dir))

    return retriever


def build_retriever_from_persist_dir(path: str):
    return BM25Retriever.from_persist_dir(path)


def build_module_retriever_from_graph(
    graph_path: Optional[str] = None,
    entity_searcher: Optional[RepoEntitySearcher] = None,
    search_scope: str = "all",  # {'function','class','file','all'}
    similarity_top_k: int = 10,
):
    assert search_scope in NTYPES or search_scope == "all"
    assert graph_path or isinstance(entity_searcher, RepoEntitySearcher)

    if graph_path:
        import pickle
        G = pickle.load(open(graph_path, "rb"))
        entity_searcher = RepoEntitySearcher(G)
    else:
        G = entity_searcher.G

    selected_nodes: List[dict] = []
    for nid in G:
        if is_test_file(nid):
            continue
        ndata = entity_searcher.get_node_data([nid])[0]
        ndata["nid"] = nid
        if search_scope == "all":
            selected_nodes.append(ndata)
        elif ndata["type"] == search_scope:
            selected_nodes.append(ndata)

    splitter = SimpleFileNodeParser()
    documents = [Document(text=t["nid"]) for t in selected_nodes]
    nodes = splitter.get_nodes_from_documents(documents)

    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)

    retriever = BM25Retriever.from_defaults(
        docstore=docstore,
        similarity_top_k=similarity_top_k,
        stemmer=Stemmer.Stemmer("english"),
        language="english",
    )
    return retriever
