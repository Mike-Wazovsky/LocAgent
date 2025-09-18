import argparse
import logging
import os
import sys
from pathlib import Path

import plugins.location_tools.repo_ops.repo_ops as repo_ops

from dependency_graph.build_graph import VERSION as GRAPH_VERSION
from plugins.location_tools.repo_ops.repo_ops import my_set_current_issue
from run_one_project import _build_single_repo_graph, _guess_instance_id, _build_single_repo_bm25


def _ensure_dir_env(var_name: str, default_path: Path) -> str:
    """
    If override is provided — use it and create the directory.
    Otherwise: read from ENV; if empty — use the default path.
    """
    path = os.environ.get(var_name)
    if not path:
        os.environ[var_name] = str(default_path)
        path = str(default_path)
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def setup_env_vars() -> None:
    """
    Configure environment variables for index locations.
    """
    os.environ["BM25_INDEX_DIR"] = str(Path("index_data") / "local_run" / "BM25_index")
    os.environ["GRAPH_INDEX_DIR"] = "swe-bench-indexes"


def main() -> int:
    # Logs to stderr
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )

    parser = argparse.ArgumentParser(description="Run tool search_code_snippets")
    parser.add_argument("--repo_dir", required=True, help="Absolute path to the local repository")
    parser.add_argument("--force_rebuild_graph", action="store_true", help="Rebuild graph index even if file exists")

    parser.add_argument("--model", required=False, default="gpt-4o", help="Model name compatible with litellm")
    parser.add_argument("--timeout_sec", type=int, default=900)
    parser.add_argument("--stdout_only", action="store_true")

    # --- CLI for search_code_snippets ---
    # Repeatable flag: can be specified multiple times -> list[str]
    parser.add_argument(
        "--search-term",
        dest="search_terms",
        action="append",
        default=None,
        help="Search term. Can be repeated multiple times. "
             "Format supports 'file_path[:QualifiedName]' or just a keyword.",
    )
    # Similarly for line numbers
    parser.add_argument(
        "--line-num",
        dest="line_nums",
        type=int,
        action="append",
        default=None,
        help="Line number (int) to extract snippets from. Can be repeated.",
    )
    # File filter or glob pattern; required if line_nums are given
    parser.add_argument(
        "--file-path-or-pattern",
        dest="file_path_or_pattern",
        default="**/*.py",
        help="Exact file path or glob pattern (default: '**/*.py'). "
             "If --line-num is provided, this must be a single file path.",
    )

    setup_env_vars()

    # Instance ID (otherwise guessed automatically)
    parser.add_argument("--instance_id", required=False, default=None)

    args = parser.parse_args()

    # Reduce logging noise if stdout-only is requested
    if args.stdout_only:
        logging.getLogger().setLevel(logging.ERROR)

    # Validate repository path
    repo_dir = Path(args.repo_dir).expanduser().resolve()
    if not repo_dir.exists():
        logging.error(f"repo_dir does not exist: {repo_dir}")
        return 2
    if not repo_dir.is_absolute():
        logging.error("repo_dir must be absolute")
        return 2

    graph_dir_path = _ensure_dir_env("GRAPH_INDEX_DIR", Path("index_data") / "local_run" / f"graph_index_{GRAPH_VERSION}")
    bm25_dir_path  = _ensure_dir_env("BM25_INDEX_DIR", Path("index_data") / "local_run" / "BM25_index")
    logging.info("GRAPH_INDEX_DIR=%s", graph_dir_path)
    logging.info("BM25_INDEX_DIR=%s", bm25_dir_path)

    graph_dir = Path(graph_dir_path)
    # Pass graph dir to the repo_ops context
    repo_ops.MY_OWN_DP_GRAPH = graph_dir

    # Init instance_id and build indexes for it
    instance_id = args.instance_id or _guess_instance_id(str(repo_dir))

    # Build graph index
    try:
        _build_single_repo_graph(repo_dir, graph_dir, instance_id, force_rebuild=args.force_rebuild_graph)
    except Exception:
        return 4

    # Build BM25 index
    try:
        _build_single_repo_bm25(
            repo_dir=repo_dir,
            bm25_dir=Path(bm25_dir_path),
            instance_id=instance_id,
            staging_root=None,  # use default: index_data/local_run/repos
            num_processes=1,    # single local repo is enough
            timeout_sec=1800,
        )
    except Exception as e:
        logging.exception("BM25 build failed: %s", e)
        return 5

    my_set_current_issue(instance_id, str(repo_dir))

    # Run search_code_snippets with CLI arguments
    try:
        result = repo_ops.search_code_snippets(
            search_terms=args.search_terms,
            line_nums=args.line_nums,
            file_path_or_pattern=args.file_path_or_pattern,
        )
    except Exception as e:
        logging.exception("search_code_snippets failed: %s", e)
        return 6

    # Print results to stdout; logs remain on stderr
    if result is not None:
        print(result, end="" if str(result).endswith("\n") else "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())