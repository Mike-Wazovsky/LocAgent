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

    parser = argparse.ArgumentParser(description="Run tool explore_graph_structure")
    parser.add_argument("--repo_dir", required=True, help="Absolute path to the local repository")
    parser.add_argument("--force_rebuild_graph", action="store_true", help="Rebuild graph index even if file exists")

    parser.add_argument("--timeout_sec", type=int, default=900)
    parser.add_argument("--stdout_only", action="store_true")

    # --- CLI for explore_graph_structure ---
    parser.add_argument(
        "--start-entity",
        dest="start_entities",
        action="append",
        required=True,
        help="Starting entity for traversal. Repeatable. Format: 'file_path[:QualifiedName]' or just 'file_path'.",
    )
    parser.add_argument(
        "--direction",
        choices=["upstream", "downstream", "both"],
        default="downstream",
        help="Traversal direction in the dependency graph (default: downstream).",
    )
    parser.add_argument(
        "--traversal-depth",
        dest="traversal_depth",
        type=int,
        default=1,
        help="Max traversal depth (-1 for unlimited). Default: 1.",
    )
    parser.add_argument(
        "--entity-type",
        dest="entity_type_filter",
        action="append",
        default=None,
        help="Entity type filter (repeat to add multiple): 'class', 'function', 'file', 'directory'.",
    )
    parser.add_argument(
        "--dependency-type",
        dest="dependency_type_filter",
        action="append",
        default=None,
        help="Dependency type filter (repeat to add multiple): 'contains', 'imports', 'invokes', 'inherits'.",
    )

    # Instance ID (otherwise guessed automatically)
    parser.add_argument("--instance_id", required=False, default=None)

    setup_env_vars()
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
    bm25_dir_path = _ensure_dir_env("BM25_INDEX_DIR", Path("index_data") / "local_run" / "BM25_index")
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

    # Build BM25 index (kept for consistency)
    try:
        _build_single_repo_bm25(
            repo_dir=repo_dir,
            bm25_dir=Path(bm25_dir_path),
            instance_id=instance_id,
            staging_root=None,
            num_processes=1,
            timeout_sec=1800,
        )
    except Exception as e:
        logging.exception("BM25 build failed: %s", e)
        return 5

    my_set_current_issue(instance_id, str(repo_dir))

    # Run explore_graph_structure with CLI arguments
    try:
        result = repo_ops.explore_graph_structure(
            start_entities=args.start_entities,
            direction=args.direction,
            traversal_depth=args.traversal_depth,
            entity_type_filter=args.entity_type_filter,
            dependency_type_filter=args.dependency_type_filter,
        )
    except Exception as e:
        logging.exception("explore_graph_structure failed: %s", e)
        return 6

    # Print results to stdout; logs remain on stderr
    if result is not None:
        print(result, end="" if str(result).endswith("\n") else "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
