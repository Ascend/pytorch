"""
Collect all test cases and split into shards.

This script runs in prepare job (once) to:
1. Discover test files by type (distributed/regular)
2. Collect all test cases via pytest --collect-only
3. Split cases evenly into N shards
4. Output shard JSON files for each type
5. Save collection error logs for failed files

Usage:
    python collect_all_cases.py \
        --test-dir /path/to/pytorch/test \
        --hw-classification ACCELERATOR \
        --distributed-shards 2 \
        --regular-shards 5 \
        --output-dir /path/to/output \
        --error-log-dir /path/to/error_logs \
        --parallel 16
"""

import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import yaml
except ImportError:
    yaml = None

# pt 禁测清单动态转换匹配器(同目录); 缺失时降级为不启用, 不影响既有流程
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from pt_disabled_matcher import PtDisabledMatcher
except ImportError:  # pragma: no cover
    PtDisabledMatcher = None

# @runIfVersion 收集期过滤(同目录); 缺失时降级为不启用, 不影响既有流程
try:
    import version_mark_filter
except ImportError:  # pragma: no cover
    version_mark_filter = None


# ==============================================================================
# Category Configuration Loading
# ==============================================================================


def load_categories_config(config_path: Optional[str]) -> Tuple[Dict[str, Dict], List[str]]:
    """Load category-driven configuration from YAML.

    Supports two formats:

    **New format** (category-driven):
        exclude:
          - test/cpython
          - test/quantization/core/experimental
        categories:
          core:
            workers: 32
            execution: concurrent
            files: [...]
          distributed:
            workers: 1
            execution: serial
            files: [...]

    **Legacy format** (flat whitelist, backward compatible):
        whitelist: [...]
        blacklist: []

    For the legacy format, files are split into "distributed" (paths
    starting with ``test/distributed/``) and "regular" (everything else)
    to preserve existing behaviour.

    Returns:
        Tuple of (categories_dict, exclude_list).
        categories_dict maps category name to {files, paths, workers, execution}.
        exclude_list is a list of directory/file paths to skip entirely.
    """
    if not config_path:
        raise ValueError("No config path provided; cannot load categories.")

    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")

    raw = p.read_text(encoding="utf-8")

    if yaml is not None:
        data = yaml.safe_load(raw) or {}
    else:
        raise RuntimeError("PyYAML is required for category config parsing.")

    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML object, got {type(data).__name__}")

    # New format: categories key present
    if "categories" in data:
        exclude_list = []
        raw_exclude = data.get("exclude", [])
        if isinstance(raw_exclude, list):
            exclude_list = [str(e).rstrip("/") for e in raw_exclude if isinstance(e, str) and e.strip()]
        elif raw_exclude:
            print(f"  WARNING: 'exclude' must be a list, got {type(raw_exclude).__name__}; ignoring", file=sys.stderr)

        result = {}
        for cat_name, cat_cfg in data["categories"].items():
            if not isinstance(cat_cfg, dict):
                raise ValueError(
                    f"Category '{cat_name}' must be a dict, got {type(cat_cfg).__name__}"
                )
            files = cat_cfg.get("files", [])
            if not isinstance(files, list):
                raise ValueError(
                    f"Category '{cat_name}' files must be a list, got {type(files).__name__}"
                )
            result[cat_name] = {
                "files": list(dict.fromkeys(files)),  # deduplicate
                "paths": cat_cfg.get("paths", []),
                "workers": int(cat_cfg.get("workers", 32)),
                "execution": cat_cfg.get("execution", "concurrent"),
                "runner": cat_cfg.get("runner", "linux-aarch64-a3-8"),
            }
            if not isinstance(result[cat_name]["paths"], list):
                raise ValueError(
                    f"Category '{cat_name}' paths must be a list, got "
                    f"{type(result[cat_name]['paths']).__name__}"
                )
        return result, exclude_list

    # Legacy format: flat whitelist
    if "whitelist" in data:
        whitelist = data.get("whitelist", [])
        if whitelist is None:
            # case_paths_ci.yml declares "whitelist:" with no value when the
            # intent is "scan all"; YAML parses that as None.
            whitelist = []
        if not isinstance(whitelist, list):
            raise ValueError("Expected 'whitelist' to be a list")
        dist_files = [f for f in whitelist if f.startswith("test/distributed/")]
        reg_files = [f for f in whitelist if not f.startswith("test/distributed/")]
        result = {}
        if dist_files:
            result["distributed"] = {
                "files": dist_files,
                "workers": 1,
                "execution": "serial",
            }
        if reg_files:
            result["regular"] = {
                "files": reg_files,
                "workers": 32,
                "execution": "concurrent",
            }
        return result, []

    raise ValueError(
        f"Unknown config format in {p}: expected 'categories' or 'whitelist' key"
    )


def classify_files_full_scan(
    all_files: List[str],
    categories: Dict[str, Dict],
    exclude: Optional[List[str]] = None,
) -> Dict[str, List[str]]:
    """Classify scanned files into categories using 3-pass first-match-wins.

    Ported from v3/shard_test_files.py. Used when --full-scan is active:
    the config's files/paths act as classification rules, not a whitelist.

    Excluded files (from top-level ``exclude`` config key) are removed
    before classification begins.  Each exclude entry is matched as:
      - Directory prefix: ``test/cpython`` matches ``test/cpython/...``
      - Exact file:       ``test/foo/test_bar.py`` matches only that file

    Pass 1 — files:  exact file match across all categories (first match wins)
    Pass 2 — paths:  directory prefix match for remaining files
    Pass 3 — others: catch-all for any unmatched test_*.py

    Args:
        all_files: List of test file paths (e.g. ["test/nn/test_foo.py", ...])
        categories: Dict from load_categories_config, each with files/paths.
        exclude: Optional list of directory/file paths to skip entirely.

    Returns:
        Dict mapping category name -> sorted list of file paths.
    """
    classified: Dict[str, List[str]] = {name: [] for name in categories}
    working_set = set(all_files)

    # Pre-pass: remove excluded files
    if exclude:
        excluded_count = 0
        for pattern in exclude:
            prefix = pattern.rstrip("/") + "/"
            to_remove = {f for f in working_set if f.startswith(prefix) or f == pattern}
            working_set -= to_remove
            excluded_count += len(to_remove)
        if excluded_count:
            print(f"  [exclude] Removed {excluded_count} files matching {len(exclude)} exclude patterns")

    # Pass 1: exact file match (first category wins)
    for cat_name, cat_cfg in categories.items():
        for f in cat_cfg.get("files", []):
            if f in working_set:
                classified[cat_name].append(f)
                working_set.discard(f)

    # Pass 2: directory prefix match
    for cat_name, cat_cfg in categories.items():
        for dir_path in cat_cfg.get("paths", []):
            prefix = dir_path.rstrip("/") + "/"
            remaining = list(working_set)
            for f in remaining:
                if f.startswith(prefix):
                    classified[cat_name].append(f)
                    working_set.discard(f)

    # Pass 3: catch-all into 'others' category
    if "others" in classified and working_set:
        classified["others"].extend(sorted(working_set))
        working_set.clear()
    elif working_set:
        print(f"  WARNING: {len(working_set)} files unclassified "
              f"(no 'others' category in config)", file=sys.stderr)
        for f in sorted(working_set)[:10]:
            print(f"    {f}", file=sys.stderr)
        if len(working_set) > 10:
            print(f"    ... and {len(working_set) - 10} more", file=sys.stderr)

    for cat_name in classified:
        classified[cat_name].sort()

    return classified


# ==============================================================================
# Skip List Loading & Filtering
# ==============================================================================


def _normalize_nodeid(nodeid: str) -> str:
    """Normalize a nodeid by stripping the leading 'test/' prefix to match pytest's format under the test directory."""
    if nodeid.startswith("test/"):
        return nodeid[len("test/"):]
    return nodeid


def load_skip_list(skip_list_paths) -> Dict[str, Dict]:
    """Load skip list(s) and return a dict of nodeid -> metadata.

    Accepts a single path string, None, or a list of path strings.
    Multiple files are merged (first occurrence wins, no overwrite).

    Supports four formats per file:
      - JSONL (.jsonl): line 1 is {"_meta": {...}}, subsequent lines are
        {"nodeid": "...", "reason": "..."}.  Both nodeid and reason are kept.
      - JSON object with "skip_nodeids" key: {"skip_nodeids": ["nodeid1", ...]}
        Only nodeids are consumed; metadata has no reason.
      - JSON array: ["nodeid1", ...]
        Only nodeids are consumed; metadata has no reason.
      - JSON object with nodeid keys (disabled/running-skip format):
        {"nodeid1": {"category": "...", "reason": "...", "issue": ""}, ...}
        The full value dict is kept as metadata.

    Each metadata dict includes a "source" key set to the filename.

    Returns empty dict if path is None, file not found, or empty.
    Never raises — all errors fall back to empty dict with a warning so
    that collection proceeds normally (backward compatible).
    """
    if not skip_list_paths:
        return {}

    if isinstance(skip_list_paths, str):
        skip_list_paths = [skip_list_paths]

    skip_dict: Dict[str, Dict] = {}
    for path in skip_list_paths:
        single = _load_skip_list_single(path)
        for nodeid, meta in single.items():
            norm = _normalize_nodeid(nodeid)
            if norm not in skip_dict:
                skip_dict[norm] = meta
    return skip_dict


def _load_skip_list_single(skip_list_path: str) -> Dict[str, Dict]:
    """Load a single skip list file and return {nodeid: metadata_dict}."""
    p = Path(skip_list_path)
    if not p.exists():
        print(f"  WARNING: skip list file not found: {p}, skipping filter")
        return {}

    if p.suffix == ".jsonl":
        return _load_skip_list_jsonl(p)

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        print(f"  WARNING: Failed to load skip list {p}: {e}")
        return {}

    if isinstance(data, dict):
        if "skip_nodeids" in data:
            nodeids = data["skip_nodeids"]
            if not isinstance(nodeids, list):
                print(f"  WARNING: 'skip_nodeids' is not a list in {p}")
                return {}
            result = {}
            for n in nodeids:
                if isinstance(n, str) and n:
                    result[n] = {"source": p.name}
            print(f"  Loaded skip list: {len(result)} nodeids from {p}")
            return result
        else:
            result = {}
            for key, val in data.items():
                if not isinstance(key, str) or not key:
                    continue
                meta = dict(val) if isinstance(val, dict) else {}
                meta["source"] = p.name
                result[key] = meta
            print(f"  Loaded skip list: {len(result)} nodeids from {p}")
            return result
    elif isinstance(data, list):
        result = {}
        for n in data:
            if isinstance(n, str) and n:
                result[n] = {"source": p.name}
        print(f"  Loaded skip list: {len(result)} nodeids from {p}")
        return result
    else:
        print(f"  WARNING: skip list JSON is neither object nor array: {p}")
        return {}


def _load_skip_list_jsonl(p: Path) -> Dict[str, Dict]:
    """Load a JSONL skip list (one JSON object per line).

    Line 1 is expected to be a ``{"_meta": {...}}`` metadata record and is
    skipped.  Every subsequent line must be a JSON object with at least a
    ``nodeid`` key; the ``reason`` key (if present) is preserved.
    """
    skip_dict: Dict[str, Dict] = {}
    meta_seen = False
    try:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict) and "_meta" in obj:
                    meta_seen = True
                    continue
                nodeid = obj.get("nodeid") if isinstance(obj, dict) else None
                if isinstance(nodeid, str) and nodeid:
                    meta = {"source": p.name}
                    if isinstance(obj, dict) and "reason" in obj:
                        meta["reason"] = obj["reason"]
                    skip_dict[nodeid] = meta
    except (json.JSONDecodeError, OSError) as e:
        print(f"  WARNING: Failed to load JSONL skip list {p}: {e}")
        return {}

    print(f"  Loaded skip list: {len(skip_dict)} nodeids from {p}"
          f"{' (meta line found)' if meta_seen else ''}")
    return skip_dict


def load_disabled_methods(path: Optional[str]) -> Dict[str, Dict]:
    """Load a method-level disabled list for prefix (startswith) matching.

    Each nodeid key is a base method name (without the parametrization
    suffix).  Collected nodeids whose normalized form starts with one of
    these keys are matched, which covers all underscore-suffixed
    parametrized variants (e.g. ``test_foo`` matches ``test_foo_batch_size_8_...``).

    Returns {method_key: {"source": ..., "reason": ...}} with the 'test/'
    prefix stripped from each key.
    """
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        print(f"  WARNING: disabled methods file not found: {p}, skipping method filter")
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        print(f"  WARNING: Failed to load disabled methods {p}: {e}")
        return {}

    result: Dict[str, Dict] = {}
    if isinstance(data, dict):
        for key, val in data.items():
            if not isinstance(key, str) or not key or key.startswith("_"):
                continue
            meta = {"source": p.name}
            if isinstance(val, str):
                meta["reason"] = val
            elif isinstance(val, dict):
                meta.update(val)
                meta["source"] = p.name
            result[_normalize_nodeid(key)] = meta
    elif isinstance(data, list):
        for key in data:
            if isinstance(key, str) and key and not key.startswith("_"):
                result[_normalize_nodeid(key)] = {"source": p.name}

    print(f"  Loaded disabled methods: {len(result)} method-level prefixes from {p}")
    return result


def filter_skipped_cases(
    cases: List[Dict],
    skip_dict: Dict[str, Dict],
    method_skip: Optional[Dict[str, Dict]] = None,
) -> Tuple[List[Dict], List[Dict]]:
    """Remove cases matching the skip dict (exact) or method-level keys (prefix).

    Returns a tuple of (filtered_cases, skipped_cases).
    skipped_cases entries include: nodeid, file, skip_reason,
    skip_category, skip_source.

    skip_dict entries match by exact nodeid; method_skip entries match by
    startswith prefix to cover all parametrized variants of a method.

    Prints before/after counts. If both are empty, returns (cases, [])
    unchanged (zero overhead, backward compatible).
    """
    if not skip_dict and not method_skip:
        return cases, []

    filtered = []
    skipped = []
    for c in cases:
        nodeid = _normalize_nodeid(c.get("nodeid", ""))
        meta = skip_dict.get(nodeid)
        if meta is None and method_skip:
            for method_key, method_meta in method_skip.items():
                if nodeid.startswith(method_key):
                    meta = method_meta
                    break
        if meta is not None:
            skipped.append({
                "nodeid": nodeid,
                "file": c.get("file", ""),
                "skip_reason": str(meta.get("reason") or "").strip() or "no reason provided",
                "skip_category": meta.get("category", ""),
                "skip_source": meta.get("source", ""),
            })
        else:
            filtered.append(c)

    print(f"  Skip list filter: {len(cases)} -> {len(filtered)} cases "
          f"(removed {len(skipped)})")
    return filtered, skipped


def _normalize_test_file_path(test_file: str) -> str:
    """
    Remove 'test/' prefix from test file path if present.

    Args:
        test_file: Test file path (e.g., "test/distributed/pipelining/test_backward.py")

    Returns:
        Relative path without 'test/' prefix
    """
    if test_file.startswith("test/"):
        return test_file[5:]
    return test_file


def get_test_file_parent_dir(test_file: str, test_dir: Path) -> Path:
    """
    Get the parent directory of a test file.

    This directory should be added to PYTHONPATH to enable
    imports of sibling modules (e.g., model_registry.py).

    Args:
        test_file: Test file path (e.g., "test/distributed/pipelining/test_backward.py")
        test_dir: Path to PyTorch test directory

    Returns:
        Path to the test file's parent directory
    """
    test_file_rel = _normalize_test_file_path(test_file)
    test_file_path = Path(test_file_rel)
    return test_dir / test_file_path.parent


def collect_cases_for_file(
    test_file: str,
    test_dir: Path,
    hw_classification: Optional[List[str]] = None,
) -> Tuple[str, str, List[str], bool, str]:
    """
    Collect test cases from a single file.

    Adds test file's parent directory to PYTHONPATH to enable
    imports of sibling modules (e.g., 'from model_registry import MLPModule').

    Args:
        test_file: Test file path (e.g., "test/distributed/test_c10d.py")
        test_dir: Path to PyTorch test directory
        hw_classification: Optional list of hardware classification filters
            (e.g., ["ACCELERATOR"]). When set, --hw-classification is passed
            to pytest --collect-only so only tests with matching hw_classification
            class attributes are collected. Files with no matching tests return
            exit code 5, which is treated as success (0 cases) in this mode.

    Returns:
        Tuple of (test_file, display_name, nodeids, success, error_message)
        - test_file: Original test file path
        - display_name: Short name for logging (remove test/ prefix and .py suffix)
        - nodeids: List of collected test case nodeids
        - success: True if collection succeeded without errors
        - error_message: Error details if collection failed, empty string otherwise
    """
    test_file_rel = _normalize_test_file_path(test_file)

    # Extract display name (remove .py suffix)
    display_name = test_file_rel
    if display_name.endswith(".py"):
        display_name = display_name[:-3]

    # Get test file's parent directory for PYTHONPATH
    test_file_dir = get_test_file_parent_dir(test_file, test_dir)

    # Build environment with test file directory in PYTHONPATH
    env = os.environ.copy()
    env["PYTORCH_TESTING_DEVICE_ONLY_FOR"] = "privateuse1"
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(test_file_dir) + (":" + existing_pythonpath if existing_pythonpath else "")

    command = [
        sys.executable,
        "-m",
        "pytest",
        "--collect-only",
        "--quiet",
        test_file_rel,
    ]
    # --hw-classification must come AFTER the test file path because
    # conftest.py defines it with nargs="+" (greedy), which would consume
    # the file path as a classification value if placed before it.
    if hw_classification:
        command.append("--hw-classification")
        command.extend(hw_classification)

    print(f"  [{display_name}] Collecting: {' '.join(command)}", flush=True)

    try:
        result = subprocess.run(
            command,
            cwd=str(test_dir),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )

        nodeids = []
        for line in result.stdout.splitlines():
            stripped = line.strip()
            # pytest --collect-only -q outputs clean nodeids, one per line
            # Filter rules:
            # 1. Skip empty lines
            # 2. Skip summary lines (contain "collected" or "selected")
            # 3. Skip separator lines (start with "=")
            # 4. Must contain ".py::" to ensure it's a Python test file nodeid
            if not stripped:
                continue
            if "collected" in stripped or "selected" in stripped:
                continue
            if stripped.startswith("="):
                continue
            if ".py::" in stripped:
                nodeids.append(stripped)

        # Check for collection errors based on pytest exit codes:
        #   0: all passed (success)
        #   2: pytest error (includes collection errors like ImportError)
        #   3: all skipped (success)
        #   4: command line error (error)
        #   5: no tests collected
        # When hw_classification or device filtering (PYTORCH_TESTING_DEVICE_ONLY_FOR)
        # is active, exit code 5 is expected for files that have no test classes
        # matching the requested device/classification — this is normal because
        # many files only contain CPU tests or are not yet annotated.
        # Without any filtering, exit code 5 means a selected file has 0
        # cases, which indicates a problem.
        device_filtered = bool(env.get("PYTORCH_TESTING_DEVICE_ONLY_FOR"))
        if result.returncode in (0, 3):
            return (test_file, display_name, nodeids, True, "")
        elif (hw_classification or device_filtered) and result.returncode == 5:
            return (test_file, display_name, nodeids, True, "")
        else:
            # returncode 2, 4, 5: real collection error
            # returncode 5 specifically means no tests collected - a problem for selected files
            error_msg = result.stdout.strip()
            if result.stderr.strip():
                error_msg += "\n--- stderr ---\n" + result.stderr.strip()

            # Diagnostic info for first failure: capture env state
            diag_lines = []
            try:
                diag_lines.append("--- Diagnostics ---")
                diag_lines.append("LD_LIBRARY_PATH: " + os.environ.get("LD_LIBRARY_PATH", "NOT SET"))
                diag_lines.append("PATH: " + os.environ.get("PATH", "NOT SET"))
                r = subprocess.run(["find", "/usr/local/Ascend", "-name", "libhccl.so"], capture_output=True, text=True, timeout=10)
                diag_lines.append("find libhccl.so: " + (r.stdout.strip() or "NOT FOUND"))
                r2 = subprocess.run(["cat", "/usr/local/Ascend/cann/version.cfg"], capture_output=True, text=True, timeout=5)
                diag_lines.append("CANN version: " + (r2.stdout.strip() or "MISSING"))
                r3 = subprocess.run(
                    ["python3", "-c", "import torch; print('torch:', torch.__version__)"],
                    capture_output=True, text=True, timeout=10, env=os.environ, cwd="/tmp",
                )
                diag_lines.append("torch version: " + (r3.stdout.strip() or r3.stderr.strip()))
            except Exception:
                diag_lines.append("--- Diagnostics FAILED ---")
            error_msg += "\n" + "\n".join(diag_lines)

            return (test_file, display_name, nodeids, False, error_msg)

    except subprocess.TimeoutExpired:
        error_msg = f"TIMEOUT: Collection took >120s for {display_name}"
        return (test_file, display_name, [], False, error_msg)
    except Exception as e:
        error_msg = f"ERROR: {e}"
        return (test_file, display_name, [], False, error_msg)


def collect_all_cases(
    test_files: List[str],
    test_dir: Path,
    error_log_dir: Path,
    parallel: int = 16,
    hw_classification: Optional[List[str]] = None,
) -> List[Dict]:
    """
    Collect all cases from all files.

    Args:
        test_files: List of test file paths
        test_dir: Path to PyTorch test directory
        error_log_dir: Directory to save error logs for failed collections
        parallel: Number of parallel workers
        hw_classification: Optional hardware classification filter
            (e.g., ["ACCELERATOR"])

    Returns:
        List of dicts with nodeid and file for each collected case
    """
    all_cases = []
    failed_files = []  # Track files with collection errors for logging

    if hw_classification:
        print(f"Collecting cases from {len(test_files)} files with {parallel} workers "
              f"(hw_classification={hw_classification})...")
    else:
        print(f"Collecting cases from {len(test_files)} files with {parallel} workers...")
    print("=" * 60)

    # Create error log directory
    error_log_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=parallel) as executor:
        futures = {
            executor.submit(collect_cases_for_file, f, test_dir, hw_classification): f
            for f in test_files
        }

        completed = 0
        successful_count = 0
        failed_count = 0
        total_cases = 0

        for future in as_completed(futures):
            test_file, display_name, nodeids, success, error_msg = future.result()
            completed += 1

            if success:
                successful_count += 1
                # Print concise log for successful files
                print(f"  {display_name}: {len(nodeids)} cases")
                for nodeid in nodeids:
                    all_cases.append({
                        "nodeid": nodeid,
                        "file": test_file,
                    })
            else:
                failed_count += 1
                # Print concise log for failed files
                print(f"  [FAILED] {display_name}: {len(nodeids)} cases")
                # Save error details to log file
                failed_files.append({
                    "file": display_name,
                    "error": error_msg,
                    "cases": len(nodeids),
                    "test_file": test_file,
                })
                # Still add any cases that were collected despite errors
                for nodeid in nodeids:
                    all_cases.append({
                        "nodeid": nodeid,
                        "file": test_file,
                    })

            # Update total cases count for progress display
            total_cases += len(nodeids)

            # Print progress summary every 100 files
            if completed % 100 == 0:
                print(
                    f"  [Progress: {completed}/{len(test_files)} files, "
                    f"{successful_count} ok, {failed_count} failed, {total_cases} cases]"
                )

    print("=" * 60)

    # Save error logs to files
    if failed_files:
        save_error_logs(failed_files, error_log_dir)

    # Final summary
    print(f"Collection complete: {len(all_cases)} cases from {successful_count}/{len(test_files)} files")
    if failed_count > 0:
        print(f"  WARNING: {failed_count} files had collection errors (logs saved to {error_log_dir})")

    return all_cases


def save_error_logs(failed_files: List[Dict], error_log_dir: Path) -> None:
    """
    Save collection error logs to individual files and create a summary.

    Args:
        failed_files: List of dicts with file, error, cases info
        error_log_dir: Directory to save error logs
    """
    print(f"Saving error logs for {len(failed_files)} failed files...")

    # Save individual error log files
    for failed in failed_files:
        # Create safe filename from display name (replace / with _)
        safe_name = failed['file'].replace('/', '_')
        log_file = error_log_dir / f"{safe_name}.log"

        # Write error log
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(f"File: {failed['file']}\n")
            f.write(f"Cases collected: {failed['cases']}\n")
            f.write(f"Test file path: {failed['test_file']}\n")
            f.write("=" * 80 + "\n")
            f.write("Collection Error:\n")
            f.write("=" * 80 + "\n")
            f.write(failed['error'])
            f.write("\n")

    # Save summary JSON
    summary_file = error_log_dir / "collection_errors_summary.json"
    summary_data = {
        "total_failed": len(failed_files),
        "failed_files": [
            {
                "file": f['file'],
                "cases": f['cases'],
                "test_file": f['test_file'],
                "log_file": f"{f['file'].replace('/', '_')}.log",
            }
            for f in failed_files
        ],
    }
    summary_file.write_text(json.dumps(summary_data, indent=2), encoding='utf-8')

    print(f"  Error logs saved to {error_log_dir}")
    print(f"  Summary: {summary_file}")


def split_cases_into_shards(
    cases: List[Dict], num_shards: int, strategy: str = "contiguous",
) -> List[List[Dict]]:
    """Split cases into shards (contiguous slices or round-robin)."""
    total = len(cases)
    if num_shards <= 0:
        return []

    if strategy == "round-robin":
        shards: List[List[Dict]] = [[] for _ in range(num_shards)]
        for i, case in enumerate(cases):
            shards[i % num_shards].append(case)
        return shards

    base_size = total // num_shards
    remainder = total % num_shards

    shards = []
    start = 0
    for i in range(num_shards):
        size = base_size + (1 if i < remainder else 0)
        shards.append(cases[start:start + size])
        start += size

    return shards


def save_cases_by_file(
    cases: List[Dict],
    test_files: List[str],
    test_type: str,
    output_dir: Path,
) -> Dict:
    """
    Save cases grouped by file in JSONL format.

    Includes all test files, even those with 0 cases collected.

    Output format (JSONL, one JSON object per line):
    Line 1: {"total_file":<count>,"total_cases":<count>}
    Line 2+: {"file_path":"...","case_count":<count>,"cases":["nodeid1","nodeid2",...]}
    """
    # Group cases by file
    file_groups: Dict[str, List[str]] = {}
    for case in cases:
        file_path = case["file"]
        if file_path not in file_groups:
            file_groups[file_path] = []
        file_groups[file_path].append(case["nodeid"])

    output_file = output_dir / f"{test_type}_cases_by_file.jsonl"
    with open(output_file, 'w', encoding='utf-8') as f:
        # Line 1: summary
        summary_line = json.dumps({
            "total_file": len(test_files),
            "total_cases": len(cases),
        }, separators=(',', ':'))
        f.write(summary_line + '\n')

        # Line 2+: file data (sorted by file path)
        for file_path in sorted(test_files):
            nodeids = file_groups.get(file_path, [])
            file_line = json.dumps({
                "file_path": file_path,
                "case_count": len(nodeids),
                "cases": nodeids,
            }, separators=(',', ':'))
            f.write(file_line + '\n')

    print(f"  Cases by file (JSONL): {len(test_files)} files -> {output_file}")

    return {
        "test_type": test_type,
        "total_files": len(test_files),
        "total_cases": len(cases),
    }


def save_shards(
    cases: List[Dict],
    num_shards: int,
    test_type: str,
    output_dir: Path,
    strategy: str = "contiguous",
) -> Dict:
    """Save shard JSONs and return summary.

    When num_shards is 0 (no cases), no shard files are written.
    """
    if num_shards == 0:
        return {
            "test_type": test_type,
            "num_shards": 0,
            "total_cases": len(cases),
            "shard_sizes": [],
        }

    shards = split_cases_into_shards(cases, num_shards, strategy)

    print(f"\nSaving {test_type} shards (strategy={strategy})...")
    for i, shard_cases in enumerate(shards, 1):
        shard_file = output_dir / f"{test_type}_cases_shard_{i}.json"
        shard_data = {
            "shard": i,
            "num_shards": num_shards,
            "test_type": test_type,
            "total_cases": len(shard_cases),
            "cases": shard_cases,
        }
        shard_file.write_text(json.dumps(shard_data, indent=2), encoding="utf-8")
        print(f"  Shard {i}: {len(shard_cases)} cases -> {shard_file}")

    return {
        "test_type": test_type,
        "num_shards": num_shards,
        "total_cases": len(cases),
        "shard_sizes": [len(s) for s in shards],
    }


def main():
    args = parse_args()

    test_dir = Path(args.test_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Error log directory for failed collections
    error_log_dir = Path(args.error_log_dir).resolve() if args.error_log_dir else output_dir / "collection_errors"
    error_log_dir.mkdir(parents=True, exist_ok=True)

    hw_classification = args.hw_classification if args.hw_classification else None
    case_paths_config = args.case_paths_config if args.case_paths_config else None

    # Load skip list once (reused for all categories)
    # --disabled-testcases is exact nodeid match; --disabled-methods is
    # method-level prefix match (covers all parametrized variants).
    skip_list_paths = list(args.skip_list) if args.skip_list else []
    if args.disabled_testcases:
        skip_list_paths.append(args.disabled_testcases)
    if getattr(args, "obs_blacklist", None):
        skip_list_paths.append(args.obs_blacklist)
    skip_dict = load_skip_list(skip_list_paths if skip_list_paths else None)
    method_skip = load_disabled_methods(args.disabled_methods)

    # pt 禁测清单: 动态转换(不生成迁移条目), 作为 collect 阶段的补充判据
    pt_matcher = None
    if getattr(args, "pt_disabled_tests", None):
        if PtDisabledMatcher is None:
            print("  WARNING: pt_disabled_matcher unavailable, pt-db filter disabled")
        else:
            try:
                # 不探测采集机卡型: 采集机(RUNNER_LABEL)与执行机(NPU_LABEL)可独立配置,
                # 采集机的卡型不代表执行分片的卡型。只有调用方显式指定执行卡型时才
                # 预过滤; 否则只剔除全机型生效的条目, 机型限制条目留给 worker 裁决。
                pt_matcher = PtDisabledMatcher(
                    args.pt_disabled_tests, chip=getattr(args, "pt_chip", None))
                pt_matcher.log_stats()
            except (OSError, ValueError) as e:
                print(f"  WARNING: failed to load pt disabled DB "
                      f"{args.pt_disabled_tests}: {e}")

    # @runIfVersion 收集期过滤: 按 torch.__version__ 剔除版本区间不含当前
    # torch 版本的用例/文件(见 test/version_mark.py)。--torch-version 显式
    # 指定优先; 缺省时自动 `import torch` 探测; 探测失败/解析失败则不启用。
    target_version = None
    if version_mark_filter is not None:
        if getattr(args, "torch_version", None):
            try:
                target_version = version_mark_filter.parse_version_tuple(args.torch_version)
            except ValueError as e:
                print(f"  WARNING: invalid --torch-version {args.torch_version!r}: {e}, "
                      f"version-mark filter disabled")
        else:
            target_version = version_mark_filter.detect_torch_version()
        if target_version is not None:
            print(f"  [version-mark] torch version: "
                  f"{'.'.join(str(x) for x in target_version)} (runIfVersion filter enabled)")
        else:
            print("  WARNING: torch version unavailable, version-mark filter disabled")

    # Load categories from config (supports new "categories:" and legacy "whitelist:" formats)
    if case_paths_config:
        categories, exclude_list = load_categories_config(case_paths_config)
        # Backward-compat: legacy case_paths_ci.yml carries empty whitelist /
        # blacklist (glob rules) to mean "scan all". load_categories_config
        # returns no categories in that case, so fall back to full
        # distributed + regular discovery via discover_test_files.
        if not categories:
            import discover_test_files
            dist_files, _ = discover_test_files.discover_test_files(
                test_dir, "distributed", case_paths_config)
            reg_files, _ = discover_test_files.discover_test_files(
                test_dir, "regular", case_paths_config)
            categories = {}
            if dist_files:
                categories["distributed"] = {
                    "files": dist_files, "workers": 1, "execution": "serial",
                }
            if reg_files:
                categories["regular"] = {
                    "files": reg_files, "workers": 32, "execution": "concurrent",
                }
    else:
        # No config: fall back to scanning all test_*.py files via discover_test_files
        import discover_test_files
        all_files, _ = discover_test_files.discover_test_files(test_dir, "regular", None)
        categories = {"regular": {"files": all_files, "workers": 32, "execution": "concurrent"}}
        exclude_list = []

    # Full-scan mode: scan ALL test_*.py and use config as categorization mapping
    if args.full_scan:
        import discover_test_files
        all_scanned = discover_test_files.discover_raw_test_files(test_dir)

        classified = classify_files_full_scan(all_scanned, categories, exclude=exclude_list)

        # Backfill each category's files with classified results
        for cat_name in categories:
            categories[cat_name]["files"] = classified.get(cat_name, [])

        print(f"[full-scan] Scanned {len(all_scanned)} test_*.py files, "
              f"classified into {len(categories)} categories via config + auto-routing")
        if exclude_list:
            print(f"  [exclude] {len(exclude_list)} exclude patterns: {exclude_list}")

    print("Categories loaded:")
    for cat_name, cat_cfg in categories.items():
        print(f"  {cat_name}: {len(cat_cfg['files'])} files, workers={cat_cfg['workers']}, "
              f"execution={cat_cfg['execution']}")

    # Determine thresholds
    regular_threshold = getattr(args, 'regular_threshold', 10000)
    distributed_threshold = getattr(args, 'distributed_threshold', 1000)

    summary_categories = {}
    total_cases = 0
    total_files = 0
    all_skipped = []
    version_mark_stats = {
        "torch_version": ".".join(str(x) for x in target_version) if target_version else None,
        "files_dropped": 0,
        "cases_dropped": 0,
        "dropped_files": [],
        "dropped_case_samples": [],
    }

    for cat_name, cat_config in categories.items():
        print("\n" + "=" * 80)
        print(f"Collecting {cat_name} test cases")
        print("=" * 80)

        files = cat_config["files"]

        # Defensive filter: only collect test_*.py files
        files = [f for f in files if Path(f).name.startswith("test_") and f.endswith(".py")]
        print(f"Files for {cat_name}: {len(files)} (after test_*.py filter)")

        # @runIfVersion 文件级过滤: 文件内所有装饰器区间都不含当前 torch 版本
        # -> 整文件不收集(省一次 pytest --collect-only, 也不再进入分片)
        if target_version is not None:
            before_files = len(files)
            files, vm_dropped_files = version_mark_filter.filter_files(
                files, target_version, test_dir)
            if vm_dropped_files:
                version_mark_stats["files_dropped"] += len(vm_dropped_files)
                version_mark_stats["dropped_files"].extend(
                    d["file"] for d in vm_dropped_files)
                print(f"  [version-mark] files {before_files} -> {len(files)} "
                      f"(dropped {len(vm_dropped_files)}: all @runIfVersion out of "
                      f"torch {version_mark_stats['torch_version']})")

        if not files:
            print(f"  No test files for category '{cat_name}', skipping.")
            summary_categories[cat_name] = {
                "test_type": cat_name,
                "num_shards": 0,
                "total_cases": 0,
                "total_files": len(files),
                "workers": cat_config.get("workers", 32),
                "execution": cat_config.get("execution", "concurrent"),
                "shard_sizes": [],
            }
            continue

        cases = collect_all_cases(
            files, test_dir, error_log_dir / cat_name,
            args.parallel, hw_classification,
        )
        print(f"Total {cat_name} cases: {len(cases)}")

        # @runIfVersion 用例级过滤(针对保留的混合文件): 类/方法装饰器区间
        # 不含当前 torch 版本的 nodeid(含参数化变体)直接剔除
        if target_version is not None:
            before_cases = len(cases)
            cases, vm_dropped_cases = version_mark_filter.filter_cases(
                cases, target_version, test_dir)
            if vm_dropped_cases:
                version_mark_stats["cases_dropped"] += len(vm_dropped_cases)
                version_mark_stats["dropped_case_samples"].extend(
                    d["nodeid"] for d in vm_dropped_cases[:50])
                all_skipped.extend(vm_dropped_cases)
                print(f"  [version-mark] cases {before_cases} -> {len(cases)} "
                      f"(dropped {len(vm_dropped_cases)} runIfVersion out-of-range cases)")

        cases, skipped = filter_skipped_cases(cases, skip_dict, method_skip)
        all_skipped.extend(skipped)

        # pt 禁测清单动态匹配: 命中即从分片剔除
        if pt_matcher is not None:
            cases, pt_skipped = pt_matcher.filter_cases(cases)
            all_skipped.extend(pt_skipped)
            print(f"  [pt-db] skipped {len(pt_skipped)} cases ({cat_name})")

        cases.sort(key=lambda c: (c.get("file", ""), c.get("nodeid", "")))

        # Card classification for distributed tests: split 2card vs rest
        if cat_name == "distributed" and args.distributed_2card_shards is not None:
            from classify_distributed_cards import group_cases_by_card_requirement
            groups = group_cases_by_card_requirement(cases, test_dir)
            cases_2card = groups.get("2card", [])
            cases_rest = (
                groups.get("8card", [])
                + groups.get("4card", [])
                + groups.get("3card", [])
                + groups.get("unclassified", [])
            )

            # Save 2card as separate category
            if cases_2card:
                save_shards(cases_2card, args.distributed_2card_shards,
                            "distributed_2card", output_dir,
                            getattr(args, "shard_strategy", "contiguous"))
                save_cases_by_file(cases_2card, files, "distributed_2card", output_dir)
                summary_categories["distributed_2card"] = {
                    "test_type": "distributed_2card",
                    "num_shards": args.distributed_2card_shards,
                    "total_cases": len(cases_2card),
                    "total_files": len(files),
                    "workers": 1,
                    "execution": "serial",
                    "shard_sizes": [],
                }
                print(f"  [2card] {len(cases_2card)} cases -> "
                      f"{args.distributed_2card_shards} shards")
                total_cases += len(cases_2card)

            # Use rest as distributed (8card+unclassified)
            cases = cases_rest
            print(f"  [merged] {len(cases)} cases -> {cat_name} (after 2card split)")

        # Threshold-based shard count
        threshold = distributed_threshold if cat_name == "distributed" else regular_threshold
        if len(cases) > 0:
            num_shards = max(1, math.ceil(len(cases) / threshold))
        else:
            num_shards = 0

        # Override with fixed shard count if explicitly specified
        if cat_name == "distributed" and args.distributed_shards is not None:
            num_shards = max(1, args.distributed_shards) if len(cases) > 0 else 0
        if cat_name == "regular" and (args.regular_npu_shards is not None or args.regular_shards is not None):
            fixed = args.regular_npu_shards or args.regular_shards
            num_shards = max(1, fixed) if len(cases) > 0 else 0

        print(f"  Threshold: {threshold}, Cases: {len(cases)} -> Shards: {num_shards}")

        # 分片文件名：regular 在 --regular-npu-shards 场景用 regular_npu
        output_type = cat_name
        if cat_name == "regular" and args.regular_npu_shards is not None:
            output_type = "regular_npu"

        cat_summary = save_shards(
            cases, num_shards, output_type, output_dir,
            getattr(args, "shard_strategy", "contiguous"),
        )
        cat_summary["total_files"] = len(files)
        cat_summary["workers"] = cat_config.get("workers", 32)
        cat_summary["execution"] = cat_config.get("execution", "concurrent")
        cat_summary["runner"] = cat_config.get("runner", "linux-aarch64-a3-8")
        # by_file 清单用分类名命名，与 report 脚本读取一致
        save_cases_by_file(cases, files, cat_name, output_dir)
        summary_categories[cat_name] = cat_summary

        total_cases += len(cases)
        total_files += len(files)

    # ========================================
    # Save skipped cases record
    # ========================================
    skip_sources = []
    if args.skip_list:
        if isinstance(args.skip_list, str):
            args.skip_list = [args.skip_list]
        skip_sources = [Path(p).name for p in args.skip_list]

    skipped_data = {
        "total_skipped": len(all_skipped),
        "sources": skip_sources,
        "skipped_cases": all_skipped,
    }
    skipped_file = output_dir / "skipped_cases.json"
    skipped_file.write_text(json.dumps(skipped_data, indent=2), encoding="utf-8")
    print(f"Skipped cases saved to {skipped_file} ({len(all_skipped)} cases)")

    # @runIfVersion 过滤落盘(文件级剔除不会出现在 skipped_cases.json, 单独记录)
    if target_version is not None:
        vm_report = {
            "torch_version": version_mark_stats["torch_version"],
            "files_dropped": version_mark_stats["files_dropped"],
            "cases_dropped": version_mark_stats["cases_dropped"],
            "dropped_files": version_mark_stats["dropped_files"],
            "dropped_case_samples": version_mark_stats["dropped_case_samples"][:50],
        }
        vm_report_file = output_dir / "version_mark_report.json"
        vm_report_file.write_text(
            json.dumps(vm_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Version-mark report saved to {vm_report_file} "
              f"(files dropped: {vm_report['files_dropped']}, "
              f"cases dropped: {vm_report['cases_dropped']})")

    # pt-db 命中统计(可选落盘, 供看板与漂移告警)
    pt_report = None
    if pt_matcher is not None:
        pt_matcher.log_stats()
        pt_report = {
            "stats": pt_matcher.stats(),
            "skipped_samples": [c.get("nodeid", "") for c in all_skipped
                                if c.get("skip_source") == "pt-db"][:50],
        }
        if getattr(args, "pt_disabled_report", None):
            report_path = Path(args.pt_disabled_report)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(pt_report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"pt-db report saved to {report_path}")

    # ========================================
    # Save overall summary
    # ========================================
    overall_summary = {
        "categories": summary_categories,
        "total_cases": total_cases,
        "total_files": total_files,
        "total_skipped": len(all_skipped),
        "shard_strategy": getattr(args, "shard_strategy", "contiguous"),
    }
    if hw_classification:
        overall_summary["hw_classification"] = hw_classification
    if case_paths_config:
        overall_summary["case_paths_config"] = case_paths_config

    summary_file = output_dir / "cases_collection_summary.json"
    summary_file.write_text(json.dumps(overall_summary, indent=2), encoding="utf-8")
    print(f"\nOverall summary saved to {summary_file}")

    # ========================================
    # Global validation
    # ========================================
    if hw_classification and total_cases == 0:
        print(f"\nERROR: --hw-classification {hw_classification} was specified but "
              f"0 cases collected from {total_files} files.")
        print("This likely means the conftest.py hw_classification plugin is not "
              "active or no test classes are annotated with the requested classification.")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("Collection Complete")
    print("=" * 80)
    for cat_name, cat_summary in summary_categories.items():
        n_shards = cat_summary.get("num_shards", 0)
        n_cases = cat_summary.get("total_cases", 0)
        exec_mode = cat_summary.get("execution", "concurrent")
        print(f"  {cat_name}: {n_cases} cases -> {n_shards} shards ({exec_mode})")
    print(f"  Total: {total_cases} cases")

def parse_args():
    parser = argparse.ArgumentParser(description="Collect and shard test cases")
    parser.add_argument("--test-dir", required=True, help="PyTorch test directory")
    parser.add_argument(
        "--case-paths-config",
        default=None,
        help="Path to whitelist/blacklist YAML (e.g., test_whitelist.yml). "
             "When set, only whitelisted files are collected; when omitted, "
             "all test_*.py files are scanned.",
    )
    parser.add_argument(
        "--hw-classification",
        nargs="+",
        default=None,
        help="Filter test cases by hardware classification (e.g., ACCELERATOR). "
             "When set, --hw-classification is passed to pytest --collect-only "
             "so only tests with matching hw_classification class attributes "
             "are collected.",
    )
    parser.add_argument(
        "--full-scan",
        action="store_true",
        default=False,
        help="Scan ALL test_*.py files. The case-paths-config is then used as a "
             "categorization mapping (files + paths) instead of a whitelist. "
             "Unmatched files go to 'others'; unlisted test/distributed/ files "
             "auto-route to 'distributed' via paths matching.",
    )
    parser.add_argument(
        "--distributed-shards", type=int, default=None,
        help="[DEPRECATED] Use --distributed-threshold instead. "
             "This argument is ignored when categories config is used.",
    )
    parser.add_argument(
        "--regular-shards", type=int, default=None,
        help="[DEPRECATED] Use --regular-threshold instead. "
             "This argument is ignored when categories config is used.",
    )
    parser.add_argument(
        "--regular-threshold", type=int, default=10000,
        help="Max cases per shard for non-distributed categories (default: 10000). "
             "num_shards = ceil(total_cases / threshold).",
    )
    parser.add_argument(
        "--distributed-threshold", type=int, default=1000,
        help="Max cases per shard for distributed category (default: 1000). "
             "num_shards = ceil(total_cases / threshold).",
    )
    parser.add_argument("--output-dir", required=True, help="Output directory for shard JSONs")
    parser.add_argument(
        "--error-log-dir",
        help="Output directory for collection error logs (default: output-dir/collection_errors)",
    )
    parser.add_argument("--parallel", type=int, default=16, help="Parallel collection workers")
    parser.add_argument(
        "--device-env",
        default="privateuse1",
        help="Comma-separated device types exported as "
             "PYTORCH_TESTING_DEVICE_ONLY_FOR during collection "
             "(default: privateuse1). Must match the value used at execution "
             "time so collected nodeids exist when tests run.",
    )
    parser.add_argument(
        "--skip-list",
        default=None,
        action="append",
        help="Path to skip list file. Can be specified multiple times for "
             "multiple files. Supports JSONL, JSON {skip_nodeids:[...]}, "
             "JSON array, and JSON {nodeid: {reason:...}} formats. "
             "Matching nodeids are removed after collection and recorded in "
             "skipped_cases.json.",
    )
    parser.add_argument(
        "--disabled-testcases",
        default=None,
        help="Path to disabled testcases JSON (legacy format). "
             "Internally merged into --skip-list.",
    )
    parser.add_argument(
        "--obs-blacklist",
        default=None,
        help="Path to OBS-downloaded failure blacklist JSON ({nodeid: reason}). "
             "Downloaded once by the collect job (nightly_master_blacklist.json), "
             "filtered at collect stage only — runtime does NOT re-filter it. "
             "Missing file is tolerated (skip-list load warns and skips).",
    )
    parser.add_argument(
        "--disabled-methods",
        default=None,
        help="Path to disabled test methods JSON (legacy format). "
             "Method-level nodeids are matched by prefix (startswith) to "
             "cover all parametrized variants.",
    )
    parser.add_argument(
        "--torch-version",
        default=None,
        help="Current torch version string (e.g. 2.16.0.dev20261130+cpu). "
             "Used with the @runIfVersion collect-time filter "
             "(test/version_mark.py semantics): files/classes/methods whose "
             "declared version range does not contain this version are NOT "
             "collected. When omitted, auto-detected via "
             "`import torch; torch.__version__`. On detection/parse failure "
             "the filter is disabled (collect behaves as before).",
    )
    parser.add_argument(
        "--pt-disabled-tests",
        default=None,
        help="Path to pt(pytorch) disabled-tests DB, e.g. "
             "test/unsupported_test_cases/.pytorch-disabled-tests.json. "
             "Entries are converted dynamically (class twin + method name) "
             "and matched against collected nodeids; no migration list is "
             "maintained. Hits are recorded in skipped_cases.json with "
             "skip_source='pt-db'.",
    )
    parser.add_argument(
        "--pt-disabled-report",
        default=None,
        help="Optional path to write pt-db hit statistics JSON.",
    )
    parser.add_argument(
        "--pt-chip",
        default=None,
        choices=["910A", "A2"],
        help="Chip type the collected shards will run on. Only set this when "
             "every execution shard uses the same chip. When unset, entries "
             "restricted to 910A/A2 are kept in the shards and the worker "
             "decides on the real device; the collect machine's own chip is "
             "never used.",
    )
    parser.add_argument(
        "--regular-npu-shards", type=int, default=None,
        help="Fixed number of shards for regular/NPU test category. "
             "Overrides --regular-threshold when set.",
    )
    parser.add_argument(
        "--distributed-2card-shards", type=int, default=None,
        help="Number of shards for distributed_2card tests. "
             "When set, distributed files are classified by card count "
             "(2-card vs rest) and output as separate categories.",
    )
    parser.add_argument(
        "--shard-strategy", choices=["contiguous", "round-robin"],
        default="contiguous",
        help="分片分配策略: contiguous(默认) 连续切片, round-robin 按用例轮转.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
