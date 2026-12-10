#!/usr/bin/env python3
"""Generate ``test/slow_tests.json`` from recent nightly case-level results.

This is the Ascend/pytorch equivalent of the upstream
``tools/testing/update_slow_tests.py`` + ``weekly.yml`` "generate the inventory"
step. The data source is swapped out: instead of querying ClickHouse, we consume
the case-level results already produced by the nightly pipeline -- the
``test-case-results`` artifact (``regular_cases_results_by_file.jsonl`` and
``distributed_cases_results_by_file.jsonl``), each body line carrying a ``cases``
array of ``{"nodeid": ..., "status": "passed", "duration": 12.3, ...}`` entries.

Aggregation / decision granularity (kept in sync with the runtime matcher in
``torch_npu/testing/__init__.py::_check_if_enable_npu``):

* **Method-level key** ``"{stripped_method} (__main__.{plain_class})"``: the
  method name has its device/dtype suffixes stripped and the class name has its
  device suffix stripped (``TestFooPRIVATEUSE1`` -> ``TestFoo``), so one inventory
  entry matches all device x dtype variants of the same method.
* **Sliding-window average**: the same nodeid is averaged across the last N runs.
* **Pass-rate gate**: a run whose pass rate over *executed* cases (``skipped`` and
  ``not_executed`` are excluded) is below ``--pass-rate`` is dropped entirely (so
  environment/bulk-timeout noise is not misread as slowness).
* **Case-level filter**: a nodeid contributes to the average only when its status
  is ``"passed"``.

Usage::

    python update_slow_tests.py \
        --metrics-root metrics \
        --output test/slow_tests.json \
        --threshold 60 --pass-rate 0.95 --window 3

``metrics-root`` layout (produced by ``weekly-slow-tests-update.yml`` after downloading
the ``test-case-results`` artifact of the last N successful nightly runs)::

    metrics/
      run_1/
        regular_cases_results_by_file.jsonl
        distributed_cases_results_by_file.jsonl
      run_2/
        ...
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

try:  # CI env has torch; use the exact upstream suffix stripper. Fall back locally.
    from torch.testing._internal.common_utils import remove_device_and_dtype_suffixes
except ImportError:  # pragma: no cover - local dev fallback only
    # 本仓库后端只有 privateuse1(NPU) 与 cpu 两种，无社区的多后端选择。
    _DEVICES = ["cpu", "privateuse1"]
    _DTYPES = ["float16", "float32", "float64", "bfloat16",
               "int8", "int16", "int32", "int64",
               "uint8", "uint16", "uint32", "uint64", "bool",
               "complex32", "complex64", "complex128",
               "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz",
               "float8_e5m2fnuz", "float8_e8m0fnu"]

    def remove_device_and_dtype_suffixes(name: str) -> str:
        # 对齐 PyTorch 2.15 的运行端规则：仅当末尾是 dtype 时才去掉 dtype，
        # 若 dtype 前面紧接设备则一并去掉；纯设备后缀保留原名。
        #   test_add_privateuse1_float32 -> test_add（设备 + dtype）
        #   test_add_float32             -> test_add（仅 dtype）
        #   test_add_privateuse1         -> test_add_privateuse1（仅设备，保留原名）
        chunks = name.split("_")
        if chunks and chunks[-1] in _DTYPES:
            if len(chunks) > 1 and chunks[-2] in _DEVICES:
                return "_".join(chunks[:-2])
            return "_".join(chunks[:-1])
        return name


# Class-name device suffix appended by instantiate_device_type_tests (upper-cased
# device type: "privateuse1" -> "PRIVATEUSE1"; 本仓库测试类后缀只有 NPU 与 PRIVATEUSE1).
_CLASS_DEVICE_SUFFIXES = [
    "NPU", "PRIVATEUSE1",
]


def strip_device_suffix(classname: str) -> str:
    """Reduce ``TestFooPRIVATEUSE1`` / ``TestFooNPU`` to the plain class ``TestFoo``."""
    for suffix in _CLASS_DEVICE_SUFFIXES:
        if classname != suffix and classname.endswith(suffix):
            return classname[: -len(suffix)]
    return classname


def nodeid_to_key(nodeid: str) -> Optional[str]:
    """Convert a pytest nodeid to ``"{stripped_method} (__main__.{plain_class})"``.

    Returns ``None`` when the nodeid cannot be mapped to a runtime-matchable key
    (e.g. a module-level function without a class). Pytest parametrize ids
    (``test_foo[0]``) are stripped first, since at runtime all parametrized
    variants share the same unittest method name (``_testMethodName`` has no
    ``[id]`` suffix).
    """
    nodeid = (nodeid or "").strip()
    parts = [p for p in nodeid.split("::") if p]
    # pytest ``--collect-only`` emits ``file.py::TestClass::test_method``.
    if len(parts) < 3:
        return None
    cls = parts[-2]
    method = parts[-1]
    if not cls or not cls[0].isupper():
        return None
    # pytest parametrize 泛化（如 test_foo[0]）在运行端共享同一个 unittest 方法，
    # 先剥掉 [id] 后缀，与运行端 test._testMethodName（不含 [id]）对齐。
    if "[" in method:
        method = method.split("[", 1)[0]
    stripped_method = remove_device_and_dtype_suffixes(method)
    stripped_class = strip_device_suffix(cls)
    if not stripped_method or not stripped_class:
        return None
    return f"{stripped_method} (__main__.{stripped_class})"


def load_cases(path: Path) -> List[Dict]:
    """Parse a ``*_cases_results_by_file.jsonl`` into a flat list of case dicts.

    Line 1 is a summary line (no ``cases``); each following line carries a
    ``cases`` array of ``{"nodeid","status","duration",...}`` entries.
    """
    cases: List[Dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON in {path}") from None
        for c in obj.get("cases", []):
            if isinstance(c, dict):
                cases.append(c)
    return cases


def discover_runs(metrics_root: Path) -> Dict[str, List[Path]]:
    root = Path(metrics_root)
    runs: Dict[str, List[Path]] = defaultdict(list)
    for jsonl in sorted(root.rglob("*_cases_results_by_file.jsonl")):
        rel = jsonl.relative_to(root)
        run_name = rel.parts[0] if len(rel.parts) > 1 else "run"
        runs[run_name].append(jsonl)
    return dict(runs)


def run_pass_rate(cases: List[Dict]) -> float:
    executed = [c for c in cases if c.get("status") not in ("skipped", "not_executed")]
    total = len(executed)
    if total == 0:
        return 0.0
    passed = sum(1 for c in executed if c.get("status") == "passed")
    return passed / total


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate test/slow_tests.json from nightly case results")
    p.add_argument("--metrics-root", required=True, help="Directory with run_*/shard_*_cases.json")
    p.add_argument("--output", required=True, help="Output path for slow_tests.json")
    p.add_argument("--threshold", type=float, default=60.0, help="Min avg duration in seconds (default 60)")
    p.add_argument("--pass-rate", type=float, default=0.95, help="Min run pass rate to keep a run (default 0.95)")
    p.add_argument("--window", type=int, default=3, help="Expected number of runs (informational)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    runs = discover_runs(args.metrics_root)
    if not runs:
        print("No *_cases_results_by_file.jsonl found under metrics root; aborting.")
        sys.exit(1)

    run_cases: Dict[str, List[Dict]] = {
        name: [c for f in files for c in load_cases(f)] for name, files in runs.items()
    }

    kept: Dict[str, List[Dict]] = {}
    for name, cases in run_cases.items():
        rate = run_pass_rate(cases)
        if rate >= args.pass_rate:
            kept[name] = cases
        else:
            print(f"[drop run] {name}: pass rate {rate:.2%} < {args.pass_rate:.0%}")

    if not kept:
        print("No run passed the pass-rate gate; aborting.")
        sys.exit(1)

    nodeid_durs: Dict[str, List[float]] = defaultdict(list)
    for cases in kept.values():
        for c in cases:
            if c.get("status") != "passed":
                continue
            dur = c.get("duration")
            nodeid = c.get("nodeid")
            if dur is None or nodeid is None:
                continue
            try:
                nodeid_durs[nodeid].append(float(dur))
            except (TypeError, ValueError):
                continue

    if not nodeid_durs:
        print("No passed cases with duration found; aborting.")
        sys.exit(1)

    key_durs: Dict[str, List[float]] = defaultdict(list)
    for nodeid, durs in nodeid_durs.items():
        key = nodeid_to_key(nodeid)
        if key is None:
            continue
        key_durs[key].append(sum(durs) / len(durs))

    if not key_durs:
        print("No passed cases could be mapped to slow-test keys; aborting.")
        sys.exit(1)

    slow_tests = {
        k: round(sum(v) / len(v), 2)
        for k, v in key_durs.items()
        if (sum(v) / len(v)) > args.threshold
    }
    slow_tests = dict(sorted(slow_tests.items()))

    output = Path(args.output)
    output.write_text(json.dumps(slow_tests, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(slow_tests)} slow tests to {output} "
          f"(threshold={args.threshold}s, kept_runs={len(kept)})")
    for k, v in slow_tests.items():
        print(f"  {k!r}: {v}s")


if __name__ == "__main__":
    main()
