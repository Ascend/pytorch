"""pt(上游)禁测清单动态转换匹配器(collect 阶段预过滤)。

单一事实源:
    test/unsupported_test_cases/.pytorch-disabled-tests[-X.Y].json

匹配语义与运行时 ``torch_npu.testing._check_if_enable_npu`` 保持一致, 以保证
"collect 能跳 = 运行时能跳", 不引入第二套规则:

1. 类名孪生: 清单类名与 ``PRIVATEUSE1``/``NPU`` 互换后的孪生类名都参与匹配,
   且采用 ``collected_class.startswith(target_class)`` 的宽松语义;
2. 方法名: 原始方法名或 ``remove_device_and_dtype_suffixes(方法名)`` 与清单
   方法名精确相等(与运行时 ``target_testname in (name, sanitized)`` 等价)。
3. 机型限制(``value[1]`` 里的 910A/A2): 运行时的内联表达式位于
   ``torch_npu/testing/__init__.py::_get_tests_dict``, 属业务代码, CI 侧不修改;
   本目录的 ``pt_chip_scope.py`` 逐字镜像该表达式, 一致性由
   ``tests/test_pt_disabled_matcher.py`` 对真实清单逐条比对钉死。

本模块只做内存求值, 不生成/迁移任何条目; 命中结果由调用方写入既有产物
``skipped_cases.json``(``skip_source=pt-db``)。
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pt_chip_scope

_KEY_RE = re.compile(r"^(?P<method>.+?)\s*\((?P<cls>[^()]*)\)$")

# 兜底后缀剥离(仅在 torch 不可用时使用), 与上游实现保持同样的"最多剥一层
# dtype + 一层 device"语义。
_FALLBACK_DEVICES = ("privateuse1", "npu", "cuda", "cpu", "xpu", "mps", "hpu", "mtia")
_FALLBACK_DTYPES = (
    "bool", "byte", "char", "short", "int", "long", "half", "float", "double",
    "bfloat16", "float8_e4m3fn", "float8_e5m2", "complex32", "complex64",
    "complex128", "uint8", "uint16", "uint32", "uint64", "int8", "int16",
    "int32", "int64", "float32", "float64", "chalf", "cfloat", "cdouble",
)


def _build_sanitizer():
    """优先复用上游 ``remove_device_and_dtype_suffixes``, 保证与运行时同规则。"""
    try:
        from torch.testing._internal.common_utils import (
            remove_device_and_dtype_suffixes as upstream,
        )

        def sanitize(name: str) -> str:
            return upstream(name)

        sanitize.source = "torch.testing._internal.common_utils"  # type: ignore[attr-defined]
        return sanitize
    except Exception:  # pragma: no cover - torch 不可用时走兜底
        def sanitize(name: str) -> str:
            chunks = name.split("_")
            if len(chunks) > 0 and chunks[-1] in _FALLBACK_DTYPES:
                if len(chunks) > 1 and chunks[-2] in _FALLBACK_DEVICES:
                    return "_".join(chunks[0:-2])
                return "_".join(chunks[0:-1])
            return name

        sanitize.source = "fallback"  # type: ignore[attr-defined]
        return sanitize


@functools.lru_cache(maxsize=1)
def _sanitizer():
    """惰性构建 sanitizer。

    避免 import 本模块时就无条件 ``import torch``: 未启用 pt-db 的编排进程
    不应为一个可选功能付出导入开销/承担导入失败风险。
    """
    return _build_sanitizer()


def sanitize_method_name(name: str) -> str:
    """剥离方法名中的 device/dtype 后缀(与上游同规则)。"""
    return _sanitizer()(name)


def _twin_variants(classname: str) -> Set[str]:
    """返回类名的孪生形态: 自身 + PRIVATEUSE1/NPU 互换。"""
    twins = {classname}
    if "PRIVATEUSE1" in classname:
        twins.add(classname.replace("PRIVATEUSE1", "NPU"))
    if "NPU" in classname:
        twins.add(classname.replace("NPU", "PRIVATEUSE1"))
    return twins


def _prefixes(value: str) -> List[str]:
    """列出字符串的所有前缀(含自身), 用于 startswith 语义的哈希查找。"""
    return [value[: i + 1] for i in range(len(value))]


def _reason_of(value) -> str:
    """把清单 value 归一化为可读原因。空串/纯空白统一回落到可读占位。"""
    if isinstance(value, str):
        return value.strip() or "pt disabled test"
    if isinstance(value, (list, tuple)) and value:
        first = value[0]
        return (str(first).strip() if first else "") or "pt disabled test"
    if isinstance(value, dict):
        for key in ("reason", "issue_url", "issue"):
            if value.get(key):
                return str(value[key]).strip() or "pt disabled test"
    return "pt disabled test"


def _strip_test_prefix(nodeid: str) -> str:
    return nodeid[5:] if nodeid.startswith("test/") else nodeid


def _parse_nodeid(nodeid: str) -> Optional[Tuple[str, str]]:
    """把 nodeid 解析为 (类名, 方法名)。

    先去掉参数化段再按 ``::`` 拆分: 参数 ID 本身可能含 ``::``(如
    ``test_param[aten::add]``), 若直接 split 会把方法名的一部分误当类名。
    """
    parts = _strip_test_prefix(nodeid).partition("[")[0].split("::")
    if len(parts) < 3:
        return None
    return parts[-2], parts[-1]


# 机型筛选规则只在 pt_chip_scope.py 实现(镜像运行时 _get_tests_dict 的内联表达式)。
def current_chip(quiet: bool = False) -> Optional[str]:
    """探测当前卡型, 返回 "910A" / "A2" / None(探测失败)。

    判定规则来自 ``pt_chip_scope.chip_from_device_name``(与运行时 _is_910A 同规则)。
    只应在**确定运行于目标卡型**的进程里调用(即 NPU 机器上的 worker);
    collect 阶段不得据此预过滤 —— 采集机的卡型不代表执行分片的卡型。
    """
    try:
        import torch_npu  # noqa: PLC0415

        return pt_chip_scope.chip_from_device_name(
            torch_npu.npu.get_device_name(0))
    except Exception as e:  # pragma: no cover - 无 NPU 环境(如离线 CLI)
        if not quiet:
            print(f"WARNING: chip detection unavailable, "
                  f"chip-scoped entries kept unfiltered: {e}", flush=True)
        return None


class PtDisabledMatcher:
    """把 pt 禁测清单动态展开成 ``类名前缀 -> 方法名`` 索引。"""

    def __init__(self, db_path: str, loose_prefix: bool = False,
                 chip: Optional[str] = None):
        """
        Args:
            chip: 生效卡型("910A"/"A2"), 仅由运行在真实设备上的 worker 传入。
                  None 表示卡型未知(collect 阶段): 只索引"所有机型都生效"的条目,
                  机型限制条目留在分片里, 由 worker 按实际卡型裁决 —— 宁可多跑
                  不可误杀。
        """
        self.db_path = Path(db_path)
        self.loose_prefix = loose_prefix
        self.chip = chip
        # 按共享规则在当前卡型下生效的原始清单 key 集合
        self.applied_keys: Set[str] = set()
        self.entries = 0
        self.bad_entries = 0
        self._index: Dict[str, Dict[str, str]] = {}
        self._class_cache: Dict[str, Dict[str, str]] = {}
        self._matched_methods: Set[Tuple[str, str]] = set()
        self.matched_cases = 0
        self._sha256: Optional[str] = None
        self._load()

    # ---------------- loading ----------------
    def _load(self) -> None:
        if not self.db_path.is_file():
            raise FileNotFoundError(f"pt disabled DB not found: {self.db_path}")
        with open(self.db_path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"unexpected pt disabled DB format: {type(data)}")

        # 信任边界校验: 上游清单由外部维护, value 形状可能变化(dict / 数值 /
        # null)。运行时表达式只理解 [url, [platforms]], 其余形态无法判定
        # 卡型归属, 按"不启用该条"降级并告警, 而不是让整个作业崩溃。
        bad_shape = [
            key for key, value in data.items()
            if not key.startswith("_")
            and not pt_chip_scope.is_platform_field_supported(value)
        ]
        if bad_shape:
            self.bad_entries += len(bad_shape)
            print(
                f"WARNING: {len(bad_shape)} pt disabled entries lack a "
                f"[url, [platforms]] value shape and are not applied: "
                f"{', '.join(bad_shape[:3])}"
                f"{' ...' if len(bad_shape) > 3 else ''}",
                flush=True,
            )

        # 机型筛选完全委托给 pt_chip_scope(运行时表达式的镜像), 不在此处复制规则:
        #   chip=None  -> 两种机型过滤结果的交集(所有机型都生效的条目)
        #   chip=X     -> 与运行时在 X 上加载到的条目完全一致
        if self.chip is None:
            applied = pt_chip_scope.filter_disabled_all_chips(data)
        else:
            applied = pt_chip_scope.filter_disabled_by_chip(data, self.chip)
        self.applied_keys = set(applied)

        for key, value in applied.items():
            if not isinstance(key, str) or key.startswith("_"):
                continue
            parsed = _KEY_RE.match(key.strip())
            if not parsed:
                self.bad_entries += 1
                continue
            method = parsed.group("method").strip()
            classname = parsed.group("cls").split(".")[-1].strip()
            if not method or not classname:
                self.bad_entries += 1
                continue
            self._index.setdefault(classname, {})[method] = _reason_of(value)
            self.entries += 1

    @property
    def sha256(self) -> str:
        """清单内容的 sha256(首次访问后缓存, 避免 stats() 重复全量读取)。"""
        if self._sha256 is None:
            h = hashlib.sha256()
            with open(self.db_path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            self._sha256 = h.hexdigest()
        return self._sha256

    # ---------------- matching ----------------
    def _methods_for_class(self, classname: str) -> Dict[str, str]:
        cached = self._class_cache.get(classname)
        if cached is not None:
            return cached

        merged: Dict[str, str] = {}
        candidates: Set[str] = set()
        for twin in _twin_variants(classname):
            candidates.update(_prefixes(twin))
        for target in candidates:
            methods = self._index.get(target)
            if methods:
                for method, reason in methods.items():
                    merged.setdefault(method, reason)
        self._class_cache[classname] = merged
        return merged

    def match(self, nodeid: str) -> Optional[str]:
        """命中返回原因字符串, 未命中返回 None。"""
        parsed = _parse_nodeid(nodeid)
        if parsed is None:
            return None
        classname, method = parsed

        methods = self._methods_for_class(classname)
        if methods:
            sanitized = sanitize_method_name(method)
            if method in methods:
                return methods[method]
            if sanitized in methods:
                return methods[sanitized]
            if self.loose_prefix:
                for target, reason in methods.items():
                    if method.startswith(target + "_"):
                        return reason
        return None

    # ---------------- batch ----------------
    def filter_cases(self, cases: Iterable[dict]) -> Tuple[List[dict], List[dict]]:
        kept: List[dict] = []
        skipped: List[dict] = []
        for case in cases:
            nodeid = case.get("nodeid", "")
            reason = self.match(nodeid)
            if reason is None:
                kept.append(case)
                continue
            self.matched_cases += 1
            parsed = _parse_nodeid(nodeid)
            if parsed is not None:
                self._matched_methods.add(parsed)
            skipped.append(
                {
                    "nodeid": _strip_test_prefix(nodeid),
                    "file": case.get("file", ""),
                    "skip_reason": reason,
                    "skip_category": "pt-disabled",
                    "skip_source": "pt-db",
                }
            )
        return kept, skipped

    def stats(self) -> dict:
        return {
            "pt_db": self.db_path.name,
            "pt_db_sha256": self.sha256[:16],
            "pt_db_entries": self.entries,
            "pt_db_bad_entries": self.bad_entries,
            # "all" = chip 未知的 collect 阶段, 只含所有机型都生效的条目
            "pt_db_chip": self.chip or "all",
            "pt_matched_methods": len(self._matched_methods),
            "pt_matched_cases": self.matched_cases,
            "pt_sanitizer": getattr(_sanitizer(), "source", "unknown"),
        }

    def log_stats(self, prefix: str = "[pt-db]") -> None:
        s = self.stats()
        print(
            f"{prefix} db={s['pt_db']} sha256={s['pt_db_sha256']} "
            f"entries={s['pt_db_entries']} chip={s['pt_db_chip']} "
            f"sanitizer={s['pt_sanitizer']} "
            f"matched_methods={s['pt_matched_methods']} "
            f"matched_cases={s['pt_matched_cases']}",
            flush=True,
        )


# ---------------- CLI: 离线校验 ----------------
def _iter_nodeids(payload) -> List[str]:
    if isinstance(payload, dict):
        return [k for k in payload if isinstance(k, str) and not k.startswith("_")]
    nodeids: List[str] = []
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, str):
                nodeids.append(item)
            elif isinstance(item, dict) and item.get("nodeid"):
                nodeids.append(item["nodeid"])
    return nodeids


def _self_test() -> int:
    """内置自校验: 类名孪生、方法名去后缀、参数含 ::、机型限制。

    机型用例的预期值不是"本模块认为应该怎样", 而是运行时 ``_filter_json`` 在对应
    卡型上的实际行为; 其中带说明文字的平台、A1 标记等形态直接取自真实清单
    ``test/unsupported_test_cases/.pytorch-disabled-tests.json``。

        python3 .gitcode/scripts/pt_disabled_matcher.py --self-test
    """
    db = {
        "test_foo (TestFooNPU)": ["https://example.com/1", [""]],
        "test_bar (TestBarPRIVATEUSE1)": "manual reason",
        "test_a2only (TestFooNPU)": ["https://example.com/2", ["A2"]],
        "test_910aonly (TestFooNPU)": ["https://example.com/3", ["910A"]],
        # -- 以下三条形态取自真实清单 --
        "test_transition (TestFooNPU)": ["url", ["Disabled during A1 to A2 chip transition"]],
        "test_a1 (TestFooNPU)": ["url", ["A1"]],
        "test_desc (TestFooNPU)": ["url", ["Dynamo Stream support incomplete: wait_stream()"]],
        # -- 边界形态(真实清单里暂无, 但运行时表达式对它们有确定行为) --
        "test_both (TestFooNPU)": ["url", ["910A", "A2"]],
        "test_strplatform (TestFooNPU)": ["url", "A2"],
        "test_noplatform (TestFooNPU)": ["url", []],
        "test_short (TestFooNPU)": ["url"],
        "_ignored": "metadata",
    }
    F = "a.py::TestFooNPU::"
    ALL = (None, "910A", "A2")
    cases = [
        # (chip, nodeid, expect_hit, 说明)
        # -- 类名孪生 / 前缀 / 后缀剥离 / 参数含 :: --
        (None, "a.py::TestFooPRIVATEUSE1::test_foo", True, "孪生类名"),
        (None, "test/a.py::TestFooNPU::test_foo", True, "test/ 前缀"),
        (None, F + "test_foo_npu_float32", True, "设备+dtype 后缀"),
        (None, "a.py::TestBarNPU::test_bar", True, "反向孪生 + 字符串 value"),
        (None, F + "test_other", False, "方法名不符"),
        (None, "a.py::TestBazNPU::test_foo", False, "类名不符"),
        (None, F + "test_foo[aten::add]", True, "参数 ID 含 ::"),
        (None, F + "test_foo[add]", True, "普通参数化"),
        # -- 无机型限制(含说明文字里带 A2 的条目): 所有卡型生效 --
        *[(c, F + m, True, "无机型限制")
          for c in ALL for m in ("test_transition", "test_a1", "test_desc", "test_noplatform")],
        # -- A2 专属: collect 不剔, 910A 不生效, A2 生效 --
        (None, F + "test_a2only", False, "A2 专属, 卡型未知"),
        ("910A", F + "test_a2only", False, "A2 专属, 在 910A"),
        ("A2", F + "test_a2only", True, "A2 专属, 在 A2"),
        # -- 910A 专属: 对称 --
        (None, F + "test_910aonly", False, "910A 专属, 卡型未知"),
        ("910A", F + "test_910aonly", True, "910A 专属, 在 910A"),
        ("A2", F + "test_910aonly", False, "910A 专属, 在 A2"),
        # -- 同时标两种机型: 运行时在两种卡上都会丢掉 -> 任何地方都不生效 --
        *[(c, F + "test_both", False, "双机型标记") for c in ALL],
        # -- 字符串平台: 运行时按子串匹配 -> 等价于 A2 专属 --
        (None, F + "test_strplatform", False, "字符串平台, 卡型未知"),
        ("910A", F + "test_strplatform", False, "字符串平台, 在 910A"),
        ("A2", F + "test_strplatform", True, "字符串平台, 在 A2"),
        # -- 元数据不完整(len<=1): 运行时丢弃 --
        *[(c, F + "test_short", False, "len<=1 条目") for c in ALL],
    ]
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "pt_db.json"
        db_path.write_text(json.dumps(db, ensure_ascii=False), encoding="utf-8")
        matchers = {chip: PtDisabledMatcher(str(db_path), chip=chip) for chip in ALL}
        failures = 0
        for chip, nodeid, expect_hit, note in cases:
            hit = matchers[chip].match(nodeid) is not None
            ok = hit == expect_hit
            failures += 0 if ok else 1
            print(f"  [{'ok' if ok else 'FAIL'}] (chip={chip or 'None'}) {nodeid} "
                  f"-> {hit} (expect {expect_hit}) {note}")
        print(f"self-test: {len(cases) - failures}/{len(cases)} passed, "
              f"sanitizer={matchers[None].stats()['pt_sanitizer']}")
        return 0 if failures == 0 else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="pt 禁测清单动态转换匹配器")
    parser.add_argument("--db", help=".pytorch-disabled-tests*.json")
    parser.add_argument(
        "--cases",
        help="待匹配 nodeid 列表(JSON 数组 / {nodeid:...} / 含 nodeid 字段的数组)",
    )
    parser.add_argument("--loose", action="store_true", help="启用宽松 _ 边界前缀匹配")
    parser.add_argument(
        "--chip", choices=["910A", "A2"],
        help="按指定卡型评估清单。不传则探测本机卡型 —— 仅当本机就是目标执行机型"
             "(如 NPU worker)时才有意义; 探测失败按卡型未知处理(只保留全机型生效条目)",
    )
    parser.add_argument("--stats-json", help="将统计写入该 JSON 文件")
    parser.add_argument("--show", type=int, default=5, help="打印样例条数")
    parser.add_argument("--self-test", action="store_true",
                        help="运行内置匹配语义自校验(不需要 --db)")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test()
    if not args.db:
        parser.error("--db is required (unless --self-test is given)")

    chip = args.chip or current_chip()
    started = time.time()
    matcher = PtDisabledMatcher(args.db, loose_prefix=args.loose, chip=chip)
    print(
        f"loaded {matcher.entries} entries from {matcher.db_path} "
        f"(bad={matcher.bad_entries}, sanitizer={matcher.stats()['pt_sanitizer']})"
    )

    result: Dict[str, object] = {"stats": matcher.stats()}
    if args.cases:
        payload = json.loads(Path(args.cases).read_text(encoding="utf-8"))
        nodeids = _iter_nodeids(payload)
        hits = [(n, matcher.match(n)) for n in nodeids]
        hit_list = [(n, r) for n, r in hits if r]
        matcher.matched_cases = len(hit_list)
        print(
            f"cases={len(nodeids)} matched={len(hit_list)} "
            f"({len(hit_list) / max(len(nodeids), 1) * 100:.1f}%)"
        )
        for n, r in hit_list[: args.show]:
            print(f"  HIT {n}  <- {r}")
        result["cases"] = {"total": len(nodeids), "matched": len(hit_list)}

    result["stats"] = matcher.stats()
    result["elapsed_sec"] = round(time.time() - started, 2)
    print(f"elapsed={result['elapsed_sec']}s")
    if args.stats_json:
        Path(args.stats_json).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"stats written to {args.stats_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
