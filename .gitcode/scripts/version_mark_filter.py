#!/usr/bin/env python3
"""收集期 @runIfVersion 过滤工具 (nightly collect 阶段).

按当前 torch 版本识别 test 文件/类/方法上的 ``@runIfVersion(min=..., max=...)``
装饰器 (语义见 ``test/version_mark.py``): 装饰器声明的版本区间不包含当前
torch 主.次版本时, 在用例收集阶段直接剔除, 不进入分片, 也不再依赖运行时
``CI_VERSION_MIN/CI_VERSION_MAX`` 跳过.

规则 (与 ``test/version_mark.py`` 一致, 版本取 major.minor 元组, 区间闭端点,
``None`` 表示该侧无界):
- 文件级: 文件存在装饰器且**所有**装饰器区间都不含当前版本 -> 整文件不收集
  (省掉一次 ``pytest --collect-only``); 任一测试类继承"非本文件定义"的基类时
  保守放行 (基类继承来的用例对 AST 不可见), 由用例级过滤处理;
- 用例级(混合文件): 类装饰器作用于该类全部用例; 方法装饰器作用于该方法
  (含参数化变体, 匹配时忽略 ``[...]`` 后缀); 同一目标叠加多个装饰器时,
  任一区间不含当前版本即剔除;
- 无装饰器的文件/类/方法照常收集; 文件解析失败时保守放行。

用法::

    from version_mark_filter import filter_files, filter_cases

    kept_files, dropped_files = filter_files(files, (2, 16), test_dir)
    kept_cases, dropped_cases = filter_cases(cases, (2, 16), test_dir)
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

VersionTuple = Tuple[int, ...]

DECORATOR_NAME = "runIfVersion"

__all__ = [
    "parse_version_tuple",
    "detect_torch_version",
    "filter_files",
    "filter_cases",
    "FileVersionInfo",
]


def parse_version_tuple(ver: str) -> VersionTuple:
    """把版本字符串解析成 ``(major, minor)`` 元组.

    兼容 ``2.16.0.dev20261130+cpu`` / ``2.13`` / ``release/2.16`` 等写法,
    只取前两段纯数字 (major.minor), 与装饰器 ``"2.13"`` 的比较粒度一致。
    """
    ver = ver.split("+")[0].strip()
    if "/" in ver:
        ver = ver.rsplit("/", 1)[-1]
    if not ver:
        raise ValueError("empty version string")
    nums: List[int] = []
    for part in ver.split("."):
        if part.isdigit() and len(nums) < 2:
            nums.append(int(part))
        else:
            break
    if not nums:
        raise ValueError(f"invalid version string: {ver!r}")
    return tuple(nums)


def detect_torch_version(python_exe: Optional[str] = None) -> Optional[VersionTuple]:
    """通过 ``import torch; torch.__version__`` 探测当前 torch 主.次版本."""
    exe = python_exe or sys.executable
    try:
        result = subprocess.run(
            [exe, "-c", "import torch; print(torch.__version__)"],
            capture_output=True, text=True, timeout=180,
        )
        if result.returncode != 0:
            return None
        lines = [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
        if not lines:
            return None
        return parse_version_tuple(lines[-1])
    except Exception:
        return None


def _version_str(ver: Optional[VersionTuple]) -> str:
    return ".".join(str(x) for x in ver) if ver else "inf"


def _range_contains(
    dec_min: Optional[VersionTuple],
    dec_max: Optional[VersionTuple],
    target: VersionTuple,
) -> bool:
    """装饰器区间 [dec_min, dec_max] 是否包含 target (闭区间, None 无界)."""
    if dec_max is not None and dec_max < target:
        return False
    if dec_min is not None and dec_min > target:
        return False
    return True


def _decorator_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _extract_min_max(call: ast.Call) -> Tuple[Optional[str], Optional[str]]:
    """从 Call 节点提取 min/max 字符串 (兼容位置参数/关键字参数)."""
    result: Dict[str, str] = {}
    for kw in call.keywords:
        if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            result[kw.arg] = kw.value.value
    pos_params = ["min", "max"]
    for i, a in enumerate(call.args):
        if i < len(pos_params) and pos_params[i] not in result:
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                result[pos_params[i]] = a.value
    return result.get("min"), result.get("max")


def _iter_version_decorators(node: ast.AST):
    """产出 (node, min_str, max_str): node 自身装饰器列表里的每个 runIfVersion."""
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return
    for dec in node.decorator_list:
        call = dec if isinstance(dec, ast.Call) else None
        if call is None and isinstance(dec, ast.Attribute) and isinstance(dec.value, ast.Call):
            call = dec.value
        if call is None:
            continue
        if _decorator_name(call) != DECORATOR_NAME:
            continue
        min_str, max_str = _extract_min_max(call)
        yield node, min_str, max_str


class FileVersionInfo:
    """单个 test 文件的 @runIfVersion 解析结果."""

    def __init__(self, path: str):
        self.path = path
        self.has_decorators = False
        self.any_in_range = False
        # 是否存在未被 runIfVersion 装饰的测试方法 (test_ 开头)
        # 如果有, 即使所有装饰器都 out-of-range 也不能丢整文件
        # (未装饰的用例仍需收集, 由用例级过滤处理混合文件)
        self.has_undecorated_tests = False
        # 是否存在继承自"非本文件定义"基类的测试类 (如 TestCase/外部基类)
        # pytest 会收集基类继承来的 test_ 方法, 它们不在本文件 AST 内,
        # 静态扫描不可见; 置位后整文件保守放行, 由用例级过滤兜底
        self.has_external_base = False
        # 类名 -> 不含当前版本的原因描述
        self.out_classes: Dict[str, str] = {}
        # (类名或 None, 方法名) -> 不含当前版本的原因描述
        self.out_methods: Dict[Tuple[Optional[str], str], str] = {}

    @property
    def drop_whole_file(self) -> bool:
        """整文件丢弃: 有装饰器且全部 out-of-range, 且没有未装饰的测试方法,
        且没有继承外部基类的测试类.

        混合文件 (部分方法有装饰器、部分没有) 不丢整文件;
        继承外部基类的文件也不丢 (基类用例对静态扫描不可见),
        保留后由用例级过滤剔除 out-of-range 的用例。
        """
        if not self.has_decorators or self.any_in_range:
            return False
        if self.has_external_base:
            return False
        return not self.has_undecorated_tests


def _parse_decorated_range(
    min_str: Optional[str], max_str: Optional[str], target: VersionTuple
) -> Tuple[bool, str]:
    """返回 (是否包含当前版本, 人类可读原因). 解析失败时保守视为包含."""
    try:
        dec_min = parse_version_tuple(min_str) if min_str is not None else None
        dec_max = parse_version_tuple(max_str) if max_str is not None else None
    except ValueError:
        return True, ""
    contains = _range_contains(dec_min, dec_max, target)
    reason = (
        f"runIfVersion(min={min_str or '0'}, max={max_str or 'inf'}) "
        f"不含 torch {'.'.join(str(x) for x in target)}"
    )
    return contains, reason


def parse_file(path: Path, target: VersionTuple) -> Optional[FileVersionInfo]:
    """解析单个 test 文件; 语法/编码错误返回 None (保守放行)."""
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except (SyntaxError, OSError, ValueError):
        return None

    info = FileVersionInfo(str(path))
    defined_classes = {
        n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
    }

    def visit(node: ast.AST, class_chain: Sequence[str], cls_version_dec: bool = False) -> None:
        """递归访问 AST 节点.

        cls_version_dec: 当前所在类是否有 runIfVersion 装饰器,
        类级装饰器作用于全部方法, 其中的方法不算"未装饰"。
        """
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                chain = list(class_chain) + [child.name]
                child_cls_dec = False
                # 基类不是本文件定义的类 (或无法静态识别的表达式) 时,
                # 基类携带的 test_ 方法对本扫描不可见, 保守放行整文件
                for base in child.bases:
                    if isinstance(base, ast.Name):
                        base_name = base.id
                    elif isinstance(base, ast.Attribute):
                        base_name = base.attr
                    else:
                        base_name = None
                    if base_name is None or base_name not in defined_classes:
                        info.has_external_base = True
                for _, min_str, max_str in _iter_version_decorators(child):
                    child_cls_dec = True
                    info.has_decorators = True
                    contains, reason = _parse_decorated_range(min_str, max_str, target)
                    if contains:
                        info.any_in_range = True
                    else:
                        info.out_classes.setdefault(child.name, reason)
                visit(child, chain, cls_version_dec=child_cls_dec)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                owner = class_chain[-1] if class_chain else None
                has_version_dec = False
                for _, min_str, max_str in _iter_version_decorators(child):
                    has_version_dec = True
                    info.has_decorators = True
                    contains, reason = _parse_decorated_range(min_str, max_str, target)
                    if contains:
                        info.any_in_range = True
                    else:
                        info.out_methods.setdefault((owner, child.name), reason)
                # 追踪未装饰的测试方法 (test_ 开头):
                # - 方法自己没有 runIfVersion 装饰器
                # - 且所在类也没有 runIfVersion 装饰器 (类级装饰器覆盖全部方法)
                # 满足这两个条件才是真正的"未装饰", 混合文件不丢整文件
                if not has_version_dec and not cls_version_dec and child.name.startswith("test"):
                    info.has_undecorated_tests = True
                visit(child, class_chain)
            else:
                visit(child, class_chain)

    visit(tree, [])
    return info


def _resolve_file(file_str: str, test_dir: Path) -> Optional[Path]:
    """兼容 'test/xx.py' 与 'xx.py' 两种写法, 返回磁盘上的真实路径."""
    candidates = []
    rel = file_str
    if rel.startswith("test/"):
        rel = rel[len("test/"):]
    candidates.append(test_dir / rel)
    candidates.append(test_dir / file_str)
    for c in candidates:
        if c.is_file():
            return c
    return None


class _FileInfoCache:
    def __init__(self, test_dir: Path, target: VersionTuple):
        self.test_dir = test_dir
        self.target = target
        self._cache: Dict[str, Optional[FileVersionInfo]] = {}
        self.missing: set = set()

    def get(self, file_str: str) -> Optional[FileVersionInfo]:
        key = file_str[len("test/"):] if file_str.startswith("test/") else file_str
        if key in self._cache:
            return self._cache[key]
        path = _resolve_file(file_str, self.test_dir)
        info = parse_file(path, self.target) if path is not None else None
        if info is None and path is None:
            self.missing.add(file_str)
        self._cache[key] = info
        return info


def filter_files(
    test_files: Sequence[str],
    target: VersionTuple,
    test_dir: Path,
) -> Tuple[List[str], List[Dict[str, str]]]:
    """文件级过滤: 所有 @runIfVersion 区间都不含当前版本的文件直接跳过.

    Returns:
        (保留的文件列表, 剔除记录 [{"file":..., "reason":...}])
    """
    cache = _FileInfoCache(Path(test_dir), target)
    kept: List[str] = []
    dropped: List[Dict[str, str]] = []
    for f in test_files:
        info = cache.get(f)
        if info is not None and info.drop_whole_file:
            reason = (f"所有 @runIfVersion 装饰器区间均不含 torch "
                      f"{'.'.join(str(x) for x in target)}")
            dropped.append({"file": f, "reason": reason})
        else:
            kept.append(f)
    return kept, dropped


def _split_nodeid(nodeid: str) -> Tuple[str, List[str], str]:
    """拆 nodeid -> (file, class_chain, method); 忽略各级 ``[...]`` 参数化后缀."""
    parts = nodeid.split("::")
    file_part = parts[0] if parts else nodeid
    class_chain = [p.split("[", 1)[0] for p in parts[1:-1]]
    method = parts[-1].split("[", 1)[0] if len(parts) >= 2 else ""
    return file_part, class_chain, method


def filter_cases(
    cases: Sequence[Dict],
    target: VersionTuple,
    test_dir: Path,
) -> Tuple[List[Dict], List[Dict]]:
    """用例级过滤 (针对保留的混合文件).

    cases 元素: {"nodeid": "test/x.py::Class::test_y[param]", "file": "test/x.py"}
    Returns:
        (保留 cases, 剔除记录 [{"nodeid","file","skip_reason","skip_category","skip_source"}])
    """
    cache = _FileInfoCache(Path(test_dir), target)
    kept: List[Dict] = []
    dropped: List[Dict] = []
    for case in cases:
        nodeid = case.get("nodeid", "")
        file_part, class_chain, method = _split_nodeid(nodeid)
        info = cache.get(case.get("file") or file_part)
        reason = ""
        if info is not None and info.out_classes:
            for cls in class_chain:
                if cls in info.out_classes:
                    reason = info.out_classes[cls]
                    break
        if not reason and info is not None and info.out_methods:
            owner = class_chain[-1] if class_chain else None
            if (owner, method) in info.out_methods:
                reason = info.out_methods[(owner, method)]
        if reason:
            dropped.append({
                "nodeid": nodeid,
                "file": case.get("file", file_part),
                "skip_reason": reason,
                "skip_category": "version_mark",
                "skip_source": "version_mark",
            })
        else:
            kept.append(case)
    return kept, dropped
