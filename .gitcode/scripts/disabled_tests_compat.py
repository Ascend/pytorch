"""用例级黑名单(disabled_testcases.json)到 torch 兼容格式的运行时转换。

原始 DB 格式为 ``{"nodeid": "reason"}``(字符串值, 便于 runner 直接展示 skip
原因); 而 torch 原生 ``check_if_enable`` 在每个 TestCase.setUp 中按
``(issue_url, platforms)`` 二元组解包, 字符串值会抛
``ValueError: too many values to unpack (expected 2)``, 导致所有不 import
``torch_npu.testing`` 的测试文件 100% 崩溃。

本模块只读原始 DB, 在运行时把条目转换为 ``["reason", [""]]``(与
``.pytorch-disabled-tests.json`` 同构, ``platforms=[""]`` 不限定平台),
原始文件不动。转换失败时返回空串, 调用方据此不设置 ``DISABLED_TESTS_FILE``,
即退化为「本层级黑名单不生效」, 而不是让整个分片任务硬失败。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict


def _reason_of(value) -> str:
    """把条目 value 归一化为可读原因。

    原始 DB 是字符串, 兼容文件是 ``[reason, platforms]`` —— 两种格式的
    "取首元素作原因"知识只在这里实现一次。
    """
    if isinstance(value, (list, tuple)):
        return (str(value[0]).strip() if value and value[0] else "") or "disabled test"
    return (str(value).strip() if value else "") or "disabled test"


def load_skip_reasons(src: str) -> Dict[str, str]:
    """读取用例级黑名单(原始 DB 或 torch 兼容格式) -> ``{nodeid: reason}``。

    未配置、文件缺失、解析失败或格式不符时返回 ``{}`` 并告警: 调用方据此
    退化为「本层级黑名单不生效」, 而不是让整个分片任务硬失败。
    """
    if not src:
        return {}
    src_abs = os.path.abspath(src)
    if not os.path.isfile(src_abs):
        print(f"WARNING: disabled testcases not found: {src_abs}; "
              f"case-level blacklist disabled for this run", flush=True)
        return {}
    try:
        with open(src_abs, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        print(f"WARNING: failed to load disabled testcases {src_abs}: {e}; "
              f"case-level blacklist disabled for this run", flush=True)
        return {}
    if not isinstance(data, dict):
        print(f"WARNING: unexpected disabled testcases format in {src_abs}: "
              f"{type(data).__name__}; case-level blacklist disabled for this run",
              flush=True)
        return {}
    return {k: _reason_of(v) for k, v in data.items() if not k.startswith("_")}


def materialize_for_args(args, out_dir: Path) -> str:
    """按命令行参数把 ``--disabled-testcases`` 转换为 torch 兼容文件。

    未配置时返回 ``""``(不启用该层)。
    """
    src = getattr(args, "disabled_testcases", "") or ""
    return materialize_torch_compat_disabled_tests(src, out_dir) if src else ""


def materialize_torch_compat_disabled_tests(src: str, out_dir: Path) -> str:
    """把用例级黑名单转换为 torch ``check_if_enable`` 兼容格式。

    返回转换后文件路径; 输入为空、文件缺失、解析/写盘失败时返回 ``""``,
    表示本次运行不启用 ``DISABLED_TESTS_FILE``(优雅降级)。
    已是二元组的条目原样透传。
    """
    if not src:
        return ""
    src_abs = os.path.abspath(src)
    if not os.path.isfile(src_abs):
        print(f"WARNING: disabled testcases not found: {src_abs}; "
              f"DISABLED_TESTS_FILE disabled for this run", flush=True)
        return ""
    try:
        with open(src_abs, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        print(f"WARNING: failed to load disabled testcases {src_abs}: {e}; "
              f"DISABLED_TESTS_FILE disabled for this run", flush=True)
        return ""
    if not isinstance(data, dict):
        print(f"WARNING: unexpected disabled testcases format in {src_abs}: "
              f"{type(data).__name__}; DISABLED_TESTS_FILE disabled for this run",
              flush=True)
        return ""

    converted = {}
    for k, v in data.items():
        if k.startswith("_"):
            continue
        converted[k] = v if (isinstance(v, list) and len(v) == 2) else [_reason_of(v), [""]]

    out_path = Path(out_dir) / "disabled_testcases_torch_compat.json"
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(converted, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError as e:
        print(f"WARNING: failed to write {out_path}: {e}; "
              f"DISABLED_TESTS_FILE disabled for this run", flush=True)
        return ""
    print(f"Disabled tests (torch-compat): {len(converted)} entries -> {out_path}",
          flush=True)
    return str(out_path)
