"""Parity tests for the pt disabled-test matcher (``pt_disabled_matcher.py``).

The matcher must never carry its own idea of "which chip-scoped entries are in
force": that rule lives in ``pt_chip_scope.py``, a verbatim mirror of the inline
``_filter_json`` expression in the runtime loader
``torch_npu/testing/__init__.py::_get_tests_dict`` (business code, untouched by
CI). These tests pin the mirror to the frozen original expression on the real
lists, for every chip.

Run from the repo root::

    python3 -m pytest .gitcode/scripts/tests -q
"""
import ast
import json
import re
import sys
import types
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPTS_DIR.parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import pt_chip_scope  # noqa: E402
import pt_disabled_matcher as ptm  # noqa: E402

DB_DIR = REPO_ROOT / "test" / "unsupported_test_cases"
DB_FILES = sorted(DB_DIR.glob(".pytorch-disabled-tests*.json"))
MAIN_DB = DB_DIR / ".pytorch-disabled-tests.json"
RUNTIME = REPO_ROOT / "torch_npu" / "testing" / "__init__.py"
CHIPS = ("910A", "A2")
NEEDS_DB = pytest.mark.skipif(not DB_FILES, reason="disabled-tests lists not checked out")


# The verbatim expression that lived inline in torch_npu/testing/__init__.py
# (_get_tests_dict._filter_json) before it was extracted. Frozen on purpose:
# if the shared filter is ever "improved", this is what it must still equal.
def _reference_filter(data, chip):
    drop = "A2" if chip == "910A" else "910A"
    return {k: v for k, v in data.items() if len(v) > 1 and not (v[1] and drop in v[1])}


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _nodeid_for(key):
    parsed = ptm._KEY_RE.match(key.strip())
    cls = parsed.group("cls").split(".")[-1]
    return f"x.py::{cls}::{parsed.group('method').strip()}"


@pytest.fixture(scope="module")
def shared():
    return pt_chip_scope


# ---------------------------------------------------------------- chip scope mirror
@NEEDS_DB
@pytest.mark.parametrize("db_file", DB_FILES, ids=lambda p: p.name)
@pytest.mark.parametrize("chip", CHIPS)
def test_chip_scope_equals_original_filter_json(shared, db_file, chip):
    assert shared.filter_disabled_by_chip(_load(db_file), chip) == _reference_filter(_load(db_file), chip)


def test_chip_scope_edge_shapes(shared):
    """Every platform-field shape seen in the real lists, plus the boundary ones."""
    db = {
        "plain (T)": ["u", [""]],
        "a2 (T)": ["u", ["A2"]],
        "910a (T)": ["u", ["910A"]],
        "transition (T)": ["u", ["Disabled during A1 to A2 chip transition"]],
        "a1 (T)": ["u", ["A1"]],
        "desc (T)": ["u", ["Dynamo Stream support incomplete: wait_stream()"]],
        "both (T)": ["u", ["910A", "A2"]],
        "strplatform (T)": ["u", "A2"],
        "noplatform (T)": ["u", []],
        "short (T)": ["u"],
        "strval (T)": "ab",
    }
    for chip in CHIPS:
        assert shared.filter_disabled_by_chip(db, chip) == _reference_filter(db, chip), chip
    assert set(shared.filter_disabled_all_chips(db)) == {
        "plain (T)", "transition (T)", "a1 (T)", "desc (T)", "noplatform (T)", "strval (T)",
    }


def test_chip_scope_tolerates_unsupported_value_shapes(shared):
    """上游新增 dict / 数值 / null 条目时, 不能抛 KeyError/TypeError 让作业崩溃。"""
    db = {
        "dict (T)": {"reason": "r", "platforms": ["A2"]},
        "int (T)": 3,
        "none (T)": None,
        "bool (T)": True,
    }
    for chip in CHIPS:
        assert shared.filter_disabled_by_chip(db, chip) == {}, chip
    assert shared.filter_disabled_all_chips(db) == {}


def test_matcher_skips_unsupported_value_shapes(tmp_path):
    """形状不可解释的条目降级为"不启用", 并计入 bad_entries。"""
    db = {
        "test_ok (TestFooNPU)": ["u", [""]],
        "test_dict (TestFooNPU)": {"reason": "r", "platforms": ["A2"]},
        "test_int (TestFooNPU)": 3,
    }
    db_path = tmp_path / "pt_db.json"
    db_path.write_text(json.dumps(db), encoding="utf-8")
    matcher = ptm.PtDisabledMatcher(str(db_path))
    assert matcher.match("x.py::TestFooNPU::test_ok") is not None
    assert matcher.match("x.py::TestFooNPU::test_dict") is None
    assert matcher.match("x.py::TestFooNPU::test_int") is None
    assert matcher.bad_entries == 2


def test_chip_from_device_name(shared):
    assert shared.chip_from_device_name("Ascend910A") == "910A"
    assert shared.chip_from_device_name("Ascend910ProA") == "910A"
    assert shared.chip_from_device_name("Ascend910B4") == "A2"
    assert shared.chip_from_device_name("Ascend910C1") == "A2"


# ---------------------------------------------------------------- matcher parity
@NEEDS_DB
@pytest.mark.parametrize("db_file", DB_FILES, ids=lambda p: p.name)
@pytest.mark.parametrize("chip", (None,) + CHIPS)
def test_matcher_index_equals_chip_scope(shared, db_file, chip):
    data = _load(db_file)
    matcher = ptm.PtDisabledMatcher(str(db_file), chip=chip)
    expected = (set(shared.filter_disabled_all_chips(data)) if chip is None
                else set(shared.filter_disabled_by_chip(data, chip)))
    assert matcher.applied_keys == expected
    # every applied entry must be reachable through the index
    for key in expected:
        if key.startswith("_") or not ptm._KEY_RE.match(key.strip()):
            continue
        assert matcher.match(_nodeid_for(key)) is not None, key


@NEEDS_DB
def test_collect_only_drops_entries_in_force_on_every_chip():
    """chip=None (collect) must leave every chip-restricted entry in the shards."""
    data = _load(MAIN_DB)
    on_910a = set(_reference_filter(data, "910A"))
    on_a2 = set(_reference_filter(data, "A2"))
    assert on_910a - on_a2 and on_a2 - on_910a  # the list really is chip-scoped
    collect = ptm.PtDisabledMatcher(str(MAIN_DB))
    assert collect.applied_keys == on_910a & on_a2


@NEEDS_DB
@pytest.mark.parametrize("chip", CHIPS)
def test_matcher_equals_runtime_on_chip(chip):
    """Worker on chip X sees exactly the entries the runtime would load on X."""
    data = _load(MAIN_DB)
    matcher = ptm.PtDisabledMatcher(str(MAIN_DB), chip=chip)
    assert matcher.applied_keys == set(_reference_filter(data, chip))


@NEEDS_DB
def test_transition_entries_are_disabled_on_both_chips():
    """Review 205598355: 'Disabled during A1 to A2 chip transition' is not A2-only."""
    data = _load(MAIN_DB)
    keys = {k for k, v in data.items()
            if isinstance(v, list) and len(v) > 1 and isinstance(v[1], list)
            and "Disabled during A1 to A2 chip transition" in v[1]}
    assert keys, "fixture entries disappeared from the list; keep this test meaningful"
    for chip in CHIPS:
        matcher = ptm.PtDisabledMatcher(str(MAIN_DB), chip=chip)
        for key in keys:
            assert matcher.match(_nodeid_for(key)) is not None, (chip, key)


# ---------------------------------------------------------------- nodeid parsing
@pytest.mark.parametrize("nodeid, expected", [
    ("a.py::TestFooNPU::test_foo", ("TestFooNPU", "test_foo")),
    ("test/a.py::TestFooNPU::test_foo", ("TestFooNPU", "test_foo")),
    ("a.py::TestFooNPU::test_foo[add]", ("TestFooNPU", "test_foo")),
    ("a.py::TestFooNPU::test_foo[aten::add]", ("TestFooNPU", "test_foo")),
    ("a.py::test_foo", None),
    ("test_foo", None),
])
def test_parse_nodeid(nodeid, expected):
    assert ptm._parse_nodeid(nodeid) == expected


# ---------------------------------------------------------------- single source of truth
def test_matcher_delegates_chip_filtering_to_shared_module(tmp_path, monkeypatch):
    """机型规则只来自 pt_chip_scope: 替换共享过滤器后 matcher 必须随之失效。"""
    db = {"test_a (TestFooNPU)": ["u", ["910A"]],
          "test_b (TestFooNPU)": ["u", ["A2"]]}
    db_path = tmp_path / "pt_db.json"
    db_path.write_text(json.dumps(db), encoding="utf-8")
    seen = {}

    def fake_all_chips(data):
        seen["keys"] = set(data)
        return {}

    monkeypatch.setattr(pt_chip_scope, "filter_disabled_all_chips", fake_all_chips)
    matcher = ptm.PtDisabledMatcher(str(db_path))
    assert seen["keys"] == set(db)
    assert matcher.applied_keys == set()


def test_business_code_is_untouched():
    """CI 不反向依赖业务代码: 业务代码不得 import CI 侧模块。"""
    src = RUNTIME.read_text(encoding="utf-8")
    assert "pt_chip_scope" not in src and "pt_disabled_matcher" not in src


@pytest.mark.skipif(not RUNTIME.is_file(), reason="runtime sources not checked out")
def test_runtime_chip_rule_matches_mirror():
    """运行时 _is_910A 的判定行为必须与镜像一致(不依赖源码字面量)。"""
    is_910a, device = _extract_runtime_is_910a()
    for name in ("Ascend910A", "Ascend910P", "Ascend910ProA", "Ascend910B4",
                 "Ascend910C1", ""):
        device.name = name
        expected = (
            pt_chip_scope.chip_from_device_name(name) == pt_chip_scope.CHIP_910A
        )
        assert is_910a() is expected, name


def _extract_runtime_is_910a():
    """从业务代码 AST 里取出 ``_is_910A``, 注入桩后返回 ``(函数, 桩 device)``。

    断言的是判定行为而非源码字面量: 业务代码换行、调整判断顺序或加括号都
    不会让测试误报, 但判定的机型集合变化会让它失败。
    """
    tree = ast.parse(RUNTIME.read_text(encoding="utf-8"))
    fn = next((n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "_is_910A"), None)
    assert fn is not None, "_is_910A 不在运行时实现中, 镜像失去对照物"
    device = types.SimpleNamespace(name="")
    namespace = {"torch_npu": types.SimpleNamespace(
        npu=types.SimpleNamespace(get_device_name=lambda _idx: device.name))}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                 str(RUNTIME), "exec"), namespace)
    return namespace["_is_910A"], device


def test_collect_stage_never_probes_the_chip():
    """Review 205296208 (follow-up): the collect machine's chip is not the shards' chip."""
    src = (SCRIPTS_DIR / "collect_all_cases.py").read_text(encoding="utf-8")
    assert not re.search(r"\bcurrent_chip\s*\(", src)
