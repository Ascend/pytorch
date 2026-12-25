"""Tests for version_mark_filter (collect 阶段 @runIfVersion 过滤)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import version_mark_filter as vmf  # noqa: E402

TARGET = (2, 16)


# ---------------- parse_version_tuple ----------------

def test_parse_torch_dev_version():
    assert vmf.parse_version_tuple("2.16.0.dev20261130+cpu") == (2, 16)
    assert vmf.parse_version_tuple("2.16.0.dev20261130") == (2, 16)
    assert vmf.parse_version_tuple("2.13") == (2, 13)
    assert vmf.parse_version_tuple("2") == (2,)
    assert vmf.parse_version_tuple("release/2.16") == (2, 16)


def test_parse_invalid_version():
    for bad in ("", "abc", "dev"):
        try:
            vmf.parse_version_tuple(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


# ---------------- range ----------------

def test_range_contains():
    assert vmf._range_contains(None, (2, 15), TARGET) is False   # max=2.15 < 2.16
    assert vmf._range_contains(None, (2, 13), TARGET) is False
    assert vmf._range_contains(None, (2, 16), TARGET) is True
    assert vmf._range_contains((2, 14), None, TARGET) is True    # min=2.14
    assert vmf._range_contains((2, 13), None, TARGET) is True
    assert vmf._range_contains((2, 17), None, TARGET) is False
    assert vmf._range_contains((2, 10), (2, 12), TARGET) is False
    assert vmf._range_contains((2, 10), (2, 16), TARGET) is True


# ---------------- helpers ----------------

def write_file(tmp_path, rel, content):
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


IMPORT_LINE = "from version_mark import runIfVersion\n\n\n"


def file_all_out(tmp_path):
    return write_file(tmp_path, "_inductor/test_old.py", IMPORT_LINE + (
        "class TestOld:\n"
        "    @runIfVersion(max=\"2.13\")\n"
        "    def test_a(self):\n"
        "        assert True\n"
    ))


def file_mixed(tmp_path):
    return write_file(tmp_path, "_inductor/test_mixed.py", IMPORT_LINE + (
        "class TestGraphPartitionCodegen:\n"
        "    @runIfVersion(max=\"2.13\")\n"
        "    def test_out(self):\n"
        "        assert True\n"
        "\n"
        "    def test_keep(self):\n"
        "        assert True\n"
        "\n"
        "    @runIfVersion(min=\"2.14\")\n"
        "    def test_in(self):\n"
        "        assert True\n"
    ))


def file_class_decorator(tmp_path):
    return write_file(tmp_path, "_inductor/test_cls.py", IMPORT_LINE + (
        "@runIfVersion(max=\"2.13\")\n"
        "class TestOldCls:\n"
        "    def test_x(self):\n"
        "        assert True\n"
        "\n"
        "    def test_y(self):\n"
        "        assert True\n"
    ))


def file_top_level_func(tmp_path):
    return write_file(tmp_path, "_inductor/test_func.py", IMPORT_LINE + (
        "@runIfVersion(max=\"2.15\")\n"
        "def test_top_out():\n"
        "    assert True\n"
        "\n"
        "\n"
        "def test_top_keep():\n"
        "    assert True\n"
    ))


def file_no_decorator(tmp_path):
    return write_file(tmp_path, "_inductor/test_plain.py", (
        "class TestPlain:\n"
        "    def test_a(self):\n"
        "        assert True\n"
    ))


# ---------------- file-level filter ----------------

def test_filter_files_drops_all_out_file(tmp_path):
    file_all_out(tmp_path)
    kept, dropped = vmf.filter_files(["test/_inductor/test_old.py"], TARGET, tmp_path)
    assert kept == []
    assert len(dropped) == 1
    assert dropped[0]["file"] == "test/_inductor/test_old.py"
    assert "2.16" in dropped[0]["reason"]


def test_filter_files_keeps_mixed_and_plain(tmp_path):
    file_mixed(tmp_path)
    file_no_decorator(tmp_path)
    files = ["test/_inductor/test_mixed.py", "test/_inductor/test_plain.py"]
    kept, dropped = vmf.filter_files(files, TARGET, tmp_path)
    assert kept == files
    assert dropped == []


def test_filter_files_tolerates_syntax_error(tmp_path):
    write_file(tmp_path, "_inductor/test_bad.py", "def (:\n")
    kept, dropped = vmf.filter_files(["test/_inductor/test_bad.py"], TARGET, tmp_path)
    assert kept == ["test/_inductor/test_bad.py"]
    assert dropped == []


def test_filter_files_accepts_path_without_prefix(tmp_path):
    file_all_out(tmp_path)
    kept, dropped = vmf.filter_files(["_inductor/test_old.py"], TARGET, tmp_path)
    assert kept == []
    assert len(dropped) == 1


# ---------------- case-level filter ----------------

def test_filter_cases_drops_out_method_and_parametrized(tmp_path):
    file_mixed(tmp_path)
    cases = [
        {"nodeid": "test/_inductor/test_mixed.py::TestGraphPartitionCodegen::test_out", "file": "test/_inductor/test_mixed.py"},
        {"nodeid": "test/_inductor/test_mixed.py::TestGraphPartitionCodegen::test_out[param0]",
         "file": "test/_inductor/test_mixed.py"},
        {"nodeid": "test/_inductor/test_mixed.py::TestGraphPartitionCodegen::test_keep", "file": "test/_inductor/test_mixed.py"},
        {"nodeid": "test/_inductor/test_mixed.py::TestGraphPartitionCodegen::test_in", "file": "test/_inductor/test_mixed.py"},
    ]
    kept, dropped = vmf.filter_cases(cases, TARGET, tmp_path)
    kept_ids = [c["nodeid"].split("::")[-1] for c in kept]
    assert sorted(kept_ids) == ["test_in", "test_keep"]
    assert len(dropped) == 2
    assert all(d["skip_source"] == "version_mark" for d in dropped)
    assert "runIfVersion" in dropped[0]["skip_reason"]


def test_filter_cases_class_decorator_drops_whole_class(tmp_path):
    file_class_decorator(tmp_path)
    cases = [
        {"nodeid": "test/_inductor/test_cls.py::TestOldCls::test_x", "file": "test/_inductor/test_cls.py"},
        {"nodeid": "test/_inductor/test_cls.py::TestOldCls::test_y", "file": "test/_inductor/test_cls.py"},
    ]
    kept, dropped = vmf.filter_cases(cases, TARGET, tmp_path)
    assert kept == []
    assert len(dropped) == 2


def test_filter_cases_top_level_function(tmp_path):
    file_top_level_func(tmp_path)
    cases = [
        {"nodeid": "test/_inductor/test_func.py::test_top_out", "file": "test/_inductor/test_func.py"},
        {"nodeid": "test/_inductor/test_func.py::test_top_keep", "file": "test/_inductor/test_func.py"},
    ]
    kept, dropped = vmf.filter_cases(cases, TARGET, tmp_path)
    assert [c["nodeid"] for c in kept] == ["test/_inductor/test_func.py::test_top_keep"]
    assert len(dropped) == 1
    assert dropped[0]["nodeid"].endswith("test_top_out")


def test_filter_cases_plain_file_untouched(tmp_path):
    file_no_decorator(tmp_path)
    cases = [{"nodeid": "test/_inductor/test_plain.py::TestPlain::test_a", "file": "test/_inductor/test_plain.py"}]
    kept, dropped = vmf.filter_cases(cases, TARGET, tmp_path)
    assert kept == cases
    assert dropped == []


def test_filter_cases_stacked_decorator_any_out_drops(tmp_path):
    write_file(tmp_path, "_inductor/test_stack.py", IMPORT_LINE + (
        "class TestStack:\n"
        "    @runIfVersion(min=\"2.14\")\n"
        "    @runIfVersion(max=\"2.15\")\n"
        "    def test_stack(self):\n"
        "        assert True\n"
    ))
    cases = [{"nodeid": "test/_inductor/test_stack.py::TestStack::test_stack", "file": "test/_inductor/test_stack.py"}]
    kept, dropped = vmf.filter_cases(cases, TARGET, tmp_path)
    assert kept == []
    assert len(dropped) == 1


def test_filter_cases_positional_args(tmp_path):
    write_file(tmp_path, "_inductor/test_pos.py", IMPORT_LINE + (
        "class TestPos:\n"
        "    @runIfVersion(\"2.10\", \"2.12\")\n"
        "    def test_pos(self):\n"
        "        assert True\n"
        "    @runIfVersion(\"2.14\")\n"
        "    def test_pos2(self):\n"
        "        assert True\n"
    ))
    cases = [
        {"nodeid": "test/_inductor/test_pos.py::TestPos::test_pos", "file": "test/_inductor/test_pos.py"},
        {"nodeid": "test/_inductor/test_pos.py::TestPos::test_pos2", "file": "test/_inductor/test_pos.py"},
    ]
    kept, dropped = vmf.filter_cases(cases, TARGET, tmp_path)
    assert [c["nodeid"].split("::")[-1] for c in kept] == ["test_pos2"]
    assert len(dropped) == 1


def test_filter_cases_missing_file_kept(tmp_path):
    cases = [{"nodeid": "test/_inductor/test_gone.py::TestGone::test_a", "file": "test/_inductor/test_gone.py"}]
    kept, dropped = vmf.filter_cases(cases, TARGET, tmp_path)
    assert kept == cases
    assert dropped == []


def test_detect_torch_version_mock(monkeypatch):
    import subprocess as sp

    class R:
        returncode = 0
        stdout = "2.16.0.dev20261130+cpu\n"
        stderr = ""

    monkeypatch.setattr(sp, "run", lambda *a, **k: R())
    assert vmf.detect_torch_version() == (2, 16)


# ---------------- 回归: (None, method) 兜底键误剔除 (PR !52052 检视意见) ----------------

def test_filter_cases_same_name_module_func_and_class_method(tmp_path):
    # 模块级 test_x 过期(max=2.13), 类方法 test_x 无装饰器:
    # 类方法只按 (owner, method) 匹配, 不得命中模块级过期记录
    write_file(tmp_path, "_inductor/test_dup.py", IMPORT_LINE + (
        "@runIfVersion(max=\"2.13\")\n"
        "def test_x():\n"
        "    assert True\n"
        "\n"
        "class TestSame:\n"
        "    def test_x(self):\n"
        "        assert True\n"
    ))
    cases = [
        {"nodeid": "test/_inductor/test_dup.py::TestSame::test_x",
         "file": "test/_inductor/test_dup.py"},
        {"nodeid": "test/_inductor/test_dup.py::test_x",
         "file": "test/_inductor/test_dup.py"},
    ]
    kept, dropped = vmf.filter_cases(cases, TARGET, tmp_path)
    assert [c["nodeid"] for c in kept] == ["test/_inductor/test_dup.py::TestSame::test_x"]
    assert len(dropped) == 1
    assert dropped[0]["nodeid"] == "test/_inductor/test_dup.py::test_x"


# ---------------- 回归: 外部基类继承用例对 AST 不可见 (PR !52052 检视意见) ----------------

def test_filter_files_keeps_file_with_external_base(tmp_path):
    # 基类不在本文件定义 (如 TestCase): 基类继承的 test_ 方法静态扫描不可见,
    # 即使本地方法全部过期也不得整文件剔除
    write_file(tmp_path, "_inductor/test_ext.py", (
        "from torch.testing._internal.common_utils import TestCase\n"
        "from version_mark import runIfVersion\n\n\n"
        "class TestX(TestCase):\n"
        "    @runIfVersion(max=\"2.13\")\n"
        "    def test_old(self):\n"
        "        assert True\n"
    ))
    kept, dropped = vmf.filter_files(["test/_inductor/test_ext.py"], TARGET, tmp_path)
    assert kept == ["test/_inductor/test_ext.py"]
    assert dropped == []


def test_filter_files_still_drops_local_base_all_out(tmp_path):
    # 基类在本文件定义、可见用例全部过期: 整文件剔除优化不失效
    write_file(tmp_path, "_inductor/test_localbase.py", IMPORT_LINE + (
        "class _LocalBase:\n"
        "    def helper(self):\n"
        "        pass\n"
        "\n"
        "class TestAllOut(_LocalBase):\n"
        "    @runIfVersion(max=\"2.13\")\n"
        "    def test_a(self):\n"
        "        assert True\n"
    ))
    kept, dropped = vmf.filter_files(["test/_inductor/test_localbase.py"], TARGET, tmp_path)
    assert kept == []
    assert len(dropped) == 1
