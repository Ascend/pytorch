"""
测试目的：验证 torch.numa.binding.AffinityMode 接口功能正确性
API 名称：torch.numa.binding.AffinityMode
API 签名：class AffinityMode(str, Enum)

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 枚举选项         | 四个成员的名称与字符串值逐一核对 | 已覆盖（members_and_values） |
| 参数类型         | str + Enum 双继承，成员同时是两种类型 | 已覆盖（is_str_enum） |
| 传参与不传参     | 按值查找、按名查找均返回同一成员 | 已覆盖（lookup_by_value_and_name） |
| 等价类/边界值    | 未知值 / 未知名被拒绝；成员两两互异 | 已覆盖（lookup_rejects_unknown、values_pairwise_distinct） |
| 正常传参场景     | 成员按字符串值参与序列化（asdict 后的日志/信标入参） | 已覆盖（serializes_as_plain_str） |
| 异常传参场景     | 未知值 ValueError、未知名 KeyError | 已覆盖（lookup_rejects_unknown） |
| 混合设备类型     | 宿主 NUMA 能力，不涉及 | 未覆盖：不涉及设备迁移 |

每种错误实现的失效点：
- 少一个成员 / 值写错 → members_and_values 的集合相等断言失败；
- 按值或按名查找返回新对象 → lookup_by_value_and_name 的 assertIs 失败；
- 两个成员值相同 → values_pairwise_distinct 失败。

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.numa.binding 是宿主 NUMA 绑定模块，公开成员为 AffinityMode / NumaOptions，
  不在 torch_npu.npu.__all__ 内、未换绑，与加速器后端无关。
- AffinityMode 是 str Enum（NODE / SOCKET / EXCLUSIVE / CORE_COMPLEX）；
  NumaOptions 是 frozen dataclass，字段为 affinity_mode 与 should_fall_back_if_binding_fails。
- 绑定策略的选择与失败回退是纯 host 分支逻辑，用例以 mock 隔离 sysfs / numactl / 加速器依赖。

未覆盖项及原因：
- 真实多 NUMA 节点主机上的绑定生效行为未覆盖：依赖 sysfs 与 numactl，本文件守护枚举契约。
"""
import enum
import importlib.util
import json
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Only probe devices when the supplement suite actually runs; default CI
# collection skips via the class-level skipUnless below.
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (plain CUDA/CPU box): fall back to stdlib TestCase.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestNumaBindingAffinityMode(TestCase):
    """Test cases for torch.numa.binding.AffinityMode."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    def _require_numa(self):
        """Guard: the host NUMA binding module must be importable in this build.

        torch.numa.binding is a host-side API (no accelerator path), so a build
        without the module cannot evaluate these contracts at all. This is a
        legitimate environment SKIP, stated as an explicit dependency check.

        ``import torch`` does not import the submodule (its package ``__init__``
        is empty), so ``hasattr(torch, "numa")`` only reports whether some other
        module happened to import it. Probe the module itself with ``find_spec``
        and import it explicitly instead.
        """
        if importlib.util.find_spec("torch.numa.binding") is None:
            self.skipTest("torch.numa.binding is not importable in this build: "
                          "the host NUMA binding module is missing")
        importlib.import_module("torch.numa.binding")

    def _affinity_mode(self):
        self._require_numa()
        return torch.numa.binding.AffinityMode

    def test_members_and_values(self):
        """The enum exposes exactly the four documented binding modes."""
        AffinityMode = self._affinity_mode()
        self.assertEqual(
            {(member.name, member.value) for member in AffinityMode},
            {
                ("NODE", "node"),
                ("SOCKET", "socket"),
                ("EXCLUSIVE", "exclusive"),
                ("CORE_COMPLEX", "core-complex"),
            },
        )

    def test_is_str_enum(self):
        """Every member is both an AffinityMode and a plain str."""
        AffinityMode = self._affinity_mode()
        self.assertTrue(issubclass(AffinityMode, str))
        self.assertTrue(issubclass(AffinityMode, enum.Enum))
        for member in AffinityMode:
            self.assertIsInstance(member, AffinityMode)
            self.assertIsInstance(member, str)

    def test_lookup_by_value_and_name(self):
        """Value lookup and name lookup resolve to the very same member object."""
        AffinityMode = self._affinity_mode()
        for member in AffinityMode:
            self.assertIs(AffinityMode(member.value), member)
            self.assertIs(AffinityMode[member.name], member)

    def test_lookup_rejects_unknown(self):
        """An unknown value raises ValueError and an unknown name raises KeyError."""
        AffinityMode = self._affinity_mode()
        with self.assertRaises(ValueError):
            AffinityMode("bogus")
        with self.assertRaises(KeyError):
            AffinityMode["BOGUS"]

    def test_values_pairwise_distinct(self):
        """The four members carry four different values and never compare equal."""
        AffinityMode = self._affinity_mode()
        members = list(AffinityMode)
        self.assertEqual(len(members), 4)
        values = [member.value for member in members]
        self.assertEqual(len(set(values)), 4)
        for i, left in enumerate(members):
            for right in members[i + 1:]:
                self.assertIsNot(left, right)
                self.assertNotEqual(left, right)

    def test_serializes_as_plain_str(self):
        """Members serialize as their string value, as asdict(numa_options) relies on."""
        AffinityMode = self._affinity_mode()
        expected = {
            AffinityMode.NODE: '"node"',
            AffinityMode.SOCKET: '"socket"',
            AffinityMode.EXCLUSIVE: '"exclusive"',
            AffinityMode.CORE_COMPLEX: '"core-complex"',
        }
        for member, dumped in expected.items():
            self.assertEqual(json.dumps(member), dumped)


if __name__ == "__main__":
    run_tests()
