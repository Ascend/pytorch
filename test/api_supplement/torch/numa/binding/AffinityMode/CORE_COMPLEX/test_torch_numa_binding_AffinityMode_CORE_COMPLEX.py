"""
测试目的：验证 torch.numa.binding.AffinityMode.CORE_COMPLEX 接口功能正确性
API 名称：torch.numa.binding.AffinityMode.CORE_COMPLEX
API 签名：AffinityMode.CORE_COMPLEX = "core-complex"

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 枚举选项         | 成员名与字符串值；按值 / 按名解析到同一对象 | 已覆盖（member_identity_and_value） |
| 参数类型         | 成员同时是 AffinityMode 与 str | 已覆盖（member_is_str_enum_value） |
| 传参与不传参     | 其余三个成员与本成员互异 | 已覆盖（member_distinct_from_other_modes） |
| 等价类/边界值    | 传入 NumaOptions 后原样保存并序列化为字符串值 | 已覆盖（member_roundtrips_through_numa_options） |
| 正常传参场景     | 成员选择对应的绑定策略，且只调用该策略 | 已覆盖（member_selects_its_binding_strategy） |
| 异常传参场景     | 不适用：枚举成员无入参 | 未覆盖：无异常路径 |
| 混合设备类型     | 宿主 NUMA 能力，不涉及 | 未覆盖：不涉及设备迁移 |

每种错误实现的失效点：
- 成员值写错 → member_identity_and_value 的值 / 按值查找断言失败；
- 该成员路由到错误策略或多调一个策略 → member_selects_its_binding_strategy 的
  assert_called_once_with / assert_not_called 失败。

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.numa.binding 是宿主 NUMA 绑定模块，公开成员为 AffinityMode / NumaOptions，
  不在 torch_npu.npu.__all__ 内、未换绑，与加速器后端无关。
- AffinityMode 是 str Enum（NODE / SOCKET / EXCLUSIVE / CORE_COMPLEX）；
  NumaOptions 是 frozen dataclass，字段为 affinity_mode 与 should_fall_back_if_binding_fails。
- 绑定策略的选择与失败回退是纯 host 分支逻辑，用例以 mock 隔离 sysfs / numactl / 加速器依赖。

未覆盖项及原因：
- 真实多 NUMA 节点主机上的绑定生效行为未覆盖：依赖 sysfs 与 numactl，本文件守护成员契约与路由。
"""
import contextlib
import dataclasses
import enum
import importlib.util
import json
import os
import unittest
import unittest.mock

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
class TestNumaBindingAffinityModeCORE_COMPLEX(TestCase):
    """Test cases for torch.numa.binding.AffinityMode.CORE_COMPLEX."""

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

    def test_member_identity_and_value(self):
        """The member carries its documented name/value and resolves to itself."""
        self._require_numa()
        AffinityMode = torch.numa.binding.AffinityMode
        member = AffinityMode.CORE_COMPLEX
        self.assertEqual(member.name, "CORE_COMPLEX")
        self.assertEqual(member.value, "core-complex")
        self.assertIs(AffinityMode("core-complex"), member)
        self.assertIs(AffinityMode["CORE_COMPLEX"], member)

    def test_member_distinct_from_other_modes(self):
        """The member never equals any of the other three binding modes."""
        self._require_numa()
        AffinityMode = torch.numa.binding.AffinityMode
        member = AffinityMode.CORE_COMPLEX
        for other_name in ('NODE', 'SOCKET', 'EXCLUSIVE'):
            other = AffinityMode[other_name]
            self.assertIsNot(member, other)
            self.assertNotEqual(member, other)
            self.assertNotEqual(member.value, other.value)

    def test_member_is_str_enum_value(self):
        """The member is an AffinityMode instance and compares equal to its str value."""
        self._require_numa()
        AffinityMode = torch.numa.binding.AffinityMode
        member = AffinityMode.CORE_COMPLEX
        self.assertIsInstance(member, AffinityMode)
        self.assertIsInstance(member, enum.Enum)
        self.assertIsInstance(member, str)
        self.assertEqual(member, "core-complex")

    def test_member_selects_its_binding_strategy(self):
        """The mode routes to exactly its own strategy helper with the device index.

        Failure it exposes: a mode mapped to the wrong strategy, or a dispatch
        that calls more than one strategy, fails the called-once / not-called
        asserts below.
        """
        self._require_numa()
        binding = torch.numa.binding
        member = binding.AffinityMode.CORE_COMPLEX
        strategies = [
            "_node_get_logical_cpus_to_bind_to",
            "_socket_get_logical_cpus_to_bind_to",
            "_exclusive_get_logical_cpus_to_bind_to",
            "_core_complex_get_logical_cpus_to_bind_to",
        ]
        returns = {name: {i} for i, name in enumerate(strategies)}
        with contextlib.ExitStack() as stack:
            mocks = {
                name: stack.enter_context(
                    unittest.mock.patch.object(binding, name, return_value=value)
                )
                for name, value in returns.items()
            }
            options = binding.NumaOptions(affinity_mode=member)
            result = binding._get_logical_cpus_to_bind_to(device_index=3, numa_options=options)
        self.assertEqual(result, returns["_core_complex_get_logical_cpus_to_bind_to"])
        mocks["_core_complex_get_logical_cpus_to_bind_to"].assert_called_once_with(device_index=3)
        for name, mock in mocks.items():
            if name != "_core_complex_get_logical_cpus_to_bind_to":
                mock.assert_not_called()

    def test_member_roundtrips_through_numa_options(self):
        """The member is stored as-is in NumaOptions and serializes to its value."""
        self._require_numa()
        binding = torch.numa.binding
        member = binding.AffinityMode.CORE_COMPLEX
        options = binding.NumaOptions(affinity_mode=member)
        self.assertIs(options.affinity_mode, member)
        self.assertEqual(
            json.dumps(dataclasses.asdict(options)["affinity_mode"]), '"core-complex"'
        )


if __name__ == "__main__":
    run_tests()
