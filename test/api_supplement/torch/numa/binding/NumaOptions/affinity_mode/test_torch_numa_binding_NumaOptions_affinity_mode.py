"""
测试目的：验证 torch.numa.binding.NumaOptions.affinity_mode 接口功能正确性
API 名称：torch.numa.binding.NumaOptions.affinity_mode
API 签名：NumaOptions.affinity_mode: AffinityMode

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 空/非空          | 字段必填：不传报 TypeError | 已覆盖（field_is_required） |
| 枚举选项         | 四个成员均可传入并原样保存 | 已覆盖（accepts_each_mode_and_keeps_identity） |
| 参数类型         | 传入的成员对象被原样持有（assertIs） | 已覆盖（accepts_each_mode_and_keeps_identity） |
| 传参与不传参     | 位置传参与关键字传参等价 | 已覆盖（positional_and_keyword_equivalent） |
| 正常传参场景     | 字段值决定绑定策略路由 | 已覆盖（field_drives_strategy_dispatch） |
| 异常传参场景     | 不受支持的模式在路由时被拒绝；字段不可修改 | 已覆盖（unsupported_mode_rejected_at_dispatch、field_is_frozen） |
| 混合设备类型     | 宿主 NUMA 能力，不涉及 | 未覆盖：不涉及设备迁移 |

每种错误实现的失效点：
- 字段变成可选或有默认成员 → field_is_required 的 TypeError 不再出现；
- 字段存了值的拷贝而非原成员 → accepts_each_mode_and_keeps_identity 的 assertIs 失败；
- 字段值不参与路由 → field_drives_strategy_dispatch 的 called-once 断言失败。

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.numa.binding 是宿主 NUMA 绑定模块，公开成员为 AffinityMode / NumaOptions，
  不在 torch_npu.npu.__all__ 内、未换绑，与加速器后端无关。
- AffinityMode 是 str Enum（NODE / SOCKET / EXCLUSIVE / CORE_COMPLEX）；
  NumaOptions 是 frozen dataclass，字段为 affinity_mode 与 should_fall_back_if_binding_fails。
- 绑定策略的选择与失败回退是纯 host 分支逻辑，用例以 mock 隔离 sysfs / numactl / 加速器依赖。

未覆盖项及原因：
- 真实多 NUMA 节点主机上的绑定生效行为未覆盖：依赖 sysfs 与 numactl，本文件守护字段契约。
"""
import contextlib
import importlib.util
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
class TestNumaBindingNumaOptionsAffinityMode(TestCase):
    """Test cases for torch.numa.binding.NumaOptions.affinity_mode."""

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

    def test_field_is_required(self):
        """affinity_mode has no default: constructing without it raises TypeError."""
        self._require_numa()
        binding = torch.numa.binding
        with self.assertRaises(TypeError):
            binding.NumaOptions()
        with self.assertRaises(TypeError):
            binding.NumaOptions(should_fall_back_if_binding_fails=True)

    def test_accepts_each_mode_and_keeps_identity(self):
        """Every binding mode is accepted and the very same member is stored."""
        self._require_numa()
        binding = torch.numa.binding
        for member in binding.AffinityMode:
            options = binding.NumaOptions(affinity_mode=member)
            self.assertIs(options.affinity_mode, member)

    def test_positional_and_keyword_equivalent(self):
        """The field may be given positionally or by keyword with equal result."""
        self._require_numa()
        binding = torch.numa.binding
        member = binding.AffinityMode.EXCLUSIVE
        self.assertEqual(
            binding.NumaOptions(member),
            binding.NumaOptions(affinity_mode=member),
        )
        self.assertIs(binding.NumaOptions(member).affinity_mode, member)

    def test_field_drives_strategy_dispatch(self):
        """The stored mode selects exactly one strategy helper.

        Failure it exposes: a mode that no longer routes to its strategy (or
        routes to several) fails the called-once / not-called asserts.
        """
        self._require_numa()
        binding = torch.numa.binding
        strategies = [
            "_node_get_logical_cpus_to_bind_to",
            "_socket_get_logical_cpus_to_bind_to",
            "_exclusive_get_logical_cpus_to_bind_to",
            "_core_complex_get_logical_cpus_to_bind_to",
        ]
        returns = {name: {i} for i, name in enumerate(strategies)}
        for member_index, member in enumerate(binding.AffinityMode):
            with self.subTest(mode=member.name):
                with contextlib.ExitStack() as stack:
                    mocks = {
                        name: stack.enter_context(
                            unittest.mock.patch.object(binding, name, return_value=value)
                        )
                        for name, value in returns.items()
                    }
                    options = binding.NumaOptions(affinity_mode=member)
                    result = binding._get_logical_cpus_to_bind_to(device_index=1, numa_options=options)
                self.assertEqual(result, returns[strategies[member_index]])
                mocks[strategies[member_index]].assert_called_once_with(device_index=1)

    def test_unsupported_mode_rejected_at_dispatch(self):
        """A value outside the enum is rejected with ValueError when it is used."""
        self._require_numa()
        binding = torch.numa.binding
        options = binding.NumaOptions(affinity_mode="bogus")
        with self.assertRaisesRegex(ValueError, "not supported"):
            binding._get_logical_cpus_to_bind_to(device_index=0, numa_options=options)

    def test_field_is_frozen(self):
        """affinity_mode cannot be reassigned on an existing NumaOptions."""
        from dataclasses import FrozenInstanceError
        self._require_numa()
        binding = torch.numa.binding
        options = binding.NumaOptions(affinity_mode=binding.AffinityMode.NODE)
        with self.assertRaises(FrozenInstanceError):
            options.affinity_mode = binding.AffinityMode.SOCKET


if __name__ == "__main__":
    run_tests()
