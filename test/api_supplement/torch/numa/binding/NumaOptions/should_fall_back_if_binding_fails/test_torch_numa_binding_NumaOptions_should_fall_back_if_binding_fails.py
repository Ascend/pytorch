"""
测试目的：验证 torch.numa.binding.NumaOptions.should_fall_back_if_binding_fails 接口功能正确性
API 名称：torch.numa.binding.NumaOptions.should_fall_back_if_binding_fails
API 签名：NumaOptions.should_fall_back_if_binding_fails: bool = False

覆盖维度表：
| 覆盖维度         | 说明 | 覆盖情况 |
|------------------|------|----------|
| 空/非空          | 缺省为 False；显式 True / False 原样保存 | 已覆盖（default_is_false、explicit_values_roundtrip） |
| 参数类型         | 字段值是 bool，按真值分支 | 已覆盖（explicit_values_roundtrip） |
| 传参与不传参     | 省略等价于显式 False | 已覆盖（default_is_false） |
| 等价类/边界值    | True 时绑定失败不抛出；False 时原异常抛出 | 已覆盖（false_reraises_binding_failure、true_returns_original_command） |
| 正常传参场景     | True 时记录告警并继续；被装饰函数照常执行 | 已覆盖（true_logs_warning_and_continues、false_prevents_wrapped_function_from_running） |
| 异常传参场景     | False 时绑定失败原样抛出 | 已覆盖（false_reraises_binding_failure） |
| 混合设备类型     | 宿主 NUMA 能力，不涉及 | 未覆盖：不涉及设备迁移 |

每种错误实现的失效点：
- 默认值写成 True → default_is_false 失败；
- True 分支仍然抛出 → true_returns_original_command 的 assertRaises 不再出现；
- False 分支吞掉异常 → false_reraises_binding_failure 的 assertRaisesRegex 失败；
- 回退时没有记录告警 → true_logs_warning_and_continues 的 assertLogs 失败。

绑定失败用 mock 注入（不依赖机器上是否有 numactl / 加速器），失败分支本身是真实执行。

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.numa.binding 是宿主 NUMA 绑定模块，公开成员为 AffinityMode / NumaOptions，
  不在 torch_npu.npu.__all__ 内、未换绑，与加速器后端无关。
- AffinityMode 是 str Enum（NODE / SOCKET / EXCLUSIVE / CORE_COMPLEX）；
  NumaOptions 是 frozen dataclass，字段为 affinity_mode 与 should_fall_back_if_binding_fails。
- 绑定策略的选择与失败回退是纯 host 分支逻辑，用例以 mock 隔离 sysfs / numactl / 加速器依赖。

未覆盖项及原因：
- 真实多 NUMA 节点主机上的绑定生效行为未覆盖：依赖 sysfs 与 numactl，本文件守护回退开关契约。
"""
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
class TestNumaBindingNumaOptionsFallback(TestCase):
    """Test cases for torch.numa.binding.NumaOptions.should_fall_back_if_binding_fails."""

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

    def _options(self, **kwargs):
        self._require_numa()
        return torch.numa.binding.NumaOptions(
            affinity_mode=torch.numa.binding.AffinityMode.NODE, **kwargs
        )

    def _wrap_with_forced_failure(self, options):
        """Call the command-wrapping entry with the binding step forced to fail."""
        self._require_numa()
        binding = torch.numa.binding
        with unittest.mock.patch.object(
            binding,
            "_get_validated_logical_cpus_to_bind_to",
            side_effect=RuntimeError("forced binding failure"),
        ):
            return binding._maybe_wrap_command_args_with_numa_binding(
                ("python", "train.py"), device_index=0, numa_options=options
            )

    def test_default_is_false(self):
        """Omitting the flag yields exactly False, equal to passing False."""
        self.assertIs(self._options().should_fall_back_if_binding_fails, False)
        self.assertEqual(self._options(), self._options(should_fall_back_if_binding_fails=False))

    def test_explicit_values_roundtrip(self):
        """True and False are stored as the given booleans."""
        self.assertIs(self._options(should_fall_back_if_binding_fails=True).should_fall_back_if_binding_fails, True)
        self.assertIs(self._options(should_fall_back_if_binding_fails=False).should_fall_back_if_binding_fails, False)

    def test_false_reraises_binding_failure(self):
        """With the flag off, a binding failure propagates as the original error."""
        with self.assertRaisesRegex(RuntimeError, "forced binding failure"):
            self._wrap_with_forced_failure(self._options(should_fall_back_if_binding_fails=False))

    def test_true_returns_original_command(self):
        """With the flag on, the original command tuple is returned untouched."""
        command = ("python", "train.py")
        self._require_numa()
        binding = torch.numa.binding
        with unittest.mock.patch.object(
            binding,
            "_get_validated_logical_cpus_to_bind_to",
            side_effect=RuntimeError("forced binding failure"),
        ):
            result = binding._maybe_wrap_command_args_with_numa_binding(
                command, device_index=0, numa_options=self._options(should_fall_back_if_binding_fails=True)
            )
        self.assertIs(result, command)

    def test_true_logs_warning_and_continues(self):
        """With the flag on, the failure is reported as a warning and execution continues."""
        self._require_numa()
        binding = torch.numa.binding
        options = self._options(should_fall_back_if_binding_fails=True)
        with unittest.mock.patch.object(
            binding,
            "_get_validated_logical_cpus_to_bind_to",
            side_effect=RuntimeError("forced binding failure"),
        ):
            with self.assertLogs("torch.numa.binding", level="WARNING") as logs:
                result = binding._maybe_apply_numa_binding_to_current_process(
                    device_index=0, numa_options=options
                )
        self.assertIsNone(result)
        warnings = [record for record in logs.output if record.startswith("WARNING:")]
        self.assertEqual(len(warnings), 1)
        self.assertIn("Continuing executing without applying NUMA binding", warnings[0])

    def test_false_prevents_wrapped_function_from_running(self):
        """The decorator path: flag off aborts before the call, flag on runs the function."""
        self._require_numa()
        binding = torch.numa.binding
        calls = []

        def target(value):
            calls.append(value)
            return value * 2

        guarded = binding._maybe_wrap_with_numa_binding(
            target, device_index=0, numa_options=self._options(should_fall_back_if_binding_fails=False)
        )
        lenient = binding._maybe_wrap_with_numa_binding(
            target, device_index=0, numa_options=self._options(should_fall_back_if_binding_fails=True)
        )
        with unittest.mock.patch.object(
            binding,
            "_get_validated_logical_cpus_to_bind_to",
            side_effect=RuntimeError("forced binding failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "forced binding failure"):
                guarded(21)
            self.assertEqual(calls, [])
            self.assertEqual(lenient(21), 42)
        self.assertEqual(calls, [21])


if __name__ == "__main__":
    run_tests()
