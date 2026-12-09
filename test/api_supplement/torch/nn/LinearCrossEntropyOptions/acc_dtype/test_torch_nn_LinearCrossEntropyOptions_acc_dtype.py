# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.LinearCrossEntropyOptions.acc_dtype 接口功能正确性
API 名称：torch.nn.LinearCrossEntropyOptions.acc_dtype
API 签名：acc_dtype: torch.dtype | None = None（dataclass 字段，构造参数 acc_dtype=...）

说明：acc_dtype 是 LinearCrossEntropyOptions 的累加精度字段。None 表示调用时自动解析：
按 PyTorch 2.15 源码 _adjust/_resolve_auto_acc_dtype，仅在 acc_policy="auto" 且输入为
fp16/bf16 且设备为 CPU 或具备混合精度 mm 的 CUDA 时解析为 torch.float32，其余情况
（含 device=None、显式非 auto 策略、NPU 设备）保持输入 dtype。显式值始终优先。
仅接受 None/fp16/bf16/fp32/fp64，其余值在 dataclass __post_init__ 校验即抛 ValueError。
公开分块入口只接受“输入 dtype 与 acc_dtype 相同，或 fp16/bf16 输入配 fp32 累加”，
其余组合由 _check_acc_dtype_compatible（linear_cross_entropy.py:1158-1166）抛 RuntimeError。

平台限制（源码依据，不作为“已通过”结论）：
- NPU 未注册进 _resolve_auto_acc_dtype：该函数只处理 cuda/cpu 分支
  （linear_cross_entropy_options.py:187-200），因此 NPU 上 acc_dtype=None 经 _adjust
  回落到输入 dtype（linear_cross_entropy_options.py:299-309）。这是文档允许的
  “otherwise to the input dtype” 回落，不能据此宣称 NPU 自动混合精度已生效；
  需要 fp32 累加时必须显式传 acc_dtype=torch.float32。
- fp64 仅可被内部 _adjust 解析（配置层），公共入口对“非 fp64 输入的 fp64 累加”以及
  “fp64 输入配 fp32/fp16 累加”均抛 RuntimeError；fp64 同 dtype 公共调用在 NPU 上会因
  aclnnMm 不支持 DT_DOUBLE 失败，故本文件不断言 fp64 正向数值。
- fp32 与 fp16 内部累加的差异落在 fp16/bf16 输出分辨率量级，数值容差无法区分；
  acc_dtype 是否真正下传由 test_linear_cross_entropy_forwards_acc_dtype_to_op 以
  位置实参捕获证明，数值对照只验证结果符合 float64 参考实现。

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况及对应方法 |
|----------|------|--------------------|
| 空/非空 | 默认 None、显式 None 与显式 dtype | 已覆盖（_default_none） |
| 枚举选项 | None/fp16/bf16/fp32/fp64 全部合法构造值 | 已覆盖（_valid_values） |
| 参数类型 | torch.dtype 单例保持（assertIs）；非 dtype/非法 dtype 拒绝 | 已覆盖（_valid_values/_invalid_raises） |
| 传参与不传参 | 省略（默认 None）与显式传参 | 已覆盖（_default_none/_valid_values） |
| 等价类/边界值 | fp64 内部解析边界、CPU fp16/bf16 等价类 | 已覆盖（_adjust_fp64_boundary_keeps_input） |
| 正常传参场景 | _adjust 解析、显式优先、非 auto 策略、冻结不可变 | 已覆盖（_adjust_resolution/_non_auto/_explicit_wins） |
| 设备解析 | 目标加速器上 _adjust 的解析结果（NPU 回落输入 dtype） | 已覆盖（_adjust_accelerator_resolution） |
| 公开入口正向 | fp16 前向/反向、bf16+fp32 累加前向/反向、默认路径反向、bias 梯度 | 已覆盖（public_forward/backward、bf16_*、default_*、linear_bias_*） |
| 内部转发证明 | mock 捕获分块算子位置实参中的 acc_dtype | 已覆盖（_forwards_acc_dtype_to_op） |
| 异常传参场景 | 非法构造 dtype ValueError；公开非法组合及 fp64 组合 RuntimeError | 已覆盖（_invalid_raises/_public_incompatible/_public_fp64） |
| 混合设备类型 | acc_dtype 是配置字段，无多 Tensor 输入 | 未覆盖（见下） |

未覆盖项及原因：
- 混合设备类型：acc_dtype 是配置字段；F.linear_cross_entropy 的异构输入设备由该 API
  自身契约约束，不在本字段范围，故不构造跨设备断言。
- NPU 自动混合精度：受上述 _resolve_auto_acc_dtype 未注册 NPU 限制，默认 None 回落
  输入 dtype；用例显式断言该回落，不把平台限制记为混合精度通过。
- fp64 正向数值：NPU aclnnMm 不支持 DT_DOUBLE，公共 fp64 正向调用会以真实错误暴露，
  本文件只覆盖 fp64 非法组合的 RuntimeError，不断言其数值通过。

注意：纯 Python 字段契约按取值、校验与解析结果断言；公开入口的浮点 Tensor 输出以 CPU
     上 float64 参考实现（F.linear + F.cross_entropy）为 Golden，使用
     torch.testing.assert_close 对照；不以 CPU 分块结果（accurate 策略）与 NPU 结果
     （compact 策略）互比作为 acc_dtype 等价证据。
"""
import os
import unittest
from unittest import mock

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Probe the accelerator only when supplement tests actually run; regular CI
# collection skips the class below and never initializes a device.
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

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLinearCrossEntropyOptionsAccDtype(TestCase):
    """Test cases for the acc_dtype field of LinearCrossEntropyOptions."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _adjust(self, options=None, dtype=torch.float16, device=None):
        options = torch.nn.LinearCrossEntropyOptions() if options is None else options
        return options._adjust(
            num_batches=8,
            in_features=4,
            num_classes=10,
            dtype=dtype,
            device=device,
        )

    def _cpu_golden(self, input_cpu, weight_cpu, target_cpu):
        # Docstring reference implementation evaluated in float64 on the CPU.
        logits = torch.nn.functional.linear(input_cpu.double(), weight_cpu.double())
        return torch.nn.functional.cross_entropy(logits, target_cpu)

    def _half_batch(self, num_batches=16, in_features=4, num_classes=10, seed=10,
                    dtype=torch.float16):
        generator = torch.Generator().manual_seed(seed)
        input_cpu = torch.randn(num_batches, in_features, generator=generator)
        weight_cpu = torch.randn(num_classes, in_features, generator=generator)
        target_cpu = torch.randint(0, num_classes, (num_batches,), generator=generator)
        return input_cpu.to(dtype), weight_cpu.to(dtype), target_cpu

    def _fp64_reference_backward(self, input_cpu, weight_cpu, target_cpu, bias_cpu=None):
        reference_input = input_cpu.double().requires_grad_(True)
        reference_weight = weight_cpu.double().requires_grad_(True)
        reference_bias = None
        if bias_cpu is not None:
            reference_bias = bias_cpu.double().requires_grad_(True)
        logits = torch.nn.functional.linear(reference_input, reference_weight, reference_bias)
        reference_loss = torch.nn.functional.cross_entropy(logits, target_cpu)
        reference_loss.backward()
        return reference_loss, reference_input.grad, reference_weight.grad, (
            None if reference_bias is None else reference_bias.grad
        )

    def test_acc_dtype_default_none(self):
        """Omitted acc_dtype resolves to the documented None sentinel."""
        self.assertIsNone(torch.nn.LinearCrossEntropyOptions().acc_dtype)
        self.assertIsNone(torch.nn.LinearCrossEntropyOptions(acc_dtype=None).acc_dtype)

    def test_acc_dtype_valid_values(self):
        """All documented dtypes are accepted and stored as dtype singletons."""
        for dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            options = torch.nn.LinearCrossEntropyOptions(acc_dtype=dtype)
            self.assertIs(options.acc_dtype, dtype)

    def test_acc_dtype_invalid_raises(self):
        """Non-float accumulators and non-dtype values raise ValueError."""
        for dtype in (torch.int64, torch.int32, torch.complex64, "float32"):
            with self.assertRaisesRegex(ValueError, "acc_dtype"):
                torch.nn.LinearCrossEntropyOptions(acc_dtype=dtype)

    def test_acc_dtype_adjust_resolution(self):
        """_adjust resolves None per (dtype, device) per the documented rule."""
        # CPU low-precision input resolves None to fp32 accumulation.
        resolved = self._adjust(dtype=torch.float16, device=torch.device("cpu"))
        self.assertIs(resolved.acc_dtype, torch.float32)
        resolved = self._adjust(dtype=torch.bfloat16, device=torch.device("cpu"))
        self.assertIs(resolved.acc_dtype, torch.float32)
        # Without a device hint the input dtype is kept.
        resolved = self._adjust(dtype=torch.float16, device=None)
        self.assertIs(resolved.acc_dtype, torch.float16)
        # Non-low-precision input keeps its own dtype.
        resolved = self._adjust(dtype=torch.float32, device=torch.device("cpu"))
        self.assertIs(resolved.acc_dtype, torch.float32)
        # An explicit value always wins over auto resolution.
        resolved = self._adjust(
            options=torch.nn.LinearCrossEntropyOptions(acc_dtype=torch.float32),
            dtype=torch.float16,
            device=None,
        )
        self.assertIs(resolved.acc_dtype, torch.float32)

    def test_acc_dtype_adjust_fp64_boundary_keeps_input(self):
        """fp64 is accepted by the internal _adjust config path, never auto-upgraded.

        This only records the private resolution rule; it is not evidence that a
        public fp64 accumulator is legal. The public rejection of mismatched fp64
        combinations is asserted in test_acc_dtype_public_fp64_combo_raises.
        """
        resolved = self._adjust(dtype=torch.float64, device=torch.device("cpu"))
        self.assertIs(resolved.acc_dtype, torch.float64)
        resolved = self._adjust(
            options=torch.nn.LinearCrossEntropyOptions(acc_dtype=torch.float64),
            dtype=torch.float16,
            device=torch.device("cpu"),
        )
        self.assertIs(resolved.acc_dtype, torch.float64)

    def test_acc_dtype_adjust_non_auto_policy_keeps_input(self):
        """None under an explicit non-'auto' acc_policy resolves to input dtype."""
        # The docstring promises fp32 only under acc_policy="auto"; an explicit
        # "accurate"/"compact" must keep fp16 even on CPU.
        for policy in ("accurate", "compact"):
            options = torch.nn.LinearCrossEntropyOptions(acc_policy=policy)
            resolved = self._adjust(options=options, dtype=torch.float16, device=torch.device("cpu"))
            self.assertIs(resolved.acc_dtype, torch.float16)
            self.assertEqual(resolved.acc_policy, policy)

    def test_acc_dtype_adjust_explicit_wins_immutable(self):
        """Explicit acc_dtype wins and _adjust leaves the frozen receiver intact."""
        options = torch.nn.LinearCrossEntropyOptions(acc_dtype=torch.float64)
        resolved = options._adjust(
            num_batches=8,
            in_features=4,
            num_classes=10,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )
        self.assertIs(resolved.acc_dtype, torch.float64)
        self.assertIsNot(resolved, options)
        self.assertIs(options.acc_dtype, torch.float64)
        default_options = torch.nn.LinearCrossEntropyOptions()
        default_options._adjust(
            num_batches=8,
            in_features=4,
            num_classes=10,
            dtype=torch.float16,
            device=torch.device("cpu"),
        )
        self.assertIsNone(default_options.acc_dtype)

    def test_acc_dtype_adjust_accelerator_resolution(self):
        """_adjust on the target accelerator follows the documented device rule."""
        if self.device.type == "cpu":
            self.skipTest("no NPU or CUDA device available")
        for dtype in (torch.float16, torch.bfloat16):
            resolved = self._adjust(dtype=dtype, device=self.device)
            if self.device.type == "cuda":
                major, _ = torch.cuda.get_device_capability(self.device)
                supported = major >= (8 if dtype == torch.bfloat16 else 7)
                expected = torch.float32 if supported else dtype
            else:
                # _resolve_auto_acc_dtype only registers cpu/cuda branches, so
                # other accelerators (NPU) fall back to the input dtype.
                expected = dtype
            self.assertIs(resolved.acc_dtype, expected)

    def test_acc_dtype_public_incompatible_combo_raises(self):
        """Public entry rejects accumulators outside fp16/bf16 input -> fp32 acc."""
        input_half, weight_half, target_cpu = self._half_batch(seed=14)
        combos = (
            (torch.float32, torch.float16),
            (torch.float16, torch.float64),
            (torch.bfloat16, torch.float16),
        )
        for input_dtype, acc_dtype in combos:
            device_input = input_half.to(input_dtype).to(self.device)
            device_weight = weight_half.to(input_dtype).to(self.device)
            options = torch.nn.LinearCrossEntropyOptions(acc_dtype=acc_dtype)
            # _check_acc_dtype_compatible raises for every listed combination.
            with self.assertRaisesRegex(RuntimeError, "float32 acc_dtype"):
                torch.nn.functional.linear_cross_entropy(
                    device_input,
                    device_weight,
                    target_cpu.to(self.device),
                    options=options,
                )

    def test_acc_dtype_public_fp64_combo_raises(self):
        """Public entry rejects fp64 acc for fp64 input and fp16/bf16 acc for fp64 input."""
        input_fp64, weight_fp64, target_cpu = self._half_batch(seed=15, dtype=torch.float64)
        for acc_dtype in (torch.float32, torch.float16):
            options = torch.nn.LinearCrossEntropyOptions(acc_dtype=acc_dtype)
            with self.assertRaisesRegex(RuntimeError, "float32 acc_dtype"):
                torch.nn.functional.linear_cross_entropy(
                    input_fp64.to(self.device),
                    weight_fp64.to(self.device),
                    target_cpu.to(self.device),
                    options=options,
                )

    def test_linear_cross_entropy_acc_dtype_public_forward(self):
        """Public F.linear_cross_entropy runs the chunked path and matches fp64 golden."""
        input_half, weight_half, target_cpu = self._half_batch(seed=10)
        golden = self._cpu_golden(input_half, weight_half, target_cpu)
        for acc_dtype in (None, torch.float32):
            actual = torch.nn.functional.linear_cross_entropy(
                input_half.to(self.device),
                weight_half.to(self.device),
                target_cpu.to(self.device),
                options=torch.nn.LinearCrossEntropyOptions(acc_dtype=acc_dtype),
            )
            self.assertEqual(actual.dtype, torch.float16)
            self.assertEqual(actual.device.type, self.device.type)
            torch.testing.assert_close(actual.cpu().double(), golden, rtol=2e-3, atol=2e-3)

    def test_linear_cross_entropy_acc_dtype_public_backward(self):
        """Public chunked backward with acc_dtype=float32 matches CPU autograd."""
        input_half, weight_half, target_cpu = self._half_batch(seed=11)
        cpu_loss, cpu_input_grad, cpu_weight_grad, _ = self._fp64_reference_backward(
            input_half, weight_half, target_cpu
        )
        device_input = input_half.to(self.device).requires_grad_(True)
        device_weight = weight_half.to(self.device).requires_grad_(True)
        loss = torch.nn.functional.linear_cross_entropy(
            device_input,
            device_weight,
            target_cpu.to(self.device),
            options=torch.nn.LinearCrossEntropyOptions(acc_dtype=torch.float32),
        )
        self.assertEqual(loss.dtype, torch.float16)
        loss.backward()
        self.assertIsNotNone(device_input.grad)
        self.assertIsNotNone(device_weight.grad)
        self.assertEqual(device_input.grad.dtype, torch.float16)
        self.assertEqual(device_weight.grad.dtype, torch.float16)
        torch.testing.assert_close(
            loss.detach().cpu().double(), cpu_loss.detach(), rtol=2e-3, atol=2e-3
        )
        torch.testing.assert_close(
            device_input.grad.cpu().double(), cpu_input_grad, rtol=2e-2, atol=2e-3
        )
        torch.testing.assert_close(
            device_weight.grad.cpu().double(), cpu_weight_grad, rtol=2e-2, atol=2e-3
        )

    def test_linear_cross_entropy_bf16_acc_fp32_forward_backward(self):
        """bf16 input with acc_dtype=fp32 produces bf16 loss/grads matching fp64 golden."""
        input_bf16, weight_bf16, target_cpu = self._half_batch(seed=21, dtype=torch.bfloat16)
        cpu_loss, cpu_input_grad, cpu_weight_grad, _ = self._fp64_reference_backward(
            input_bf16, weight_bf16, target_cpu
        )
        device_input = input_bf16.to(self.device).requires_grad_(True)
        device_weight = weight_bf16.to(self.device).requires_grad_(True)
        loss = torch.nn.functional.linear_cross_entropy(
            device_input,
            device_weight,
            target_cpu.to(self.device),
            options=torch.nn.LinearCrossEntropyOptions(acc_dtype=torch.float32),
        )
        self.assertEqual(loss.dtype, torch.bfloat16)
        loss.backward()
        self.assertIsNotNone(device_input.grad)
        self.assertIsNotNone(device_weight.grad)
        self.assertEqual(device_input.grad.dtype, torch.bfloat16)
        self.assertEqual(device_weight.grad.dtype, torch.bfloat16)
        torch.testing.assert_close(
            loss.detach().cpu().double(), cpu_loss.detach(), rtol=2e-2, atol=1e-2
        )
        torch.testing.assert_close(
            device_input.grad.cpu().double(), cpu_input_grad, rtol=2e-2, atol=1e-2
        )
        torch.testing.assert_close(
            device_weight.grad.cpu().double(), cpu_weight_grad, rtol=2e-2, atol=1e-2
        )

    def test_linear_cross_entropy_default_acc_dtype_backward(self):
        """Default options resolve None on the device and still backpropagate correctly."""
        input_half, weight_half, target_cpu = self._half_batch(seed=11)
        cpu_loss, cpu_input_grad, cpu_weight_grad, _ = self._fp64_reference_backward(
            input_half, weight_half, target_cpu
        )
        device_input = input_half.to(self.device).requires_grad_(True)
        device_weight = weight_half.to(self.device).requires_grad_(True)
        loss = torch.nn.functional.linear_cross_entropy(
            device_input,
            device_weight,
            target_cpu.to(self.device),
            options=torch.nn.LinearCrossEntropyOptions(),
        )
        self.assertEqual(loss.dtype, torch.float16)
        loss.backward()
        self.assertIsNotNone(device_input.grad)
        self.assertIsNotNone(device_weight.grad)
        self.assertEqual(device_input.grad.dtype, torch.float16)
        self.assertEqual(device_weight.grad.dtype, torch.float16)
        self.assertTrue(torch.isfinite(device_input.grad).all().item())
        self.assertTrue(torch.isfinite(device_weight.grad).all().item())
        torch.testing.assert_close(
            loss.detach().cpu().double(), cpu_loss.detach(), rtol=2e-3, atol=2e-3
        )
        torch.testing.assert_close(
            device_input.grad.cpu().double(), cpu_input_grad, rtol=2e-2, atol=2e-3
        )
        torch.testing.assert_close(
            device_weight.grad.cpu().double(), cpu_weight_grad, rtol=2e-2, atol=2e-3
        )

    def test_linear_cross_entropy_linear_bias_backward(self):
        """linear_bias.requires_grad=True with acc_dtype=fp32 yields a correct bias grad."""
        input_half, weight_half, target_cpu = self._half_batch(seed=12)
        generator = torch.Generator().manual_seed(3)
        bias_cpu = torch.randn(weight_half.shape[0], generator=generator).half()
        cpu_loss, _, _, cpu_bias_grad = self._fp64_reference_backward(
            input_half, weight_half, target_cpu, bias_cpu
        )
        device_input = input_half.to(self.device).requires_grad_(True)
        device_weight = weight_half.to(self.device).requires_grad_(True)
        device_bias = bias_cpu.to(self.device).requires_grad_(True)
        loss = torch.nn.functional.linear_cross_entropy(
            device_input,
            device_weight,
            target_cpu.to(self.device),
            linear_bias=device_bias,
            options=torch.nn.LinearCrossEntropyOptions(acc_dtype=torch.float32),
        )
        self.assertEqual(loss.dtype, torch.float16)
        loss.backward()
        self.assertIsNotNone(device_bias.grad)
        self.assertEqual(device_bias.grad.dtype, torch.float16)
        self.assertEqual(device_bias.grad.shape, device_bias.shape)
        torch.testing.assert_close(
            loss.detach().cpu().double(), cpu_loss.detach(), rtol=2e-3, atol=2e-3
        )
        torch.testing.assert_close(
            device_bias.grad.cpu().double(), cpu_bias_grad, rtol=2e-2, atol=2e-3
        )

    def test_linear_cross_entropy_forwards_acc_dtype_to_op(self):
        """Prove acc_dtype is forwarded as a real op argument (not just tolerated)."""
        from torch.nn.modules import linear_cross_entropy as lce_module

        input_half, weight_half, target_cpu = self._half_batch(seed=13)
        golden = self._cpu_golden(input_half, weight_half, target_cpu)
        captured = {}
        original_scalar = lce_module._linear_cross_entropy_batch_chunked
        original_none = lce_module._linear_cross_entropy_batch_chunked_no_reduction

        def scalar_probe(*args, **kwargs):
            captured['scalar'] = args
            return original_scalar(*args, **kwargs)

        def no_reduction_probe(*args, **kwargs):
            captured['none'] = args
            return original_none(*args, **kwargs)

        num_batches, in_features = input_half.shape
        resolved_default = torch.nn.LinearCrossEntropyOptions()._adjust(
            num_batches=num_batches,
            in_features=in_features,
            num_classes=weight_half.shape[0],
            dtype=torch.float16,
            device=self.device,
        ).acc_dtype
        if self.device.type == "npu":
            # NPU is not registered in _resolve_auto_acc_dtype, so None falls back.
            self.assertIs(resolved_default, torch.float16)

        with mock.patch.object(
            lce_module, "_linear_cross_entropy_batch_chunked", side_effect=scalar_probe
        ) as scalar_mock:
            with mock.patch.object(
                lce_module,
                "_linear_cross_entropy_batch_chunked_no_reduction",
                side_effect=no_reduction_probe,
            ) as none_mock:
                explicit = torch.nn.functional.linear_cross_entropy(
                    input_half.to(self.device),
                    weight_half.to(self.device),
                    target_cpu.to(self.device),
                    options=torch.nn.LinearCrossEntropyOptions(acc_dtype=torch.float32),
                )
                # Scalar op positional layout: ... batch_chunk_size(8), acc_policy(9),
                # acc_dtype(10). Explicit fp32 must reach the op verbatim.
                self.assertEqual(scalar_mock.call_count, 1)
                self.assertGreaterEqual(len(captured['scalar']), 11)
                self.assertIs(captured['scalar'][10], torch.float32)
                torch.testing.assert_close(
                    explicit.cpu().double(), golden, rtol=2e-3, atol=2e-3
                )

                default = torch.nn.functional.linear_cross_entropy(
                    input_half.to(self.device),
                    weight_half.to(self.device),
                    target_cpu.to(self.device),
                    options=torch.nn.LinearCrossEntropyOptions(),
                )
                # None must be resolved before the op; on NPU that is the input dtype.
                self.assertIs(captured['scalar'][10], resolved_default)
                torch.testing.assert_close(
                    default.cpu().double(), golden, rtol=2e-3, atol=2e-3
                )

                none_result = torch.nn.functional.linear_cross_entropy(
                    input_half.to(self.device),
                    weight_half.to(self.device),
                    target_cpu.to(self.device),
                    reduction="none",
                    options=torch.nn.LinearCrossEntropyOptions(acc_dtype=torch.float32),
                )
                # no_reduction op layout: ... batch_chunk_size(6), acc_policy(7),
                # acc_dtype(8).
                self.assertEqual(none_mock.call_count, 1)
                self.assertGreaterEqual(len(captured['none']), 9)
                self.assertIs(captured['none'][8], torch.float32)
                self.assertEqual(none_result.shape, (num_batches,))
                torch.testing.assert_close(
                    none_result.mean().cpu().double(), golden, rtol=2e-3, atol=2e-3
                )


if __name__ == "__main__":
    run_tests()
