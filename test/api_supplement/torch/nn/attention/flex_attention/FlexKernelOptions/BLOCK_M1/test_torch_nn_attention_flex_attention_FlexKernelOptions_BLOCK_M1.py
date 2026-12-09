# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.BLOCK_M1 键功能正确性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.BLOCK_M1
API 签名：BLOCK_M1: NotRequired[int]；TypedDict 可选键，文档要求反向以 'bwd_BLOCK_M1' 前缀经
          flex_attention(kernel_options=...) 传入

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 空/非空 | 前向不传 kernel_options 与显式传 bwd_BLOCK_M1 | 已覆盖（forward_unaffected_by_bwd_key 两路对照） |
| 枚举选项/边界值 | bwd_BLOCK_M1 合法分块 16、32 | 已覆盖（backward_value_matrix 逐值 subTest） |
| 参数类型 | 注解 int、NotRequired 可选键、非运行时类属性 | 已覆盖（key_metadata） |
| 传参与不传参 | 显式传 bwd_ 前缀键；前向不传该键 | 已覆盖（backward_* / forward_unaffected_by_bwd_key） |
| 前缀契约 | 文档要求 bwd_ 前缀；TypedDict 仅声明裸键 BLOCK_M1 | 已覆盖（typed_dict_instance 用 bwd_ 键走公开入口） |
| 正常传参场景 | 反向输出与 dQ/dK/dV 对照 CPU Golden | 已覆盖（backward_value_matrix / with_valid_block_n1） |
| 异常传参场景 | 该键自身无稳定异常路径 | 未覆盖：eager 分解不消费取值，_apply_kernel_options 不校验该键 |
| 组合键 | bwd_BLOCK_M1 与 bwd_BLOCK_N1 合法组合 | 已覆盖（with_valid_block_n1，16/32 满足整除） |
| 调用方字典 | 公开调用后传入 dict 未被改写 | 已覆盖（caller_dict_not_mutated） |
| 混合设备类型 | q/k/v 必须同设备 | 未覆盖：flex_attention 校验同设备，无合法混合输入场景 |

未覆盖项及原因：
- 平台限制（本环境实测 2026-12-02，Ascend910B4，torch 2.15.0+cpu / torch_npu 2.15.0.dev20261118）：
  * eager 数学路径不读取 kernel_options（torch/_higher_order_ops/flex_attention.py:177-217）；
  * 上游 inductor 的反向 kernel 确实消费 bwd_BLOCK_M1
    （torch/_inductor/kernel/flex/flex_attention.py:1077-1164，剥 bwd_ 前缀后 setdefault BLOCK_M1），
    但本环境 torch.compile(flex_attention) 抛
    torch._inductor.exc.InductorError: SympifyError: [2, 64, 32]，fused 反向不可观察；
  * torch_npu 走独立 tiling 生成，随后 cur_kernel_options.update(cfg) 覆盖用户传入的分块值
    （torch_npu/_inductor/kernel/flex_attention.py），且 config generator 只认裸键
    （torch_npu/_inductor/kernel/flex_attention_config_generator.py）；
  * 910B4 不在 fused flex 声明支持的型号内（torch_npu/_inductor/docs/feature/flex_attention/overview.md）。
  结论：本文件已验证“该键的接受性与 eager 数值”，kernel 调参效果未验证；不能据此声称
  fused kernel 不消费该键。
- 未融合 eager 公开入口告警 materializes full scores，且不消费 bwd_BLOCK_M1 的分块取值；
  反向梯度经 eager 分解在设备上计算，用于校验数值正确性。
- 混合设备：flex_attention 要求 q/k/v 位于同一设备，无合法的 CPU/NPU 混合输入场景。
"""
import math
import os
import typing
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Device probing happens only when the supplement tests really run. Plain CI
# collection skips these tests before any device import or init happens. The
# backward path of flex_attention needs an accelerator, so a CPU-only host
# skips in setUp with an environment reason instead of faking a reference.
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        npu_is_available = torch.npu.is_available()
    except (ImportError, AttributeError):
        npu_is_available = False
    if npu_is_available:
        DEVICE_NAME = 'npu'
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

from torch.nn.attention.flex_attention import (
    FlexKernelOptions,
    flex_attention,
)


def _golden_forward_backward(query, key, value, grad_out):
    """Reference fp32 output and gradients from a manual CPU autograd graph."""
    q = query.float().clone().requires_grad_(True)
    k = key.float().clone().requires_grad_(True)
    v = value.float().clone().requires_grad_(True)
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    out = torch.matmul(torch.softmax(scores, dim=-1), v)
    out.backward(grad_out.float())
    return out.detach(), q.grad, k.grad, v.grad


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFlexKernelOptionsBlockM1(TestCase):
    """Cases for FlexKernelOptions.BLOCK_M1, documented as 'bwd_BLOCK_M1'."""

    TOL = {"rtol": 1e-4, "atol": 1e-5}

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        if self.device_name == 'cpu':
            self.skipTest("Environment has no NPU/CUDA accelerator")
        torch.manual_seed(0)
        self.q_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.k_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.v_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.grad_out_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)

    def _device_inputs(self, requires_grad=False):
        q = self.q_cpu.to(self.device_name).requires_grad_(requires_grad)
        k = self.k_cpu.to(self.device_name).requires_grad_(requires_grad)
        v = self.v_cpu.to(self.device_name).requires_grad_(requires_grad)
        return q, k, v

    def _run_backward(self, kernel_options):
        """Run the public entry with the given options and return out and grads."""
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        out.backward(self.grad_out_cpu.to(self.device_name))
        return out.float().cpu(), q.grad.float().cpu(), k.grad.float().cpu(), v.grad.float().cpu()

    def _assert_matches_golden(self, out, grads, golden_out, golden_grads):
        torch.testing.assert_close(out.float().cpu(), golden_out, **self.TOL)
        for grad, expected in zip(grads, golden_grads):
            torch.testing.assert_close(grad.float().cpu(), expected, **self.TOL)

    def test_block_m1_key_metadata(self):
        """BLOCK_M1 is an optional int TypedDict key, not a runtime class attribute."""
        # Fails if the key is removed (assertIn), made required
        # (__required_keys__ check), or annotated with a non-int type
        # (get_type_hints assertIs).
        self.assertIn("BLOCK_M1", FlexKernelOptions.__annotations__)
        self.assertIn("BLOCK_M1", FlexKernelOptions.__optional_keys__)
        self.assertNotIn("BLOCK_M1", FlexKernelOptions.__required_keys__)
        hints = typing.get_type_hints(FlexKernelOptions)
        self.assertIs(int, hints["BLOCK_M1"])
        # TypedDict keys are type metadata, not runtime class attributes.
        self.assertFalse(hasattr(FlexKernelOptions, "BLOCK_M1"))

    def test_block_m1_backward_value_matrix(self):
        """bwd_BLOCK_M1 accepts values 16 and 32; each matches the CPU golden.

        Eager execution never consumes the block value (the math path ignores
        kernel_options), so this checks acceptance and backward numerics, not
        the fused tiling schedule.
        """
        golden_out, gq, gk, gv = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu
        )
        for block in (16, 32):
            with self.subTest(block_m1=block):
                # Fails if the public entry rejects a documented legal block
                # value, or if the backward pass returns wrong dQ/dK/dV.
                out, qg, kg, vg = self._run_backward({"bwd_BLOCK_M1": block})
                self._assert_matches_golden(out, (qg, kg, vg), golden_out, (gq, gk, gv))

    def test_block_m1_backward_with_valid_block_n1(self):
        """bwd_BLOCK_M1=16 with bwd_BLOCK_N1=32 keeps the reference gradients.

        The pair satisfies the kernel constraint BLOCK_N1 % BLOCK_M1 == 0, so
        it is a legal documented combination rather than an invalid one.
        """
        # Fails if combining the two backward block knobs is rejected on the
        # public path, or if tiling the pair perturbs the gradient values.
        out, qg, kg, vg = self._run_backward(
            {"bwd_BLOCK_M1": 16, "bwd_BLOCK_N1": 32}
        )
        golden_out, gq, gk, gv = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu
        )
        self._assert_matches_golden(out, (qg, kg, vg), golden_out, (gq, gk, gv))

    def test_block_m1_typed_dict_instance(self):
        """A FlexKernelOptions instance carrying the documented bwd_ key is accepted.

        FlexKernelOptions declares only the bare BLOCK_M1 field; the documented
        backward spelling 'bwd_BLOCK_M1' is a runtime dict key supplied at the
        call, because the fwd_/bwd_ prefix lives in the option-processing layer
        rather than in the TypedDict declaration. The instance is therefore
        built with the prefixed keyword and passed through the public entry.
        """
        kernel_options: FlexKernelOptions = FlexKernelOptions(bwd_BLOCK_M1=32)
        self.assertEqual({"bwd_BLOCK_M1": 32}, dict(kernel_options))
        # Fails if the TypedDict instance form cannot carry the documented
        # prefixed key through the public entry, or if the result deviates.
        out, qg, kg, vg = self._run_backward(kernel_options)
        golden_out, gq, gk, gv = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu
        )
        self._assert_matches_golden(out, (qg, kg, vg), golden_out, (gq, gk, gv))

    def test_block_m1_forward_unaffected_by_bwd_key(self):
        """Forward with bwd_BLOCK_M1 matches the no-options path and the CPU golden.

        Eager execution never reads kernel_options, so a backward-only knob
        must not change forward numerics; this checks acceptance and isolation,
        not the fused forward schedule.
        """
        q, k, v = self._device_inputs()
        baseline = flex_attention(q, k, v)
        with_key = flex_attention(q, k, v, kernel_options={"bwd_BLOCK_M1": 32})
        golden = torch.matmul(
            torch.softmax(
                torch.matmul(self.q_cpu, self.k_cpu.transpose(-2, -1))
                / math.sqrt(self.q_cpu.size(-1)),
                dim=-1,
            ),
            self.v_cpu,
        )
        # Fails if the bwd-only key perturbs the forward result or if the
        # unfused forward math is wrong.
        torch.testing.assert_close(baseline.float().cpu(), golden, **self.TOL)
        torch.testing.assert_close(with_key.float().cpu(), golden, **self.TOL)
        self.assertTrue(torch.equal(baseline, with_key))

    def test_block_m1_caller_dict_not_mutated(self):
        """The public flex_attention call leaves the caller's kernel_options intact."""
        options = {"bwd_BLOCK_M1": 32}
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=options)
        out.backward(self.grad_out_cpu.to(self.device_name))
        # Fails if the implementation writes defaults (BACKEND, PRESCALE_QK,
        # ...) back into the caller dict, strips the bwd_ prefix, or otherwise
        # mutates the caller-owned object.
        self.assertEqual({"bwd_BLOCK_M1": 32}, options)


if __name__ == "__main__":
    run_tests()
