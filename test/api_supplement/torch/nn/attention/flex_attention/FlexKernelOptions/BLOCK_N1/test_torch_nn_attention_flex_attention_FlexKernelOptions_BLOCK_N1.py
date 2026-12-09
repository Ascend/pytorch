# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.BLOCK_N1 键功能正确性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.BLOCK_N1
API 签名：BLOCK_N1: NotRequired[int]；TypedDict 键注解，文档要求反向使用 'bwd_BLOCK_N1'
          前缀经 flex_attention(kernel_options=...) 传入

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 空/非空 | 键缺省 | 未覆盖：属 FlexKernelOptions 本体主文件，本文件只测该键自身 |
| 枚举选项 | bwd_BLOCK_N1=16/32；64 与 bwd_BLOCK_M1=32 组合 | 已覆盖（value_matrix/with_valid_block_m1） |
| 参数类型 | 注解 int、NotRequired 可选键、非运行时属性 | 已覆盖（key_metadata） |
| 传参与不传参 | 显式传 bwd_BLOCK_N1 与不传对照 | 已覆盖（forward_not_affected） |
| 等价类/边界值 | 分块 16/32；4 个 KV 块的真实块稀疏掩码 | 已覆盖（value_matrix/block_mask） |
| 正常传参场景 | 前向输出、dQ/dK/dV 对照 CPU Golden | 已覆盖（backward_*） |
| 异常传参场景 | eager 不消费取值，无稳定异常路径 | 未覆盖（见下） |
| 混合设备类型 | q/k/v 必须同设备，无合法 CPU/NPU 混合场景 | 未覆盖（见下） |
| 组合参数 | bwd_BLOCK_N1=64 + bwd_BLOCK_M1=32（64 % 32 == 0） | 已覆盖（with_valid_block_m1） |
| 前向隔离 | bwd_ 前缀键不改变前向输出 | 已覆盖（forward_not_affected） |
| BlockMask | 真正块稀疏（Q=KV=256，BLOCK_SIZE=64）反向 | 已覆盖（block_mask） |
| 调用方 dict | 公开入口不改写传入 dict | 已覆盖（caller_dict_not_mutated） |
| kernel 调参效果 | 分块是否被 fused kernel 消费 | 未覆盖：平台限制（见下） |

未覆盖项及原因：
- 键缺省路径由 FlexKernelOptions 主文件覆盖，本文件聚焦该键自身。
- 异常传参：eager 数学路径不读取 kernel_options，该键在 eager 无稳定校验异常，
  故不构造“非法值被接受/拒绝”的断言。
- 混合设备：flex_attention 要求 q/k/v 同设备，无合法 CPU/NPU 混合场景。
- kernel 级调参（分块调度/性能）效果本环境不可观察，属平台限制，不是通过：
  1. eager 数学路径不读取 kernel_options：torch/_higher_order_ops/flex_attention.py:177-217
     的 _math_attention_inner 接收 kernel_options 却不使用；不编译时公开 flex_attention
     走该路径并警告 materializes full scores。
  2. 上游 inductor 反向 kernel 消费 bwd_BLOCK_N1（先去 bwd_ 前缀，见同文件 1078-1084），
     并校验 SPARSE_KV % BLOCK_N1 与 BLOCK_N1 % BLOCK_M1：
     torch/_inductor/kernel/flex/flex_attention.py:1116-1154。
  3. 本环境 torch.compile(flex_attention) 抛
     torch._inductor.exc.InductorError: SympifyError（实测原始输出见尝试目录
     probe/probe_compile.log 与 UT_REPORT.md），fused 路径不可用。
  4. torch_npu 有独立 tiling 生成，生成后在 torch_npu/_inductor/kernel/flex_attention.py
     执行 cur_kernel_options.update(cfg) 覆盖用户传入值；其 config generator
     （torch_npu/_inductor/kernel/flex_attention_config_generator.py::_resolve_user_block）
     只识别裸键 BLOCK_N1，不识别 bwd_ 前缀，用户 bwd_BLOCK_N1 不直接决定 NPU 分块。
  5. 本机 910B4 不在 torch_npu/_inductor/docs/feature/flex_attention/overview.md
     「支持的型号」内（仅列 Ascend 950PR&950DT 系列），fused flex 未声明支持本型号。
  结论：本文件只验证键注解契约、公开入口接受性、bwd_ 前缀用法与 eager 数值等价；
  kernel 调参效果未验证，不把平台限制记为通过。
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
    create_block_mask,
    flex_attention,
)


def _golden_attention(query, key, value):
    """Reference attention output computed with fp32 math on CPU."""
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    return torch.matmul(torch.softmax(scores, dim=-1), value.float())


def _golden_forward_backward(query, key, value, grad_out, mask=None):
    """Reference fp32 output and gradients from a manual CPU autograd graph."""
    q = query.float().clone().requires_grad_(True)
    k = key.float().clone().requires_grad_(True)
    v = value.float().clone().requires_grad_(True)
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    out = torch.matmul(torch.softmax(scores, dim=-1), v)
    out.backward(grad_out.float())
    return out.detach(), q.grad, k.grad, v.grad


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFlexKernelOptionsBlockN1(TestCase):
    """Cases for FlexKernelOptions.BLOCK_N1, documented as 'bwd_BLOCK_N1'."""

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
        self.golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)

    def _device_inputs(self, requires_grad=False):
        q = self.q_cpu.to(self.device_name).requires_grad_(requires_grad)
        k = self.k_cpu.to(self.device_name).requires_grad_(requires_grad)
        v = self.v_cpu.to(self.device_name).requires_grad_(requires_grad)
        return q, k, v

    def _assert_matches_golden(self, out, grads, golden_out, golden_grads):
        torch.testing.assert_close(out.float().cpu(), golden_out, **self.TOL)
        for grad, expected in zip(grads, golden_grads):
            torch.testing.assert_close(grad.float().cpu(), expected, **self.TOL)

    def _backward_with_options(self, kernel_options, q_cpu, k_cpu, v_cpu, grad_out):
        q = q_cpu.to(self.device_name).requires_grad_(True)
        k = k_cpu.to(self.device_name).requires_grad_(True)
        v = v_cpu.to(self.device_name).requires_grad_(True)
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        out.backward(grad_out.to(self.device_name))
        return out, (q.grad, k.grad, v.grad)

    def test_block_n1_key_metadata(self):
        """BLOCK_N1 is an optional int TypedDict key, not a runtime attribute."""
        # Fails if the key is removed (assertIn), made required
        # (__required_keys__ check), or annotated with a non-int type
        # (get_type_hints assertIs).
        self.assertIn("BLOCK_N1", FlexKernelOptions.__annotations__)
        self.assertIn("BLOCK_N1", FlexKernelOptions.__optional_keys__)
        self.assertNotIn("BLOCK_N1", FlexKernelOptions.__required_keys__)
        hints = typing.get_type_hints(FlexKernelOptions)
        self.assertIs(int, hints["BLOCK_N1"])

    def test_block_n1_backward_value_matrix(self):
        """bwd_BLOCK_N1=16 and 32 both keep dQ/dK/dV on the CPU golden.

        Eager execution does not consume the block value (see module docstring):
        the assertion covers public-entry acceptance and gradient numerics, not
        the kernel tiling selected by that value.
        """
        grad_out = torch.randn_like(self.q_cpu)
        golden_out, qg, kg, vg = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, grad_out
        )
        for block_n1 in (16, 32):
            with self.subTest(bwd_BLOCK_N1=block_n1):
                out, grads = self._backward_with_options(
                    {"bwd_BLOCK_N1": block_n1},
                    self.q_cpu, self.k_cpu, self.v_cpu, grad_out,
                )
                self._assert_matches_golden(out, grads, golden_out, (qg, kg, vg))

    def test_block_n1_backward_with_valid_block_m1(self):
        """bwd_BLOCK_N1=64 with bwd_BLOCK_M1=32 keeps gradients on the golden.

        The pair satisfies the upstream kernel constraint BLOCK_N1 % BLOCK_M1 == 0
        (torch/_inductor/kernel/flex/flex_attention.py:1137). Eager does not read
        either value; this verifies the combination is accepted and numerically
        correct, not that the kernel uses these tiles.
        """
        torch.manual_seed(1)
        q_cpu = torch.randn(1, 2, 128, 32, dtype=torch.float32)
        k_cpu = torch.randn(1, 2, 128, 32, dtype=torch.float32)
        v_cpu = torch.randn(1, 2, 128, 32, dtype=torch.float32)
        grad_out = torch.randn_like(q_cpu)
        out, grads = self._backward_with_options(
            {"bwd_BLOCK_N1": 64, "bwd_BLOCK_M1": 32}, q_cpu, k_cpu, v_cpu, grad_out
        )
        golden_out, qg, kg, vg = _golden_forward_backward(q_cpu, k_cpu, v_cpu, grad_out)
        self._assert_matches_golden(out, grads, golden_out, (qg, kg, vg))

    def test_block_n1_backward_block_mask(self):
        """bwd_BLOCK_N1=32 on a genuinely block-sparse mask matches the golden.

        Q=KV=256 and BLOCK_SIZE=64 give four KV blocks per row at most; the
        banded mask keeps kv_num_blocks.max() below 4, so this is a real
        block-sparse layout rather than a single dense block. 32 divides 64, so
        the bwd key is a valid value for this layout. Eager does not consume
        bwd_BLOCK_N1; the assertion is acceptance plus gradient numerics.
        """
        def band(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (q_idx - kv_idx < 64)

        block_mask = create_block_mask(
            band, 1, 2, 256, 256, BLOCK_SIZE=64, device=self.device
        )
        self.assertLess(block_mask.kv_num_blocks.max().item(), 4)

        idx = torch.arange(256)
        dense_mask = (idx[:, None] >= idx[None, :]) & (idx[:, None] - idx[None, :] < 64)
        torch.manual_seed(2)
        q_cpu = torch.randn(1, 2, 256, 32, dtype=torch.float32)
        k_cpu = torch.randn(1, 2, 256, 32, dtype=torch.float32)
        v_cpu = torch.randn(1, 2, 256, 32, dtype=torch.float32)
        grad_out = torch.randn_like(q_cpu)

        q = q_cpu.to(self.device_name).requires_grad_(True)
        k = k_cpu.to(self.device_name).requires_grad_(True)
        v = v_cpu.to(self.device_name).requires_grad_(True)
        out = flex_attention(
            q, k, v, block_mask=block_mask, kernel_options={"bwd_BLOCK_N1": 32}
        )
        out.backward(grad_out.to(self.device_name))

        golden_out, qg, kg, vg = _golden_forward_backward(
            q_cpu, k_cpu, v_cpu, grad_out, mask=dense_mask
        )
        self._assert_matches_golden(
            out, (q.grad, k.grad, v.grad), golden_out, (qg, kg, vg)
        )

    def test_block_n1_forward_not_affected(self):
        """A bwd_-prefixed key is accepted and does not change forward output.

        Eager's math path ignores kernel_options (module docstring), so this is
        an acceptance and isolation check: the bwd_ spelling must not alter the
        forward result, which is also compared with the CPU golden.
        """
        q, k, v = self._device_inputs()
        out_baseline = flex_attention(q, k, v)
        out_with_key = flex_attention(q, k, v, kernel_options={"bwd_BLOCK_N1": 32})
        self.assertTrue(torch.equal(out_baseline, out_with_key))
        torch.testing.assert_close(out_with_key.float().cpu(), self.golden, **self.TOL)

    def test_block_n1_caller_dict_not_mutated(self):
        """The public flex_attention entry must not rewrite the caller's dict.

        The dict is exercised through forward and backward because resolving the
        fwd_/bwd_ prefixes happens on an internal copy in both paths. A regression
        that pops or renames keys in place would change the caller's dict, and a
        silent forward-only shortcut would leave the gradients as None.
        """
        kernel_options = {"bwd_BLOCK_N1": 32, "bwd_BLOCK_M1": 16}
        snapshot = dict(kernel_options)
        q, k, v = self._device_inputs(requires_grad=True)
        grad_out = torch.randn_like(self.q_cpu)
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        out.backward(grad_out.to(self.device_name))
        self.assertIsNotNone(q.grad)
        self.assertEqual(snapshot, kernel_options)


if __name__ == "__main__":
    run_tests()
