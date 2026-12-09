# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.BLOCK_M2 键功能正确性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.BLOCK_M2
API 签名：BLOCK_M2: NotRequired[int]；TypedDict 的可选反向键注解，文档要求以
         'bwd_BLOCK_M2' 前缀经 kernel_options 传入 flex_attention，不是运行时类属性

覆盖维度表：
| 覆盖维度         | 说明                                     | 覆盖情况 |
|------------------|------------------------------------------|----------|
| 空/非空          | 键不传（默认）与显式 bwd_BLOCK_M2 传入    | 已覆盖（forward_unaffected_by_bwd_key） |
| 枚举选项/边界值  | 合法值 16、32                             | 已覆盖（backward_value_matrix） |
| 参数类型         | 注解 int、NotRequired、非类属性           | 已覆盖（key_metadata） |
| 传参与不传参     | 显式 bwd_ 前缀键；前向不传该键            | 已覆盖（各 backward / forward_unaffected） |
| 等价类/边界值    | bwd_BLOCK_M2=32 与 bwd_BLOCK_N2=16 组合   | 已覆盖（backward_with_block_n2） |
| 正常传参场景     | 反向 q/k/v 梯度对照 CPU Golden            | 已覆盖（各 backward 用例） |
| block_mask 组合  | BLOCK_SIZE=32 且 bwd_BLOCK_M2=16          | 已覆盖（backward_block_mask） |
| 副作用           | 公开入口不改写调用方 kernel_options dict  | 已覆盖（caller_dict_not_mutated） |
| 异常传参场景     | 非法分块组合的异常仅 fused 反向可达       | 未覆盖，见平台限制 |
| 混合设备类型     | q/k/v/block_mask 需同设备                 | 未覆盖（无合法混合输入场景） |

未覆盖项及原因 / 平台限制（不得记为通过）：
- eager 数学路径不读取 kernel_options：torch/_higher_order_ops/flex_attention.py:184-280
  （_math_attention_inner 接收该参数但全程未使用）与 994-1080（sdpa_dense_backward 同一路径）。
  因此 eager 下 bwd_BLOCK_M2 的取值只影响接受性，不改变输出与梯度数值。
- 上游 inductor 反向消费该键并校验分块：torch/_inductor/kernel/flex/flex_attention.py:1079-1149
  剥离 bwd_ 前缀后使用，要求 SPARSE_Q_BLOCK_SIZE % BLOCK_M2 == 0 且 BLOCK_M2 % BLOCK_N2 == 0，
  不满足时 raise_flex_kernel_options_error。本环境 fused 反向不可达，故该异常契约未覆盖。
- 本环境 torch.compile(flex_attention) 实测抛
  torch._inductor.exc.InductorError: SympifyError（证据见尝试目录 probe_env.log / probe_fused.log）。
- torch_npu 使用独立 tiling：torch_npu/_inductor/kernel/flex_attention.py:1749-1759（反向）
  与 2004-2014 执行 cur_kernel_options.update(cfg)，用户传入的分块值会被 NPU cfg 覆盖。
- 本机 Ascend910B4 不在 fused flex 声明支持型号内，故 kernel 调参效果不可观察。
- 结论：接受性与 eager 数值已验证，kernel 调参效果未验证。
"""
import math
import os
import typing
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Device probing happens only when the supplement tests really run. Plain CI
# collection skips these tests before any device import or init happens.
DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        if not torch.cuda.is_available():
            raise RuntimeError("No available NPU or GPU device.")
        DEVICE_NAME = 'cuda'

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


def _score_mod(score, batch, head, q_idx, kv_idx):
    """Documented score_mod signature: add a position-dependent bias."""
    return score + (q_idx - kv_idx) * 0.01


def _golden_attention(query, key, value, mask=None, score_mod=None):
    """Reference attention computed with fp32 math (device-independent)."""
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    if score_mod is not None:
        q_len = query.size(-2)
        q_idx = torch.arange(q_len).view(1, 1, q_len, 1)
        kv_idx = torch.arange(key.size(-2)).view(1, 1, 1, key.size(-2))
        scores = score_mod(scores, None, None, q_idx, kv_idx)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), value.float())


def _golden_backward(query, key, value, grad_out, mask=None, score_mod=None):
    """Reference gradients from a manual CPU autograd graph."""
    q = query.clone().requires_grad_(True)
    k = key.clone().requires_grad_(True)
    v = value.clone().requires_grad_(True)
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    if score_mod is not None:
        q_len = query.size(-2)
        q_idx = torch.arange(q_len).view(1, 1, q_len, 1)
        kv_idx = torch.arange(key.size(-2)).view(1, 1, 1, key.size(-2))
        scores = score_mod(scores, None, None, q_idx, kv_idx)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    out = torch.matmul(torch.softmax(scores, dim=-1), v.float())
    out.backward(grad_out.float())
    return q.grad, k.grad, v.grad


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFlexKernelOptionsBlockM2(TestCase):
    """Cases for the BLOCK_M2 backward key of FlexKernelOptions (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        torch.manual_seed(0)
        self.q_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.k_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.v_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.grad_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)

    def _device_inputs(self, requires_grad=False):
        q = self.q_cpu.to(self.device_name).requires_grad_(requires_grad)
        k = self.k_cpu.to(self.device_name).requires_grad_(requires_grad)
        v = self.v_cpu.to(self.device_name).requires_grad_(requires_grad)
        return q, k, v

    def _run_backward(self, kernel_options):
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        out.backward(self.grad_cpu.to(self.device_name))
        return out.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

    def _assert_matches_golden(self, out, grads, golden_out, golden_grads):
        torch.testing.assert_close(out.float().cpu(), golden_out)
        for name, grad, golden in zip(("q", "k", "v"), grads, golden_grads):
            torch.testing.assert_close(
                grad.float().cpu(), golden,
                msg=f"{name} gradient mismatches CPU golden")

    def _golden_pair(self, mask=None, score_mod=None):
        golden_out = _golden_attention(
            self.q_cpu, self.k_cpu, self.v_cpu, mask=mask, score_mod=score_mod)
        golden_grads = _golden_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_cpu,
            mask=mask, score_mod=score_mod)
        return golden_out, golden_grads

    def test_block_m2_key_metadata(self):
        """BLOCK_M2 is a NotRequired int key and not a runtime class attribute."""
        self.assertIn("BLOCK_M2", FlexKernelOptions.__annotations__)
        self.assertIn("BLOCK_M2", FlexKernelOptions.__optional_keys__)
        self.assertNotIn("BLOCK_M2", FlexKernelOptions.__required_keys__)
        self.assertFalse(FlexKernelOptions.__total__)
        self.assertFalse(hasattr(FlexKernelOptions, "BLOCK_M2"))
        hints = typing.get_type_hints(FlexKernelOptions)
        self.assertIs(int, hints["BLOCK_M2"])

    def test_block_m2_backward_value_matrix(self):
        """Legal bwd_BLOCK_M2 values 16/32 are accepted and match the CPU golden.

        With the default BLOCK_N2=16 both values satisfy BLOCK_M2 % BLOCK_N2 == 0.
        The eager math path does not consume the tile value, so it must not change
        the numerical result.
        """
        golden_out, golden_grads = self._golden_pair()
        results = {}
        for block_m2 in (16, 32):
            with self.subTest(bwd_BLOCK_M2=block_m2):
                out, qg, kg, vg = self._run_backward({"bwd_BLOCK_M2": block_m2})
                self._assert_matches_golden(
                    out, (qg, kg, vg), golden_out, golden_grads)
                results[block_m2] = (out, qg, kg, vg)
        # Eager ignores the tile value: use assert_close instead of exact equality.
        for actual, expected in zip(results[16], results[32]):
            torch.testing.assert_close(
                actual.float().cpu(), expected.float().cpu())

    def test_block_m2_backward_with_block_n2(self):
        """bwd_BLOCK_M2=32 pairs with bwd_BLOCK_N2=16 (32 % 16 == 0) and matches golden."""
        out, qg, kg, vg = self._run_backward(
            {"bwd_BLOCK_M2": 32, "bwd_BLOCK_N2": 16})
        golden_out, golden_grads = self._golden_pair()
        self._assert_matches_golden(out, (qg, kg, vg), golden_out, golden_grads)

    def test_block_m2_backward_block_mask(self):
        """bwd_BLOCK_M2=16 with a causal BlockMask of BLOCK_SIZE=32 is a legal combo.

        SPARSE_Q_BLOCK_SIZE (32) % BLOCK_M2 (16) == 0, and the default
        BLOCK_N2=16 gives BLOCK_M2 % BLOCK_N2 == 0. Eager execution applies the
        exact mask_mod and does not read the tile value.
        """
        q, k, v = self._device_inputs(requires_grad=True)
        block_mask = create_block_mask(
            lambda b, h, q_idx, kv_idx: q_idx >= kv_idx,
            1, 2, 64, 64, device=self.device_name, BLOCK_SIZE=32,
        )
        out = flex_attention(
            q, k, v, score_mod=_score_mod, block_mask=block_mask,
            kernel_options={"bwd_BLOCK_M2": 16},
        )
        out.backward(self.grad_cpu.to(self.device_name))
        q_len = self.q_cpu.size(-2)
        causal = (torch.arange(q_len).view(q_len, 1)
                  >= torch.arange(q_len).view(1, q_len))
        golden_out, golden_grads = self._golden_pair(
            mask=causal, score_mod=_score_mod)
        self._assert_matches_golden(
            out.detach(), (q.grad.detach(), k.grad.detach(), v.grad.detach()),
            golden_out, golden_grads)

    def test_block_m2_forward_unaffected_by_bwd_key(self):
        """Forward with a bwd_BLOCK_M2 key matches both the default forward and golden."""
        q, k, v = self._device_inputs()
        default_out = flex_attention(q, k, v)
        keyed_out = flex_attention(q, k, v, kernel_options={"bwd_BLOCK_M2": 32})
        golden_out, _ = self._golden_pair()
        torch.testing.assert_close(default_out.float().cpu(), golden_out)
        torch.testing.assert_close(keyed_out.float().cpu(), golden_out)
        # Eager forward ignores backward tuning keys: tolerance-based equivalence.
        torch.testing.assert_close(
            keyed_out.float().cpu(), default_out.float().cpu())

    def test_block_m2_caller_dict_not_mutated(self):
        """The public entry must not rewrite the caller's kernel_options dict."""
        q, k, v = self._device_inputs(requires_grad=True)
        kernel_options = {"bwd_BLOCK_M2": 16}
        snapshot = dict(kernel_options)
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        out.backward(self.grad_cpu.to(self.device_name))
        self.assertEqual(snapshot, kernel_options)
        self.assertEqual(16, kernel_options["bwd_BLOCK_M2"])
        # Internally injected defaults must not leak back into the caller dict.
        self.assertNotIn("BACKEND", kernel_options)
        golden_out, golden_grads = self._golden_pair()
        self._assert_matches_golden(
            out.detach(), (q.grad.detach(), k.grad.detach(), v.grad.detach()),
            golden_out, golden_grads)


if __name__ == "__main__":
    run_tests()
