# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.BLOCK_N2 反向分块键的
         公开契约、接受性与 eager 数值正确性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.BLOCK_N2
API 签名：BLOCK_N2: NotRequired[int]

覆盖维度表：
| 覆盖维度         | 说明                                              | 覆盖情况 |
|------------------|---------------------------------------------------|----------|
| 空/非空          | 省略该键 vs 显式 bwd_BLOCK_N2                     | 已覆盖（forward_unaffected_by_bwd_key） |
| 枚举选项         | bwd_BLOCK_N2=16，以及 32 配 bwd_BLOCK_M2=32       | 已覆盖（backward_value_matrix） |
| 参数类型         | 注解 int、NotRequired、非运行时类属性             | 已覆盖（key_metadata） |
| 传参与不传参     | kernel_options 缺省 vs 携带 bwd_ 键               | 已覆盖（forward_unaffected_by_bwd_key） |
| 等价类/边界值    | 合法组合（M2%N2==0）；非法组合不作为成功契约       | 已覆盖（value_matrix / legal_tiles_equivalent）   |
| 正常传参场景     | 反向 q/k/v 梯度对 CPU Golden                      | 已覆盖（value_matrix / valid_combo） |
| 副作用           | 公开入口不改写调用方 kernel_options dict          | 已覆盖（caller_dict_not_mutated） |
| 异常传参场景     | 非法分块组合的异常仅在 fused 反向路径可达         | 未覆盖，见平台限制 |
| 混合设备类型     | q/k/v/block_mask 需同设备                         | 未覆盖（无合法混合输入场景） |
| 确定性           | 非 BLOCK_N2 特有属性，重复性不作为该键覆盖        | 未覆盖（已删除误命名用例） |

未覆盖项及原因 / 平台限制（不得记为通过）：
- eager 数学路径不读取 kernel_options：torch/_higher_order_ops/flex_attention.py:177-217
  的 _math_attention_inner 接收该参数但全程未使用，故 eager 下仅能验证接受性与数值。
- 上游 inductor 反向消费该键并校验分块：torch/_inductor/kernel/flex/flex_attention.py:1116-1154
  剥离 bwd_ 前缀后使用，要求 BLOCK_M2 % BLOCK_N2 == 0 且 SPARSE_KV_BLOCK_SIZE % BLOCK_N2 == 0，
  不满足时 raise_flex_kernel_options_error。默认 BLOCK_M2=16，因此单独 bwd_BLOCK_N2=32
  （16 % 32 != 0）不合法；合法组合是 N2=16（默认 M2=16）与 M2=32 配 N2=32。
  本环境 fused 反向不可达，该异常契约未覆盖。
- 非法组合不被当作成功契约：bwd_BLOCK_N2=7（默认 M2=16，16 % 7 != 0）在 eager 下
  当前被惰性忽略，但 fused 反向内核会拒绝该组合。若公开入口未来提前校验并拒绝，
  这是正确行为而不是回归，故本文件不要求该组合必须成功、也不比较其梯度。
- 本环境 torch.compile(flex_attention) 实测抛
  torch._inductor.exc.InductorError: SympifyError，fused 路径不可用。
- torch_npu 走独立 tiling：torch_npu/_inductor/kernel/flex_attention.py:2004-2014（反向）
  与 1750-1759 执行 cur_kernel_options.update(cfg)，用户传入的分块值会被 NPU cfg 覆盖。
- 本机为 Ascend910B4，不在上游 fused flex 的声明支持型号内，kernel 调参效果不可观察。
- 结论：合法/非法组合的 fused 契约因平台阻塞未验证；键的接受性与 eager 数值已验证。

源码依据：
- FlexKernelOptions.BLOCK_N2 文档要求以 'bwd_BLOCK_N2' 使用
  （torch/nn/attention/flex_attention.py:218-220）。
- 公开入口 _apply_kernel_options 用 dict(...) 复制用户选项，不改写调用方 dict
  （torch/nn/attention/flex_attention.py:2130-2141）。
- 反向 kernel 剥离 bwd_ 前缀并丢弃 fwd_ 键
  （torch/_inductor/kernel/flex/flex_attention.py:1079-1084）。

注意：非图模式浮点结果以 CPU Golden 为基准，将设备输出移至 CPU 后用
     torch.testing.assert_close 比较。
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

from torch.nn.attention.flex_attention import FlexKernelOptions, flex_attention

_BATCH = 1
_HEADS = 2
_Q_LEN = 64
_KV_LEN = 64
_HEAD_DIM = 32


def _golden_attention(query, key, value):
    """Reference attention computed with fp32 math (device-independent)."""
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    return torch.matmul(torch.softmax(scores, dim=-1), value.float())


def _golden_backward(query, key, value, grad_out):
    """Reference gradients from a manual CPU autograd graph."""
    q = query.clone().float().requires_grad_(True)
    k = key.clone().float().requires_grad_(True)
    v = value.clone().float().requires_grad_(True)
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    out = torch.matmul(torch.softmax(scores, dim=-1), v)
    out.backward(grad_out.float())
    return q.grad, k.grad, v.grad


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFlexKernelOptionsBlockN2(TestCase):
    """Cases for the BLOCK_N2 backward key of FlexKernelOptions (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        torch.manual_seed(0)
        self.q_cpu = torch.randn(_BATCH, _HEADS, _Q_LEN, _HEAD_DIM, dtype=torch.float32)
        self.k_cpu = torch.randn(_BATCH, _HEADS, _Q_LEN, _HEAD_DIM, dtype=torch.float32)
        self.v_cpu = torch.randn(_BATCH, _HEADS, _Q_LEN, _HEAD_DIM, dtype=torch.float32)
        self.grad_cpu = torch.randn(_BATCH, _HEADS, _Q_LEN, _HEAD_DIM, dtype=torch.float32)

    def _device_inputs(self, requires_grad=False):
        q = self.q_cpu.to(self.device_name).requires_grad_(requires_grad)
        k = self.k_cpu.to(self.device_name).requires_grad_(requires_grad)
        v = self.v_cpu.to(self.device_name).requires_grad_(requires_grad)
        return q, k, v

    def _run_backward(self, kernel_options):
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        out.backward(self.grad_cpu.to(self.device_name))
        return (
            q.grad.detach().float().cpu(),
            k.grad.detach().float().cpu(),
            v.grad.detach().float().cpu(),
        )

    def _golden_grads(self):
        return _golden_backward(self.q_cpu, self.k_cpu, self.v_cpu, self.grad_cpu)

    def _assert_grads_match(self, grads, golden_grads):
        for name, actual, expected in zip(("q", "k", "v"), grads, golden_grads):
            torch.testing.assert_close(actual, expected, msg=f"{name} gradient mismatches CPU golden")

    def test_block_n2_key_metadata(self):
        """BLOCK_N2 is a NotRequired int key and not a runtime class attribute."""
        self.assertIn("BLOCK_N2", FlexKernelOptions.__annotations__)
        self.assertIn("BLOCK_N2", FlexKernelOptions.__optional_keys__)
        self.assertNotIn("BLOCK_N2", FlexKernelOptions.__required_keys__)
        self.assertFalse(FlexKernelOptions.__total__)
        self.assertFalse(hasattr(FlexKernelOptions, "BLOCK_N2"))
        hints = typing.get_type_hints(FlexKernelOptions)
        self.assertIs(int, hints["BLOCK_N2"])

    def test_block_n2_backward_value_matrix(self):
        """Legal bwd_BLOCK_N2 combinations are accepted and match the CPU golden.

        With the default bwd_BLOCK_M2=16, bwd_BLOCK_N2=16 satisfies
        16 % 16 == 0. The pair bwd_BLOCK_N2=32 with bwd_BLOCK_M2=32 satisfies
        32 % 32 == 0. A lone bwd_BLOCK_N2=32 (default M2=16 -> 16 % 32 != 0) is
        not legal and is deliberately excluded. The eager math path never reads
        the tile value, so this only proves acceptance and eager numerics.
        """
        golden_grads = self._golden_grads()
        combos = (
            (16, {"bwd_BLOCK_N2": 16}),
            (32, {"bwd_BLOCK_N2": 32, "bwd_BLOCK_M2": 32}),
        )
        for block_n2, options in combos:
            with self.subTest(bwd_BLOCK_N2=block_n2):
                grads = self._run_backward(options)
                self._assert_grads_match(grads, golden_grads)

    def test_block_n2_backward_legal_tiles_equivalent(self):
        """Two legal bwd_BLOCK_N2 tiles give identical eager gradients.

        Both configurations satisfy BLOCK_M2 % BLOCK_N2 == 0: (default M2=16,
        N2=16) and (M2=32, N2=32). The eager decomposition never consumes the
        tile values (torch/_higher_order_ops/flex_attention.py:177-217), so the
        two must match each other and the CPU golden. This demonstrates eager
        inertness only; it is NOT proof that the fused kernel honours BLOCK_N2.

        Illegal combinations such as bwd_BLOCK_N2=7 with the default M2=16 are
        deliberately not run: the fused backward kernel rejects 16 % 7 != 0,
        so a future eager-side rejection would be correct, not a regression.
        """
        grads_16 = self._run_backward({"bwd_BLOCK_N2": 16})
        grads_32 = self._run_backward({"bwd_BLOCK_N2": 32, "bwd_BLOCK_M2": 32})
        golden_grads = self._golden_grads()
        for name, actual, other, golden in zip(
                ("q", "k", "v"), grads_32, grads_16, golden_grads):
            torch.testing.assert_close(
                actual, other, msg=f"{name} gradient depends on a legal tile value")
            torch.testing.assert_close(
                actual, golden, msg=f"{name} gradient mismatches CPU golden")

    def test_block_n2_backward_valid_combo(self):
        """bwd_BLOCK_N2=16 with bwd_BLOCK_M2=32 is a legal combination accepted by eager.

        The combination satisfies BLOCK_M2 % BLOCK_N2 == 0 (32 % 16 == 0).
        Only acceptance and eager numerical correctness are asserted here.
        """
        grads = self._run_backward({"bwd_BLOCK_N2": 16, "bwd_BLOCK_M2": 32})
        self._assert_grads_match(grads, self._golden_grads())

    def test_block_n2_forward_unaffected_by_bwd_key(self):
        """A backward-only key does not change the forward output versus golden."""
        q, k, v = self._device_inputs(requires_grad=False)
        default_out = flex_attention(q, k, v)
        keyed_out = flex_attention(q, k, v, kernel_options={"bwd_BLOCK_N2": 16})
        golden_out = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        torch.testing.assert_close(keyed_out.float().cpu(), default_out.float().cpu())
        torch.testing.assert_close(keyed_out.float().cpu(), golden_out)
        torch.testing.assert_close(default_out.float().cpu(), golden_out)

    def test_block_n2_caller_dict_not_mutated(self):
        """The public flex_attention entry must not rewrite the caller's dict."""
        q, k, v = self._device_inputs(requires_grad=True)
        kernel_options = {"bwd_BLOCK_N2": 16}
        snapshot = dict(kernel_options)
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        out.backward(self.grad_cpu.to(self.device_name))
        self.assertEqual(snapshot, kernel_options)
        self.assertEqual(16, kernel_options["bwd_BLOCK_N2"])
        # Internally injected defaults must not leak back into the caller dict.
        self.assertNotIn("BACKEND", kernel_options)
        grads = (
            q.grad.detach().float().cpu(),
            k.grad.detach().float().cpu(),
            v.grad.detach().float().cpu(),
        )
        self._assert_grads_match(grads, self._golden_grads())


if __name__ == "__main__":
    run_tests()
