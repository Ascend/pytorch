# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.BLOCKS_ARE_CONTIGUOUS 的契约
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.BLOCKS_ARE_CONTIGUOUS
API 签名：BLOCKS_ARE_CONTIGUOUS: NotRequired[bool]（TypedDict 可选键，经 kernel_options 传入）

真实消费点与平台限制（2026-12-02，torch 2.15.0+cpu，torch_npu 2.15.0.dev20261118，Ascend910B4）：
- 上游真正读取该键的位置是 torch/_inductor/kernel/flex/templates/utilities.py.jinja:10
  的 get_offset_for_next_block(BLOCKS_ARE_CONTIGUOUS: tl.constexpr)，由
  common.py.jinja:222-224（前向）以及 flex_backwards.py.jinja:423-425、652-654（反向）调用。
- torch_npu 自带 lowering：torch_npu/_inductor/kernel/flex_attention.py 仅对该键做
  setdefault("BLOCKS_ARE_CONTIGUOUS", False)，实际生成模板在 torch_npu/_inductor/kernel/
  flexattention_template.py，不在本用例的可观察范围内。
- 本环境实测 torch.compile(flex_attention, fullgraph=True) 在 q/k/v shape (1,2,64,32)
  （fp16 与 fp32、带/不带 block_mask）均失败：
  torch._inductor.exc.InductorError: LoweringException: AssertionError:
  Torch not compiled with CUDA enabled。此前探针另记录过
  InductorError: SympifyError: [2, 64, 32]。fused kernel 路径不可用。
- torch_npu/_inductor/docs/feature/flex_attention/ 的「支持的型号」仅声明
  Ascend 950PR&950DT 系列产品，本机 Ascend910B4 不在其中。
- 未编译时公开 flex_attention 走 unfused 实现并物化完整分数矩阵，eager 不读取本键。

结论：eager 兼容性与块输入事实已验证；kernel 连续性优化未验证。不得把本文件结果表述为
块连续优化或 kernel 行为已验证。

覆盖维度表：
| 覆盖维度     | 说明                                               | 覆盖情况 |
|--------------|----------------------------------------------------|----------|
| 空/非空      | 键缺省、显式 True/False、fwd_/bwd_ 前缀            | 已覆盖（forward_true_false_equivalence、backward_bwd_prefix） |
| 参数类型     | 注解为可选 bool TypedDict 键                       | 已覆盖（key_metadata） |
| 传参与不传参 | kernel_options=None/{} 与显式键                    | 已覆盖（forward_true_false_equivalence） |
| 等价类       | 真实块稀疏 causal BlockMask、非连续 prefix_lm+sliding | 已覆盖（causal_block_sparse、noncontiguous_default_false） |
| 正常传参场景 | True/False 前向一致并对照 CPU Golden               | 已覆盖（causal_block_sparse、forward_true_false_equivalence） |
| 反向         | bwd_ 前缀梯度对照 CPU Golden                       | 已覆盖（backward_bwd_prefix） |
| 前缀契约     | fwd_ 与裸键解析、公开入口不改写入参 dict           | 已覆盖（prefix_vs_bare、caller_dict_not_mutated） |
| 异常传参场景 | 该键本身无独立稳定异常路径                         | 未覆盖：与 BACKEND 的冲突校验属于其他键，已移除 |
| 混合设备类型 | q/k/v 与 BlockMask 必须同设备                      | 未覆盖：源码校验拒绝跨设备输入，无合法混合场景 |

未覆盖项及原因：
- 块遍历优化本身（BLOCKS_ARE_CONTIGUOUS 在 fused kernel 中的效果）：本环境编译失败，不可观察。
- True 的「块连续」保证语义：需要 fused 路径按该保证调度块，eager 不读取，无法验证。
- CPU Golden 对照中，eager 数值等价仅证明该键不破坏兼容性。

注意：对可在 CPU/NPU 两侧执行的浮点 Tensor 输出，以 CPU 结果为 Golden；
      NPU 输出移至 CPU 后用 torch.testing.assert_close 对照。
"""
import math
import os
import typing
import unittest
from unittest import mock

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Probe devices only when the supplement tests actually run; plain CI collection
# skips the class before any device import or init happens.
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

import torch.nn.attention.flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import (
    FlexKernelOptions,
    _apply_kernel_options,
    create_block_mask,
    flex_attention,
)

PREFIX_LEN = 16
SLIDING_WINDOW = 16


def _golden_attention(query, key, value, mask=None):
    """Reference attention computed with fp32 math (device-independent)."""
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), value.float())


def _golden_gradients(query, key, value, grad_out, mask=None):
    """Reference gradients from a manual CPU autograd graph."""
    q = query.clone().requires_grad_(True)
    k = key.clone().requires_grad_(True)
    v = value.clone().requires_grad_(True)
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    out = torch.matmul(torch.softmax(scores, dim=-1), v.float())
    out.backward(grad_out.float())
    return q.grad, k.grad, v.grad


def causal_mask_mod(batch, head, q_idx, kv_idx):
    """Lower-triangular causal mask_mod used to build block masks."""
    return q_idx >= kv_idx


def prefix_lm_sliding_mask_mod(batch, head, q_idx, kv_idx):
    """Prefix-LM plus sliding-window mask: a documented non-contiguous case.

    Every query attends the prefix keys and, in addition, the causal sliding
    window. Late query blocks then schedule the prefix block and the window
    blocks with a gap between them, so the block list is not consecutive.
    """
    in_prefix = kv_idx < PREFIX_LEN
    sliding = (q_idx >= kv_idx) & (q_idx - kv_idx < SLIDING_WINDOW)
    return in_prefix | sliding


def _causal_mask_cpu(length=64):
    return torch.tril(torch.ones(length, length, dtype=torch.bool))


def _prefix_lm_sliding_mask_cpu(length=64):
    q_idx = torch.arange(length)[:, None]
    kv_idx = torch.arange(length)[None, :]
    in_prefix = kv_idx < PREFIX_LEN
    sliding = (q_idx >= kv_idx) & (q_idx - kv_idx < SLIDING_WINDOW)
    return in_prefix | sliding


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFlexKernelOptionsBlocksAreContiguous(TestCase):
    """Cases for the documented FlexKernelOptions.BLOCKS_ARE_CONTIGUOUS contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        torch.manual_seed(0)
        self.q_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.k_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.v_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)

    def _device_inputs(self, requires_grad=False):
        q = self.q_cpu.to(self.device_name).requires_grad_(requires_grad)
        k = self.k_cpu.to(self.device_name).requires_grad_(requires_grad)
        v = self.v_cpu.to(self.device_name).requires_grad_(requires_grad)
        return q, k, v

    def _causal_block_sparse_mask(self):
        """Causal BlockMask at BLOCK_SIZE=32 with the full blocks kept inline.

        separate_full_blocks=False keeps every scheduled block in kv_num_blocks/
        kv_indices, so the block table can be inspected directly.
        """
        return create_block_mask(
            causal_mask_mod, 1, 2, 64, 64, BLOCK_SIZE=32,
            separate_full_blocks=False, device=self.device_name,
        )

    def _prefix_lm_sliding_block_mask(self):
        return create_block_mask(
            prefix_lm_sliding_mask_mod, 1, 2, 64, 64, BLOCK_SIZE=16,
            separate_full_blocks=False, device=self.device_name,
        )

    def _capture_hop_options(self, options):
        """Run the public entry and capture kernel_options passed to the HOP."""
        captured = {}
        real_hop = flex_attention_module.flex_attention_hop

        def spy(*args, **kwargs):
            captured["kernel_options"] = (
                args[6] if len(args) > 6 else kwargs.get("kernel_options")
            )
            return real_hop(*args, **kwargs)

        with mock.patch.object(flex_attention_module, "flex_attention_hop", spy):
            out = flex_attention(
                self._q(), self._k(), self._v(), kernel_options=options
            )
        return out, captured["kernel_options"]

    def _q(self):
        return self.q_cpu.to(self.device_name)

    def _k(self):
        return self.k_cpu.to(self.device_name)

    def _v(self):
        return self.v_cpu.to(self.device_name)

    def test_blocks_are_contiguous_key_metadata(self):
        """The option is an optional bool TypedDict key, not a runtime attribute.

        Falsified by: a source that makes the key required, drops it from the
        annotations, or annotates it as a non-bool type.
        """
        self.assertIn("BLOCKS_ARE_CONTIGUOUS", FlexKernelOptions.__annotations__)
        self.assertIn("BLOCKS_ARE_CONTIGUOUS", FlexKernelOptions.__optional_keys__)
        self.assertNotIn("BLOCKS_ARE_CONTIGUOUS", FlexKernelOptions.__required_keys__)
        hints = typing.get_type_hints(FlexKernelOptions)
        self.assertIs(bool, hints["BLOCKS_ARE_CONTIGUOUS"])

    def test_blocks_are_contiguous_causal_block_sparse(self):
        """A real causal 64x64 BLOCK_SIZE=32 BlockMask is block sparse.

        The eager path does not consume BLOCKS_ARE_CONTIGUOUS, so the block
        table assertions describe the BlockMask input facts, not the kernel
        optimization. True/False must still agree with each other and with the
        causal CPU golden.

        Falsified by: a create_block_mask that returns a dense table, or a
        flex_attention that ignores the BlockMask (output matches the unmasked
        golden) or mishandles the hint.
        """
        block_mask = self._causal_block_sparse_mask()
        self.assertEqual(block_mask.kv_num_blocks[0, 0].tolist(), [1, 2])
        self.assertEqual(block_mask.kv_indices[0, 0, 0, :1].tolist(), [0])
        self.assertEqual(block_mask.kv_indices[0, 0, 1, :2].tolist(), [0, 1])
        self.assertEqual(tuple(block_mask.BLOCK_SIZE), (32, 32))

        q, k, v = self._device_inputs()
        out_true = flex_attention(
            q, k, v, block_mask=block_mask,
            kernel_options={"BLOCKS_ARE_CONTIGUOUS": True},
        )
        out_false = flex_attention(
            q, k, v, block_mask=block_mask,
            kernel_options={"BLOCKS_ARE_CONTIGUOUS": False},
        )
        torch.testing.assert_close(out_true, out_false)

        mask_cpu = _causal_mask_cpu()
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu, mask_cpu)
        unmasked = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        self.assertGreater((golden - unmasked).abs().max().item(), 1e-3)
        torch.testing.assert_close(out_true.float().cpu(), golden)
        torch.testing.assert_close(out_false.float().cpu(), golden)

    def test_blocks_are_contiguous_noncontiguous_default_false(self):
        """A prefix_lm + sliding-window mask is not block contiguous.

        The option docstring names this combination as not satisfying the
        contiguity guarantee, so only the default/False path is exercised with
        a CPU golden. Verifying the True guarantee needs the fused kernel path,
        which is unavailable here.

        Falsified by: a block mask builder that silently drops the prefix or
        window blocks (block table below differs), or a flex_attention that
        ignores the non-contiguous BlockMask (output matches the unmasked
        golden) or treats the missing option differently from False.
        """
        block_mask = self._prefix_lm_sliding_block_mask()
        self.assertEqual(block_mask.kv_num_blocks[0, 0].tolist(), [1, 2, 3, 3])
        scheduled = block_mask.kv_indices[0, 0, 3, :3].tolist()
        self.assertEqual(scheduled, [0, 2, 3])
        self.assertNotEqual(
            [b - a for a, b in zip(scheduled, scheduled[1:])], [1, 1]
        )

        mask_cpu = _prefix_lm_sliding_mask_cpu()
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu, mask_cpu)
        unmasked = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        self.assertGreater((golden - unmasked).abs().max().item(), 1e-3)

        q, k, v = self._device_inputs()
        out_default = flex_attention(q, k, v, block_mask=block_mask)
        out_false = flex_attention(
            q, k, v, block_mask=block_mask,
            kernel_options={"BLOCKS_ARE_CONTIGUOUS": False},
        )
        torch.testing.assert_close(out_default.float().cpu(), golden)
        torch.testing.assert_close(out_false.float().cpu(), golden)

    def test_blocks_are_contiguous_prefix_vs_bare(self):
        """fwd_ prefix and bare key keep separate slots; caller dict is untouched.

        _apply_kernel_options is a private helper, used here only as a helper
        regression; the primary evidence comes from the public entry via a spy
        on flex_attention_hop. The prefixed key must survive to the HOP and the
        unprefixed key must keep its False default.

        Falsified by: a helper that strips or overwrites the fwd_ key, fails to
        fill the bare default, or mutates the caller dict, and by a public path
        that forwards a different kernel_options than the helper builds.
        """
        options = {"fwd_BLOCKS_ARE_CONTIGUOUS": True}
        q, k, v = self._device_inputs()

        applied = _apply_kernel_options(q, k, v, False, dict(options))
        self.assertIs(True, applied["fwd_BLOCKS_ARE_CONTIGUOUS"])
        self.assertIs(False, applied["BLOCKS_ARE_CONTIGUOUS"])

        out, hop_options = self._capture_hop_options(options)
        self.assertEqual(options, {"fwd_BLOCKS_ARE_CONTIGUOUS": True})
        self.assertIs(True, hop_options["fwd_BLOCKS_ARE_CONTIGUOUS"])
        self.assertIs(False, hop_options["BLOCKS_ARE_CONTIGUOUS"])
        self.assertEqual(tuple(out.shape), (1, 2, 64, 32))

    def test_blocks_are_contiguous_forward_true_false_equivalence(self):
        """True, False, fwd_ prefix and omission all produce the same result.

        Eager numeric equivalence only proves the key stays compatible; the
        block traversal optimization itself is not observable without the fused
        kernel.

        Falsified by: an implementation that misreads the bool (e.g. treats it
        as a block size) or corrupts the scores when the key is present; any
        such variant diverges from the CPU golden or raises.
        """
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        variants = (
            None,
            {},
            {"BLOCKS_ARE_CONTIGUOUS": True},
            {"BLOCKS_ARE_CONTIGUOUS": False},
            {"fwd_BLOCKS_ARE_CONTIGUOUS": True},
        )
        for options in variants:
            with self.subTest(options=options):
                out = flex_attention(
                    self._q(), self._k(), self._v(), kernel_options=options
                )
                torch.testing.assert_close(out.float().cpu(), golden)

    def test_blocks_are_contiguous_backward_bwd_prefix(self):
        """The documented bwd_BLOCKS_ARE_CONTIGUOUS prefix is accepted and grads match.

        Eager execution does not consume the bwd_ prefix; this case verifies
        the documented backward spelling is accepted and does not perturb the
        gradients relative to the CPU autograd golden.

        Falsified by: rejecting the bwd_ key on the backward path, or a
        backward that produces gradients differing from the CPU golden or from
        the run without the option.
        """
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(
            q, k, v, kernel_options={"bwd_BLOCKS_ARE_CONTIGUOUS": True}
        )
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        gq, gk, gv = _golden_gradients(
            self.q_cpu, self.k_cpu, self.v_cpu, grad_out.float().cpu()
        )
        torch.testing.assert_close(q.grad.float().cpu(), gq)
        torch.testing.assert_close(k.grad.float().cpu(), gk)
        torch.testing.assert_close(v.grad.float().cpu(), gv)

        q2, k2, v2 = self._device_inputs(requires_grad=True)
        out2 = flex_attention(q2, k2, v2)
        out2.backward(grad_out)
        torch.testing.assert_close(q.grad, q2.grad)
        torch.testing.assert_close(k.grad, k2.grad)
        torch.testing.assert_close(v.grad, v2.grad)

    def test_blocks_are_contiguous_caller_dict_not_mutated(self):
        """The caller's kernel_options dict is unchanged after forward+backward.

        Falsified by: an implementation that fills defaults or strips prefixes
        in place on the caller dict; the post-call equality check then fails.
        """
        options = {
            "BLOCKS_ARE_CONTIGUOUS": True,
            "fwd_BLOCKS_ARE_CONTIGUOUS": True,
            "bwd_BLOCKS_ARE_CONTIGUOUS": True,
        }
        snapshot = dict(options)
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=options)
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        self.assertEqual(options, snapshot)
        self.assertTrue(torch.isfinite(out).all().item())
        self.assertTrue(torch.isfinite(q.grad).all().item())


if __name__ == "__main__":
    run_tests()
