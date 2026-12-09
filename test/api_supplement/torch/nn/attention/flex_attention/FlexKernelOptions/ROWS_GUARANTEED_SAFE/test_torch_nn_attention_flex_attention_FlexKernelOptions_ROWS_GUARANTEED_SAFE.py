# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.ROWS_GUARANTEED_SAFE 键功能正确性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.ROWS_GUARANTEED_SAFE
API 签名：ROWS_GUARANTEED_SAFE: NotRequired[bool]；TypedDict 可选键，默认 False，经 kernel_options
          dict/实例传入 flex_attention；文档允许 fwd_/bwd_ 前缀限定作用阶段

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 空/非空 | 键缺省 vs 显式 False/True | 已覆盖（default_and_prefix_contract、typed_dict_and_caller_dict） |
| 枚举选项 | True 与 False | 已覆盖（windowed_mask、causal_forward_and_backward） |
| 参数类型 | 注解 bool、NotRequired 可选键、非运行时类属性 | 已覆盖（key_metadata） |
| 传参与不传参 | 不传、裸键、fwd_/bwd_ 前缀、FlexKernelOptions 实例 | 已覆盖（各方法） |
| 等价类/边界值 | causal 满足安全条件；windowed 在块级 live 但行级首块为空 | 已覆盖（windowed_mask、causal 两方法） |
| 正常传参场景 | 显式 BlockMask、from_kv_blocks 构造、causal 前向/反向 | 已覆盖（各前向/反向方法） |
| 异常传参场景 | 该键无 eager 可稳定断言的异常路径 | 未覆盖（原因见下） |
| 混合设备类型 | q/k/v 需同设备 | 未覆盖（原因见下） |
| 调用方状态 | 调用后不改写调用方 kernel_options | 已覆盖（typed_dict_and_caller_dict） |

各用例的独立验证点：
- key_metadata：键存在、可选、注解 bool、非运行时类属性、TypedDict 构造只带该键。
- default_and_prefix_contract：直接调用 _apply_kernel_options（helper 回归，不作为公开契约主证据）；
  None -> 裸键 False；显式 True 保留；fwd_ 前缀键保留且裸键仍为默认 False。
- unsafe_windowed_mask_eager_unaffected：先证明块掩码对 q 块 32..63 调度了 kv 块 0（因行 32..47
  live），但行 48..63 在 kv 块 0 无未掩码 key，且这些行在后续块仍有 key；再断言 eager 下
  True/False 输出一致、匹配 windowed Golden、全部 finite。
- causal_forward_and_backward：causal True 前向对 Golden；裸键 True 反向 dQ/dK/dV 对 CPU Golden；
  bwd_ 前缀被接受且梯度与裸键/无键一致（反向模板不读取该键，bwd_ 为 no-op）。
- typed_dict_and_caller_dict：FlexKernelOptions(ROWS_GUARANTEED_SAFE=True) 直传前向对 Golden；
  调用方 dict 前向+反向后未被注入默认键且键序不变。
- explicit_block_mask_true：BlockMask.from_kv_blocks 构造的 causal 显式块掩码下 True 前向对 Golden
  （不声称 fused kernel 消费该值）。

未覆盖项及原因：
- 异常传参场景：该键的取值只被 fused Triton 前向模板消费
  （torch/_inductor/kernel/flex/templates/common.py.jinja:116-120，forward_block_mn）；
  eager 分解路径不读取该值，_apply_kernel_options 只补默认值、不校验该键，故无 eager 可稳定断言的异常契约。
- 混合设备类型：flex_attention 要求 q/k/v 位于同一设备，不存在合法的 CPU/NPU 混合输入。
- fused kernel 的 NaN 守卫语义：本环境不可观察，见下方平台限制，未记为通过。

消费点（源码依据，修正上一轮“只消费于 common”的不完整描述）：
- 上游前向模板 templates/common.py.jinja:116-120（forward_block_mn）读取该键；
  torch_npu 前向模板 torch_npu/_inductor/kernel/flexattention_template.py:491,805
  （forward_block_mn_sparse_mask / forward_block_mn_full）同样读取。
- 上游 flex_attention_backward_template 仅由 flex_backwards + utilities 组成
  （torch/_inductor/kernel/flex/flex_attention.py:661-666），不含 common；
  torch_npu 反向模板 flexattention_template.py:876-879 只包装上游反向模板。
  故反向模板不读取该键，bwd_ 为 no-op。
- torch_npu tiling 在 torch_npu/_inductor/kernel/flex_attention.py:1759/2014 等处执行
  cur_kernel_options.update(cfg)；cfg 只带块大小/launch 参数，不覆盖 ROWS_GUARANTEED_SAFE 布尔键。

平台限制（实测，不得记为通过，不得据此宣称 fused kernel 行为已验证）：
- eager 数学路径不读取 kernel_options：不编译时公开 flex_attention 走未融合分解路径
  （torch/nn/attention/flex_attention.py:2620-2665），告警 materializes full scores。
  故本文件只验证注解/默认值契约、公开入口接受性、fwd_/bwd_ 前缀、eager 数值/梯度正确性，
  以及 windowed 掩码在 eager 下“物化整行不受影响”的文档语义。
- 本环境 compile 探针仅覆盖 fp32、shape (1,2,64,32)、无显式 BlockMask：
  `torch.compile(flex_attention, fullgraph=True)` 抛
  `torch._inductor.exc.InductorError: LoweringException: AssertionError: Torch not compiled with CUDA enabled`，
  且告警 `triton-ascend is not installed`（原始输出见尝试目录 probe/probe_compile.log）。
  fused 路径不可用。
- 型号限制：本机 Ascend910B4 不在 torch_npu/_inductor/docs/feature/flex_attention/overview.md
  「支持的型号」内（:125-127 仅列 Ascend 950PR&950DT 系列），fused flex 未声明支持本型号。
- 结论：eager 语义与键透传已验证；fused 的 NaN 守卫语义未验证。

其他源码依据：
- FlexKernelOptions docstring（torch/nn/attention/flex_attention.py:226-245）：
  “If True, skips the guard that sanitizes the softmax row maximum ... Each row must therefore
  have an unmasked key in the *first* block scheduled for it ... Eager execution materializes the
  full row and is unaffected, so the NaN appears only under torch.compile. ... Default: False.”
- fwd_/bwd_ 前缀约定（torch/nn/attention/flex_attention.py:151-152）。
- flex_attention 公共入口在 torch/nn/attention/flex_attention.py:2555 调用 _apply_kernel_options；
  后者在 :2130 复制调用方 dict，并在 :2163 setdefault False。

注意：非图模式浮点结果以 CPU Golden 为基准，将设备输出移至 CPU 后用
     torch.testing.assert_close 比较；容差取 rtol=1e-4 / atol=1e-5。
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
    BlockMask,
    FlexKernelOptions,
    _apply_kernel_options,
    create_block_mask,
    flex_attention,
)


def _golden_attention(query, key, value, mask=None):
    """Reference attention output computed with fp32 math on CPU."""
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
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


def causal_mask_mod(batch, head, q_idx, kv_idx):
    """Lower-triangular causal mask_mod used to build the block masks."""
    return q_idx >= kv_idx


def window_mask_mod(batch, head, q_idx, kv_idx):
    """Local/windowed mask: at most 16 keys back, never a future key.

    A late row has no unmasked key in the first KV block, while earlier rows in
    the same query block keep that block scheduled. The block mask therefore
    looks live at block granularity although some rows are empty in their first
    scheduled block, which is exactly the stronger condition the docstring warns
    about for ROWS_GUARANTEED_SAFE.
    """
    return (q_idx >= kv_idx) & ((q_idx - kv_idx) < 16)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFlexKernelOptionsRowsGuaranteedSafe(TestCase):
    """Cases for the documented FlexKernelOptions.ROWS_GUARANTEED_SAFE contract."""

    TOL = {"rtol": 1e-4, "atol": 1e-5}

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        torch.manual_seed(0)
        self.q_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.k_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.v_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.grad_out_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.tril_cpu = torch.tril(torch.ones(64, 64, dtype=torch.bool))

    def _device_inputs(self, requires_grad=False):
        q = self.q_cpu.to(self.device_name).requires_grad_(requires_grad)
        k = self.k_cpu.to(self.device_name).requires_grad_(requires_grad)
        v = self.v_cpu.to(self.device_name).requires_grad_(requires_grad)
        return q, k, v

    def _causal_block_mask(self):
        return create_block_mask(
            causal_mask_mod, B=1, H=2, Q_LEN=64, KV_LEN=64,
            device=self.device_name, BLOCK_SIZE=(32, 32),
        )

    def _forward(self, kernel_options=None, block_mask=None):
        q, k, v = self._device_inputs()
        out = flex_attention(q, k, v, block_mask=block_mask, kernel_options=kernel_options)
        return out.float().cpu()

    def _forward_backward(self, kernel_options, block_mask=None):
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, block_mask=block_mask, kernel_options=kernel_options)
        out.backward(self.grad_out_cpu.to(self.device_name))
        self.assertIsNotNone(q.grad)
        self.assertIsNotNone(k.grad)
        self.assertIsNotNone(v.grad)
        return (
            out.float().cpu(),
            q.grad.float().cpu(),
            k.grad.float().cpu(),
            v.grad.float().cpu(),
        )

    def test_rows_guaranteed_safe_key_metadata(self):
        """The key is an optional bool TypedDict field, not a runtime attribute."""
        # Fails if the key is removed, made required, annotated with a non-bool
        # type, or exposed as a class attribute.
        self.assertIn("ROWS_GUARANTEED_SAFE", FlexKernelOptions.__annotations__)
        self.assertIn("ROWS_GUARANTEED_SAFE", FlexKernelOptions.__optional_keys__)
        self.assertNotIn("ROWS_GUARANTEED_SAFE", FlexKernelOptions.__required_keys__)
        hints = typing.get_type_hints(FlexKernelOptions)
        self.assertIs(bool, hints["ROWS_GUARANTEED_SAFE"])
        opts = FlexKernelOptions(ROWS_GUARANTEED_SAFE=True)
        self.assertIsInstance(opts, dict)
        self.assertEqual({"ROWS_GUARANTEED_SAFE": True}, opts)
        self.assertFalse(hasattr(FlexKernelOptions, "ROWS_GUARANTEED_SAFE"))

    def test_rows_guaranteed_safe_default_and_prefix_contract(self):
        """Helper regression: _apply_kernel_options defaults the key to False and keeps fwd_.

        This calls the internal helper with CPU tensors, so it only documents the
        default/prefix bookkeeping; the public-entry behavior is covered by the
        forward/backward cases below.
        """
        # Fails if the default is not False, if an explicit True is overwritten,
        # or if the fwd_-prefixed spelling does not survive while the bare key
        # still receives the False default.
        default_opts = _apply_kernel_options(self.q_cpu, self.k_cpu, self.v_cpu, False, None)
        self.assertIs(default_opts["ROWS_GUARANTEED_SAFE"], False)
        explicit_opts = _apply_kernel_options(
            self.q_cpu, self.k_cpu, self.v_cpu, False,
            {"ROWS_GUARANTEED_SAFE": True},
        )
        self.assertIs(explicit_opts["ROWS_GUARANTEED_SAFE"], True)
        prefixed_opts = _apply_kernel_options(
            self.q_cpu, self.k_cpu, self.v_cpu, False,
            {"fwd_ROWS_GUARANTEED_SAFE": True},
        )
        self.assertIs(prefixed_opts["fwd_ROWS_GUARANTEED_SAFE"], True)
        self.assertIs(prefixed_opts["ROWS_GUARANTEED_SAFE"], False)

    def test_rows_guaranteed_safe_unsafe_windowed_mask_eager_unaffected(self):
        """A row-empty first block is harmless in eager because the full row is materialized.

        The docstring says eager execution materializes the full row and is
        unaffected, so the NaN appears only under torch.compile. This case
        builds a windowed mask whose block metadata marks KV block 0 live for
        query block 32..63 because rows 32..47 need it, while rows 48..63 have
        no unmasked key there. It then checks that eager True/False agree with
        the windowed golden. It intentionally does not assert NaN in eager.
        """
        bm = create_block_mask(
            window_mask_mod, B=1, H=2, Q_LEN=64, KV_LEN=64,
            device=self.device_name, BLOCK_SIZE=(32, 32),
        )
        q_idx = torch.arange(64)[:, None]
        kv_idx = torch.arange(64)[None, :]
        window = (q_idx >= kv_idx) & ((q_idx - kv_idx) < 16)
        # Block-level premise: query block 32..63 schedules KV block 0.
        block_dense = bm.to_dense().cpu()
        self.assertTrue(bool(block_dense[0, 0, 1, 0]))
        self.assertTrue(bool(block_dense[0, 0, 1, 1]))
        # Row-level premise: rows 48..63 are empty in KV block 0, rows 32..47
        # keep that block live, and rows 48..63 do attend later.
        self.assertFalse(bool(window[48:64, 0:32].any()))
        self.assertTrue(bool(window[32:48, 0:32].any()))
        self.assertTrue(bool(window[48:64, 32:64].any()))

        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu, window)
        out_true = self._forward({"ROWS_GUARANTEED_SAFE": True}, block_mask=bm)
        out_false = self._forward({"ROWS_GUARANTEED_SAFE": False}, block_mask=bm)
        torch.testing.assert_close(out_true, golden, **self.TOL)
        torch.testing.assert_close(out_false, golden, **self.TOL)
        torch.testing.assert_close(out_true, out_false, **self.TOL)
        self.assertTrue(bool(torch.isfinite(out_true).all()))
        self.assertTrue(bool(torch.isfinite(out_false).all()))

    def test_rows_guaranteed_safe_causal_forward_and_backward(self):
        """Causal True forward matches golden; bare-key backward gradients match too.

        The bare key is the main backward case. The documented bwd_ spelling is
        also accepted, but it is a no-op here: the upstream flex_backwards
        template (flex_attention_backward_template = flex_backwards + utilities)
        does not include common.py.jinja, and the torch_npu backward wrapper does
        not read ROWS_GUARANTEED_SAFE either.
        """
        bm = self._causal_block_mask()
        golden_out, golden_q, golden_k, golden_v = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu, self.tril_cpu
        )
        # Forward: causal is the documented safe case.
        out = self._forward({"ROWS_GUARANTEED_SAFE": True}, block_mask=bm)
        torch.testing.assert_close(out, golden_out, **self.TOL)
        # Backward main case: bare key carries correct dQ/dK/dV.
        out_bare, qg, kg, vg = self._forward_backward(
            {"ROWS_GUARANTEED_SAFE": True}, block_mask=bm
        )
        torch.testing.assert_close(out_bare, golden_out, **self.TOL)
        torch.testing.assert_close(qg, golden_q, **self.TOL)
        torch.testing.assert_close(kg, golden_k, **self.TOL)
        torch.testing.assert_close(vg, golden_v, **self.TOL)
        # The bwd_ spelling is accepted and does not change the gradients.
        out_none, qn, kn, vn = self._forward_backward(None, block_mask=bm)
        out_pref, qp, kp, vp = self._forward_backward(
            {"bwd_ROWS_GUARANTEED_SAFE": True}, block_mask=bm
        )
        torch.testing.assert_close(out_pref, out_bare, **self.TOL)
        torch.testing.assert_close(out_pref, out_none, **self.TOL)
        torch.testing.assert_close(qp, qg, **self.TOL)
        torch.testing.assert_close(kp, kg, **self.TOL)
        torch.testing.assert_close(vp, vg, **self.TOL)

    def test_rows_guaranteed_safe_typed_dict_and_caller_dict(self):
        """A FlexKernelOptions instance is accepted; the caller dict is not mutated."""
        # Fails if the public entry rejects a TypedDict-constructed instance, or
        # if it injects defaults (BACKEND, BLOCKS_ARE_CONTIGUOUS, ...) into the
        # caller's dict instead of copying it.
        opts = FlexKernelOptions(ROWS_GUARANTEED_SAFE=True)
        self.assertEqual({"ROWS_GUARANTEED_SAFE": True}, opts)
        bm = self._causal_block_mask()
        golden_out, golden_q, golden_k, golden_v = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu, self.tril_cpu
        )
        out = self._forward(opts, block_mask=bm)
        torch.testing.assert_close(out, golden_out, **self.TOL)

        caller = {"ROWS_GUARANTEED_SAFE": True}
        snapshot = dict(caller)
        out_b, qg, kg, vg = self._forward_backward(caller, block_mask=bm)
        self.assertEqual(snapshot, caller)
        self.assertEqual(["ROWS_GUARANTEED_SAFE"], list(caller))
        torch.testing.assert_close(out_b, golden_out, **self.TOL)
        torch.testing.assert_close(qg, golden_q, **self.TOL)
        torch.testing.assert_close(kg, golden_k, **self.TOL)
        torch.testing.assert_close(vg, golden_v, **self.TOL)

    def test_rows_guaranteed_safe_explicit_block_mask_true(self):
        """An explicitly constructed causal BlockMask accepts the True flag."""
        # Fails if from_kv_blocks / the public entry rejects the explicit
        # BlockMask, or if the block-sparse causal output deviates from golden.
        # This only checks acceptance and numerics; it makes no claim that the
        # fused kernel consumes the flag.
        kv_num_blocks = torch.ones(1, 2, 1, dtype=torch.int32, device=self.device_name)
        kv_indices = torch.zeros(1, 2, 1, 1, dtype=torch.int32, device=self.device_name)
        bm = BlockMask.from_kv_blocks(
            kv_num_blocks, kv_indices, BLOCK_SIZE=64,
            mask_mod=causal_mask_mod, seq_lengths=(64, 64),
        )
        self.assertIsInstance(bm, BlockMask)
        # No full-block split: mask_mod is applied to this block.
        self.assertIsNone(bm.full_kv_num_blocks)
        out = self._forward({"ROWS_GUARANTEED_SAFE": True}, block_mask=bm)
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu, self.tril_cpu)
        torch.testing.assert_close(out, golden, **self.TOL)


if __name__ == "__main__":
    run_tests()
