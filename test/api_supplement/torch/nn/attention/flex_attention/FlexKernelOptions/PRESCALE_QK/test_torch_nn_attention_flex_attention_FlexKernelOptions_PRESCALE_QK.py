# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.PRESCALE_QK 键功能正确性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.PRESCALE_QK
API 签名：PRESCALE_QK: NotRequired[bool]；TypedDict 可选键，默认 False，经 kernel_options 传给
          flex_attention；eager 分解不读取该值，fused 前向/反向模板按该键决定是否预乘 SM_SCALE。

真实消费点（源码依据）：
- 上游 fused 前向模板 torch/_inductor/kernel/flex/templates/common.py.jinja:48-49 与 :110-111：
  `if not PRESCALE_QK: qk *= SM_SCALE` / `post_mod_scores *= RCP_LN2`（False/缺省分支）；
  True 分支的实际预乘在 :175-176：`if PRESCALE_QK: q = (q * SM_SCALE * RCP_LN2).to(...)`，
  即 True 时分数在 score_mod 之前已按 SM_SCALE/RCP_LN2 预缩放。
- torch_npu 自有 fused 模板 torch_npu/_inductor/kernel/flexattention_template.py:414/538/764 等
  同样按 PRESCALE_QK 分支处理前向分数。
- torch_npu 自有 lowering torch_npu/_inductor/kernel/flex_attention.py:4058：
  `if not kernel_options.get("PRESCALE_QK", False): <grad_key_accum 乘 SM_SCALE>`
  （源码为 aten.mul_ 就地乘 sm_scale），决定反向 dK 累加器是否再乘 SM_SCALE。
- 默认注入与注解：torch/nn/attention/flex_attention.py:2162 setdefault("PRESCALE_QK", False)；
  注解见同文件 :222-224；fwd_/bwd_ 前缀语法见 :151-152。

本环境实测（2026-12-02/03，ASCEND_RT_VISIBLE_DEVICES=0，Ascend910B4，CANN 9.2.0，
torch 2.15.0+cpu / torch_npu 2.15.0.dev20261118）：
- 设置 FORCE_USE_FLEX_ATTENTION=True 后，torch.compile(flex_attention, fullgraph=True,
  dynamic=False) 在 q/k/v (1,2,64,32) fp32、score_mod=s*s 上前向编译执行成功。
  按两条分支的真实数学语义在 CPU fp32 构造独立参考：
  * False：scores = SM_SCALE*(q·k)，score_mod 后做自然 softmax；
  * True：q 预乘 SM_SCALE*RCP_LN2（RCP_LN2=1.44269504，与上游模板一致），
    score_mod 后按 base-2 softmax（等价于自然 softmax 乘 ln2）。
  实测 PRESCALE_QK=True 输出与 True 参考最大绝对差约 4e-6、相对差约 6e-7；
  False 输出与 False 参考最大绝对差约 3e-6、相对差约 6e-7。True 输出与 False 参考
  相差约 0.95（相对约 3.0e-1），False 输出与 True 参考同样相差约 0.95。
  两侧各自只匹配本分支参考，这是该键在 NPU fused 前向路径被真实消费的编译路径证据
  （若实现忽略该键，True 输出会落回 False 参考，反之亦然）。
- 同一编译路径、identity score_mod 下 True/False/缺省彼此一致（相对差约 1.9e-7），且与 CPU
  Golden 一致（相对差约 3e-7）；该等价是数学结果，不单独证明 kernel 消费该键。
- 同一条 FORCE=True 编译前向、非线性 score_mod=s*s 下省略 PRESCALE_QK：输出 sum 与
  out_false 在 TOL 内一致（本次实测逐位相同），且只匹配 False 参考。这是默认 False 的
  判别性证据（默认解析为 False 而非 True），不写“逐位相同”作为契约。
- 不设 FORCE_USE_FLEX_ATTENTION=True 时走 decoding 分支，编译抛
  torch._inductor.exc.InductorError: SympifyError [2, 64, 32]。
- fused 反向：fused 前向成功，但反向编译 `triton_flex_attention_backward_*` 失败并抛
  torch._inductor.exc.InductorError: SympifyError [2, 64]；本环境未取得 fused 反向结果。
- eager（未编译）公开入口走未融合分解路径并告警 materializes full scores，不读取
  PRESCALE_QK 取值；eager 反向亦不消费该键。
- 本机 Ascend910B4 不在 torch_npu/_inductor/docs/feature/flex_attention/overview.md:125-127
  「支持的型号」（仅 Ascend 950PR&950DT 系列）内，故上述 fused 结论只代表本机型号，
  不代表 fused 路径全局不可用；也不得把 eager 数值等价写成 kernel 已生效。

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况（对应 test 方法） |
|----------|------|------------------------------|
| 空/非空 | 键缺省 vs 显式 False/True | 已覆盖（compiled_nonlinear_consumed、compiled_identity_equivalent、key_metadata） |
| 枚举选项 | True 与 False | 已覆盖（compiled_nonlinear_consumed、backward_true_false） |
| 参数类型 | NotRequired[bool]、可选键、非类属性、TypedDict 实例 | 已覆盖（key_metadata、typed_dict_instance） |
| 传参与不传参 | 裸键、fwd_/bwd_ 前缀、前缀与裸键共存 | 已覆盖（prefix_and_bare_coexist、key_metadata） |
| 等价类/边界值 | 非线性 score_mod 下 True/False 各自匹配本分支独立参考；线性下数学等价 | 已覆盖（compiled_nonlinear_consumed、compiled_identity_equivalent） |
| 正常传参场景 | 编译前向对照；eager 前向/反向对照 CPU Golden | 已覆盖（各方法） |
| 组合键 | PRESCALE_QK × WRITE_DQ 2×2 | 已覆盖（with_write_dq_matrix） |
| 调用方状态 | 公开入口不修改调用方 dict | 已覆盖（caller_dict_not_mutated） |
| 异常传参场景 | 该键自身无稳定异常契约 | 未覆盖（原因见下） |
| 混合设备类型 | q/k/v 必须同设备 | 未覆盖（原因见下） |

各用例的独立验证点：
- key_metadata：键存在、NotRequired[bool]、可选、非 required、非类属性；TypedDict 只携带传入键。
- compiled_nonlinear_consumed：FORCE=True 编译前向 + s*s score_mod；True/False 输出分别与
  按本分支数学语义构造的 CPU fp32 参考在 TOL 内一致，且各自不匹配另一分支的参考；
  同路径省略键的 out_default 与 False 参考在 TOL 内一致并只匹配 False。这是“键被消费 +
  默认 False”的判别性证据；忽略该键会使 True 输出落回 False 参考而失败。
- compiled_identity_equivalent：同一编译路径 + identity score_mod；True/False/缺省在容差内等价，
  缺省与显式 False 一致，并与 CPU Golden 对照。该等价是数学结果，不单独证明 kernel 消费。
- backward_true_false：eager 前向+反向，True/False 的 dQ/dK/dV 对照 CPU Golden 且彼此一致；
  docstring 明示 eager 反向不消费该键。
- with_write_dq_matrix：PRESCALE_QK × WRITE_DQ 2×2 组合的 eager 前向/反向回归。
- prefix_and_bare_coexist：同时传 PRESCALE_QK=False 与 fwd_PRESCALE_QK=True（以及反向组合）
  被公开入口接受且数值正确；eager 不解析前缀，不声称前缀阶段隔离。
- typed_dict_instance：FlexKernelOptions 实例可直接作为 kernel_options，前向/反向正确。
- caller_dict_not_mutated：前向+反向调用后调用方 dict 内容不变（不把键顺序当契约）。

未覆盖项及原因：
- fused 反向数值：本环境反向编译抛 InductorError SympifyError [2, 64]，未取得 fused 梯度；
  本文件只验证 eager 反向，不宣称 fused 反向已验证。
- decoding 分支：不设 FORCE_USE_FLEX_ATTENTION=True 时编译抛 SympifyError [2, 64, 32]；
  未把该平台失败固化为期望异常。
- 异常传参：上游未规定 PRESCALE_QK 取值本身的稳定异常契约，不构造无关冲突用例。
- 混合设备类型：flex_attention 要求 q/k/v 位于同一设备，不存在合法的 CPU/NPU 混合输入。

注意：非图模式浮点结果以 CPU Golden 为基准；设备输出移至 CPU 后用
     torch.testing.assert_close 比较。fused 前向与 Golden 的累加顺序不同，容差取
     rtol=1e-4 / atol=1e-5。compiled_nonlinear_consumed 用同一 TOL 判断“输出是否匹配
     某一分支参考”：匹配本分支参考、且用同一 TOL 判定不匹配另一分支参考，即为消费证据；
     不引入额外的“最小差异百分比”门槛。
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

KEY = "PRESCALE_QK"
TOL = {"rtol": 1e-4, "atol": 1e-5}
# Same constant the fused template uses for the base change (1/ln(2), truncated
# at 8 decimals as in torch/_inductor/kernel/flex/templates/common.py.jinja).
RCP_LN2 = 1.44269504


def _golden_attention(query, key, value):
    """Reference attention output computed with fp32 math on CPU."""
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    return torch.matmul(torch.softmax(scores, dim=-1), value.float())


def _golden_attention_prescale(query, key, value, score_mod, prescale_qk):
    """CPU fp32 reference following each PRESCALE_QK branch's real math.

    False (and the default): qk is scaled by SM_SCALE, score_mod is applied,
    then a natural softmax.
    True: q is pre-scaled by SM_SCALE * RCP_LN2 before the dot product, so
    score_mod sees scores scaled by SM_SCALE * RCP_LN2, and the template then
    exponentiates in base 2 (equivalent to a natural softmax of the modified
    score times ln(2)).
    """
    scale = 1.0 / math.sqrt(query.size(-1))
    qk = torch.matmul(query.float(), key.float().transpose(-2, -1))
    if prescale_qk:
        modified = score_mod(qk * scale * RCP_LN2, None, None, None, None)
        weights = torch.softmax(modified * math.log(2), dim=-1)
    else:
        modified = score_mod(qk * scale, None, None, None, None)
        weights = torch.softmax(modified, dim=-1)
    return torch.matmul(weights, value.float())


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
class TestFlexKernelOptionsPrescaleQk(TestCase):
    """Cases for the documented FlexKernelOptions.PRESCALE_QK contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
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

    def _forward(self, kernel_options):
        q, k, v = self._device_inputs()
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        return out.float().cpu()

    def _forward_backward(self, kernel_options, grad_out_cpu):
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        out.backward(grad_out_cpu.to(self.device_name))
        return (
            out.float().cpu(),
            q.grad.float().cpu(),
            k.grad.float().cpu(),
            v.grad.float().cpu(),
        )

    def _compiled_forward(self, kernel_options, score_mod=None):
        """Compile flex_attention fresh on this device and return one CPU output."""
        # A warm persistent FX-graph cache could replay an artifact compiled for
        # another kernel_options value, so force a miss for every scenario.
        from torch._inductor import config as inductor_config
        cached = inductor_config.fx_graph_cache
        inductor_config.fx_graph_cache = False
        torch._dynamo.reset()
        try:
            compiled = torch.compile(flex_attention, fullgraph=True, dynamic=False)
            q, k, v = self._device_inputs()
            if score_mod is None:
                out = compiled(q, k, v, kernel_options=kernel_options)
            else:
                out = compiled(q, k, v, score_mod, kernel_options=kernel_options)
        finally:
            inductor_config.fx_graph_cache = cached
        return out.float().cpu()

    def test_prescale_qk_key_metadata(self):
        """PRESCALE_QK is an optional NotRequired[bool], not a runtime class attribute."""
        # Fails if the key is removed, made required, or annotated with a
        # non-bool type.
        self.assertIn(KEY, FlexKernelOptions.__annotations__)
        self.assertIn(KEY, FlexKernelOptions.__optional_keys__)
        self.assertNotIn(KEY, FlexKernelOptions.__required_keys__)
        self.assertFalse(FlexKernelOptions.__total__)
        hints = typing.get_type_hints(FlexKernelOptions, include_extras=True)
        self.assertIs(typing.NotRequired, typing.get_origin(hints[KEY]))
        self.assertEqual((bool,), typing.get_args(hints[KEY]))
        # TypedDict construction yields a plain dict carrying just this key.
        opts = FlexKernelOptions(PRESCALE_QK=True)
        self.assertIsInstance(opts, dict)
        self.assertEqual({KEY: True}, opts)
        self.assertEqual({}, FlexKernelOptions())
        # TypedDict keys are type metadata, not runtime class attributes.
        self.assertFalse(hasattr(FlexKernelOptions, KEY))

    def _assert_distinct(self, actual, other, message):
        """Assert two tensors are NOT close under the same numerical TOL."""
        try:
            torch.testing.assert_close(actual, other, **TOL)
        except AssertionError:
            return
        self.fail(message)

    def test_prescale_qk_compiled_nonlinear_score_mod_consumed(self):
        """Compiled forward matches each branch's reference; the key is consumed.

        Independent CPU fp32 references are built from each branch's real math
        (see _golden_attention_prescale). With a nonlinear score_mod, prescaling
        QK before the score modification changes the result, so the True and
        False outputs follow different references. Each compiled output must
        match its own reference within TOL and must not match the other
        branch's reference under the same TOL. That is compile-path evidence
        the key is consumed: an implementation that ignored PRESCALE_QK would
        produce the False reference for both settings. No arbitrary
        minimum-error percentage is asserted, and an accurate result is never
        rejected merely for being close to the other branch.
        """
        def score_mod(score, b, h, m, n):
            return score * score

        ref_true = _golden_attention_prescale(
            self.q_cpu, self.k_cpu, self.v_cpu, score_mod, prescale_qk=True)
        ref_false = _golden_attention_prescale(
            self.q_cpu, self.k_cpu, self.v_cpu, score_mod, prescale_qk=False)
        out_true = self._compiled_forward(
            {"FORCE_USE_FLEX_ATTENTION": True, KEY: True}, score_mod)
        out_false = self._compiled_forward(
            {"FORCE_USE_FLEX_ATTENTION": True, KEY: False}, score_mod)
        out_default = self._compiled_forward(
            {"FORCE_USE_FLEX_ATTENTION": True}, score_mod)
        expected_shape = tuple(self.v_cpu.shape)
        for name, actual in (("true", out_true), ("false", out_false),
                             ("default", out_default)):
            with self.subTest(prescale=name):
                self.assertEqual(expected_shape, tuple(actual.shape))
                self.assertTrue(torch.isfinite(actual).all().item())
        # Independent numerical correctness of each branch.
        torch.testing.assert_close(out_true, ref_true, **TOL)
        torch.testing.assert_close(out_false, ref_false, **TOL)
        # Omitting the key resolves to False on this same compiled path.
        torch.testing.assert_close(out_default, ref_false, **TOL)
        # Compile-path consumption evidence: each output is only consistent
        # with its own branch's reference under TOL.
        self._assert_distinct(
            out_true, ref_false, "PRESCALE_QK=True matched the False reference")
        self._assert_distinct(
            out_false, ref_true, "PRESCALE_QK=False matched the True reference")
        self._assert_distinct(
            out_default, ref_true, "default matched the True reference")

    def test_prescale_qk_compiled_identity_equivalent(self):
        """Compiled identity score_mod keeps True/False/default numerically equal.

        Prescaling QK is mathematically equivalent to post-scaling for a linear
        (identity) score_mod, so all three forms must agree within tolerance.
        The omitted key also matches an explicit False, which shows the
        documented default on the compiled path. This equality alone does not
        prove the kernel consumes the key; the nonlinear case above does.
        """
        def score_mod(score, b, h, m, n):
            return score

        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        out_true = self._compiled_forward(
            {"FORCE_USE_FLEX_ATTENTION": True, KEY: True}, score_mod)
        out_false = self._compiled_forward(
            {"FORCE_USE_FLEX_ATTENTION": True, KEY: False}, score_mod)
        out_default = self._compiled_forward(
            {"FORCE_USE_FLEX_ATTENTION": True}, score_mod)
        for name, actual in (("true", out_true), ("false", out_false),
                             ("default", out_default)):
            with self.subTest(prescale=name):
                torch.testing.assert_close(actual, golden, **TOL)
        torch.testing.assert_close(out_true, out_false, **TOL)
        torch.testing.assert_close(out_default, out_false, **TOL)

    def test_prescale_qk_backward_true_false(self):
        """Eager backward is correct for both settings and identical between them.

        Eager execution decomposes flex_attention and does not consume
        PRESCALE_QK in the backward pass. This case therefore verifies the
        public entry accepts both values and yields correct eager gradients
        against the CPU Golden, not fused-kernel backward behavior (which is
        blocked on this platform and reported separately).
        """
        golden_out, golden_q, golden_k, golden_v = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu
        )
        results = {}
        for value in (True, False):
            with self.subTest(prescale=value):
                out, qg, kg, vg = self._forward_backward(
                    {KEY: value}, self.grad_out_cpu
                )
                torch.testing.assert_close(out, golden_out, **TOL)
                torch.testing.assert_close(qg, golden_q, **TOL)
                torch.testing.assert_close(kg, golden_k, **TOL)
                torch.testing.assert_close(vg, golden_v, **TOL)
                results[value] = (out, qg, kg, vg)
        for actual, expected in zip(results[True], results[False]):
            torch.testing.assert_close(actual, expected, **TOL)

    def test_prescale_qk_with_write_dq_matrix(self):
        """The full 2x2 PRESCALE_QK x WRITE_DQ matrix matches the CPU Golden."""
        # Fails if either option is rejected, or if combining them corrupts the
        # forward output or any gradient.
        golden_out, golden_q, golden_k, golden_v = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu
        )
        for prescale in (True, False):
            for write_dq in (True, False):
                with self.subTest(prescale=prescale, write_dq=write_dq):
                    opts = {KEY: prescale, "WRITE_DQ": write_dq}
                    out, qg, kg, vg = self._forward_backward(opts, self.grad_out_cpu)
                    torch.testing.assert_close(out, golden_out, **TOL)
                    torch.testing.assert_close(qg, golden_q, **TOL)
                    torch.testing.assert_close(kg, golden_k, **TOL)
                    torch.testing.assert_close(vg, golden_v, **TOL)

    def test_prescale_qk_prefix_and_bare_coexist(self):
        """Bare and fwd_/bwd_ prefixed keys coexist without distorting numerics.

        Eager execution ignores the option values, so this only proves the
        public entry accepts both spellings in one dict and keeps reference
        numerics. It must not be read as proof that the prefix isolates a
        forward or backward stage; no such isolation is claimed here.
        """
        golden_out, golden_q, golden_k, golden_v = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu
        )
        scenarios = (
            ("bare_false_fwd_true", {KEY: False, "fwd_PRESCALE_QK": True}),
            ("bare_true_bwd_false", {KEY: True, "bwd_PRESCALE_QK": False}),
        )
        for name, opts in scenarios:
            with self.subTest(case=name):
                out, qg, kg, vg = self._forward_backward(opts, self.grad_out_cpu)
                torch.testing.assert_close(out, golden_out, **TOL)
                torch.testing.assert_close(qg, golden_q, **TOL)
                torch.testing.assert_close(kg, golden_k, **TOL)
                torch.testing.assert_close(vg, golden_v, **TOL)

    def test_prescale_qk_typed_dict_instance(self):
        """A FlexKernelOptions instance is accepted directly as kernel_options."""
        # Fails if the public entry rejects a TypedDict-constructed instance or
        # returns wrong forward/backward values for it.
        opts = FlexKernelOptions(PRESCALE_QK=True)
        self.assertEqual({KEY: True}, opts)
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=opts)
        out.backward(self.grad_out_cpu.to(self.device_name))
        golden_out, golden_q, golden_k, golden_v = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu
        )
        torch.testing.assert_close(out.float().cpu(), golden_out, **TOL)
        torch.testing.assert_close(q.grad.float().cpu(), golden_q, **TOL)
        torch.testing.assert_close(k.grad.float().cpu(), golden_k, **TOL)
        torch.testing.assert_close(v.grad.float().cpu(), golden_v, **TOL)

    def test_prescale_qk_caller_dict_not_mutated(self):
        """The public entry does not write defaults into the caller's dict."""
        # Fails if the implementation mutates the caller's dict (for example by
        # injecting BACKEND/ROWS_GUARANTEED_SAFE/OUTPUT_LOGSUMEXP defaults).
        # Dict equality is order-insensitive; key order is not a contract.
        opts = {KEY: True, "WRITE_DQ": False}
        snapshot = dict(opts)
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=opts)
        out.backward(self.grad_out_cpu.to(self.device_name))
        self.assertEqual(snapshot, opts)
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        torch.testing.assert_close(out.float().cpu(), golden, **TOL)


if __name__ == "__main__":
    run_tests()
