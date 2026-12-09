# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.num_warps 的键契约与 eager 接受性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.num_warps
API 签名：num_warps: NotRequired[int]；FlexKernelOptions(TypedDict, total=False) 的可选键注解，
          经 kernel_options 传入 flex_attention，不是运行时类属性；缺省值由 autotuning 决定

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况（对应 test 方法） |
|----------|------|------------------------------|
| 键契约/注解 | 可选键、NotRequired[int]、非必填、非类属性、空 options 不注入 | 已覆盖（key_metadata） |
| eager 接受性（前向拼写） | 裸键、fwd_ 前缀、TypedDict 实例、缺省 | 已覆盖（forward_value_spellings） |
| 调用链透传 | HOP 收到 num_warps/bwd_num_warps 键值未被改写 | 已覆盖（options_reach_hop） |
| 反向数值 | bwd_num_warps 4/8、裸键、fwd_ 前缀的 dQ/dK/dV | 已覆盖（backward_bare_and_bwd） |
| 组合键共存 | 与 num_stages/bwd_num_stages 同时传入 | 已覆盖（combined_with_num_stages） |
| 副作用/隔离 | 公开调用不改写调用方 dict、不写入内部默认键 | 已覆盖（caller_dict_not_mutated） |
| 异常传参 | 该键无稳定异常契约 | 未覆盖（eager 不消费取值，_apply_kernel_options 不校验） |
| 混合设备类型 | q/k/v 必须同设备 | 未覆盖（无合法 CPU/NPU 混合输入） |

各用例的独立验证点与可证伪性：
- key_metadata：键存在、NotRequired[int]、可选、非必填、非类属性，空 FlexKernelOptions() 不含隐式键；
  实现删除注解/改为必填/改为非 int 注解即失败。
- options_reach_hop：spy flex_attention_hop，公开调用后断言 HOP 收到的 num_warps=8 与 bwd_num_warps=4
  未被改写/剥离，且调用方 dict 不变；入口丢键、改名、改写值、剥前缀或写回默认键即失败。
- forward_value_spellings：裸键 4/8、fwd_ 前缀 4/8、TypedDict 实例与缺省路径均被接受且前向输出等于
  CPU Golden，缺省与显式一致；入口拒绝合法拼写、缺省处理出错或注意力数学错误即失败。
- backward_bare_and_bwd：bwd_num_warps 4/8、裸 num_warps=8、fwd_num_warps=8 四种反向子用例的
  dQ/dK/dV 等于 CPU Golden；反向梯度错误或合法拼写被拒绝即失败。
- combined_with_num_stages：num_warps+num_stages（前向）与 bwd_num_warps+bwd_num_stages（反向）
  共存被接受且数值等于 Golden；组合键冲突或数值错误即失败。
- caller_dict_not_mutated：前向/反向公开调用后调用方 dict 与快照逐项相等，且不出现 BACKEND、
  PRESCALE_QK、OUTPUT_LOGSUMEXP 等内部默认键；实现原地 setdefault/剥前缀写回即失败。

未覆盖项及原因：
- 平台限制（2026-12-02 实测，ASCEND_RT_VISIBLE_DEVICES=2，Ascend910B4，
  torch 2.15.0+cpu / torch_npu 2.15.0.dev20261118）：
  * eager 数学路径不读取 kernel_options：torch/_higher_order_ops/flex_attention.py:184 的
    _math_attention_inner 接收该参数但未使用（:226 math_attention 仅转发），故 eager 下
    num_warps 只影响接受性，不验证 warp 调度。
  * torch.compile(flex_attention, fullgraph=True, dynamic=False) 加 {"num_warps": 4} 抛
    torch._inductor.exc.InductorError: SympifyError: SympifyError: [2, 64, 32]，
    栈落在 torch_npu/_inductor/scheduler.py:363 fuse_nodes_once → torch/_inductor/scheduler.py，
    属 NPU scheduler 融合阶段失败，与 num_warps 无因果关系（原始日志
    attempts/.../probes/probe_compile.log），fused 前向/反向在本环境不可用。
  * NPU fused 主 tiling 路径（seq>=128）用 cur_kernel_options.update(cfg) 覆盖 num_warps
    （torch_npu/_inductor/kernel/flex_attention.py:1759、:2014；注释 “NPU tiling owns block
    sizes and launch dimensions”），反向 dQ/dKdV 子路径还硬编码 num_warps=4（:3575、:3593）。
    因此即使编译可用，用户 num_warps 在 fused 主路径也被 tiling 覆盖。
  * 短序列 decode 路径（seq<128，_use_flex_decoding 见同文件 :966-1023）用
    cur_kernel_options.setdefault("num_warps", num_warps)（:1196-1212）会保留用户值；
    本环境编译不可用，故该路径在本次实测中不可观察。
  * Ascend910B4 不在 torch_npu 文档声明的 fused flex 支持型号内
    （torch_npu/_inductor/docs/feature/flex_attention/overview.md:125-127 仅列 950PR&950DT）。
  结论：本文件验证键注解契约、eager 接受性、HOP 透传、fwd_/bwd_ 拼写接受性、调用隔离与
  数值等价；不宣称 kernel warp 调度或前缀在 fused kernel 中生效。
- 未融合 eager 公开入口会告警 materializes full scores，反向梯度经 eager 分解在设备上计算，
  用于校验数值正确性，不覆盖 kernel 调参效果。
- 异常传参：该键值为 kernel 调参参数，_apply_kernel_options 不校验，eager 不消费，无稳定异常契约。
- 混合设备：flex_attention 要求 q/k/v 位于同一设备，无合法 CPU/NPU 混合输入场景。

源码依据：
- 键注解与 autotuning 默认：torch/nn/attention/flex_attention.py:188-190。
- fwd_/bwd_ 前缀通用规则：同文件 :151-152（“can be prefixed with fwd_ or bwd_”）。
- 调用方 dict 先复制、内部默认键 setdefault：同文件 :2130-2141、:2161-2166。
- CUDA inductor 剥前缀：torch/_inductor/kernel/flex/flex_attention.py:462-470（前向 fwd_），
  :1077-1085（反向 bwd_）；bwd_num_warps 上游示例见 torch/_inductor/kernel/flex/common.py:79-82。
- NPU tiling 覆盖/硬编码：torch_npu/_inductor/kernel/flex_attention.py 上述各处。

注意：非图模式浮点结果以 CPU Golden 为基准，设备输出移至 CPU 后用
     torch.testing.assert_close 比较，容差 rtol=1e-4 / atol=1e-5。
"""
import math
import os
import typing
import unittest
from unittest import mock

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

import torch.nn.attention.flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import FlexKernelOptions, flex_attention

KEY = "num_warps"
TOL = dict(rtol=1e-4, atol=1e-5)


def _golden_attention(query, key, value):
    """Reference attention computed with fp32 math (device-independent)."""
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    return torch.matmul(torch.softmax(scores, dim=-1), value.float())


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
class TestFlexKernelOptionsNumWarps(TestCase):
    """Cases for the documented FlexKernelOptions.num_warps key contract."""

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

    def _run_forward(self, kernel_options):
        q, k, v = self._device_inputs()
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        return out.float().cpu()

    def _run_backward(self, kernel_options):
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        out.backward(self.grad_out_cpu.to(self.device_name))
        return (out.float().cpu(), q.grad.float().cpu(),
                k.grad.float().cpu(), v.grad.float().cpu())

    def _golden_bwd(self):
        return _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu)

    def test_num_warps_key_metadata(self):
        """num_warps is an optional NotRequired[int] key, absent by default."""
        # Fails if the key is removed, made required, or annotated non-int.
        self.assertIn(KEY, FlexKernelOptions.__annotations__)
        self.assertIn(KEY, FlexKernelOptions.__optional_keys__)
        self.assertNotIn(KEY, FlexKernelOptions.__required_keys__)
        self.assertFalse(FlexKernelOptions.__total__)
        hints = typing.get_type_hints(FlexKernelOptions, include_extras=True)
        self.assertIs(typing.NotRequired, typing.get_origin(hints[KEY]))
        self.assertEqual((int,), typing.get_args(hints[KEY]))
        # Omission is the documented autotuning default: no value is injected.
        self.assertEqual({}, FlexKernelOptions())
        # TypedDict keys are type metadata, not runtime class attributes.
        self.assertFalse(hasattr(FlexKernelOptions, KEY))

    def test_num_warps_options_reach_hop(self):
        """The public entry forwards the key values to the flex_attention HOP unchanged.

        flex_attention_hop is spied (record the kernel_options, then call the
        original) so the key/value crossing the operator boundary is observable.
        Eager execution itself does not consume the warp count.
        """
        original_hop = flex_attention_module.flex_attention_hop

        def make_spy(recorded):
            def spy(*args, **kwargs):
                options = args[6] if len(args) > 6 else kwargs["kernel_options"]
                recorded.append(dict(options))
                return original_hop(*args, **kwargs)
            return spy

        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)

        # Forward: a bare num_warps must reach the HOP with the same value.
        forward_calls = []
        options = {KEY: 8}
        snapshot = dict(options)
        with mock.patch.object(flex_attention_module, "flex_attention_hop",
                               new=make_spy(forward_calls)):
            out = self._run_forward(options)
        # Fails if the call is not a real attention computation.
        torch.testing.assert_close(out, golden, **TOL)
        # Fails if the entry drops, renames, or rewrites the key before the HOP.
        self.assertEqual(1, len(forward_calls))
        self.assertEqual(8, forward_calls[0][KEY])
        self.assertIs(int, type(forward_calls[0][KEY]))
        self.assertNotIn("fwd_" + KEY, forward_calls[0])
        # The caller-owned dict is not rewritten while forwarding.
        self.assertEqual(snapshot, options)

        # Backward: bwd_num_warps must reach the HOP unmodified, without being
        # converted into the bare key (prefix isolation happens later, in the
        # fused inductor path).
        backward_calls = []
        bwd_options = {"bwd_" + KEY: 4}
        bwd_snapshot = dict(bwd_options)
        with mock.patch.object(flex_attention_module, "flex_attention_hop",
                               new=make_spy(backward_calls)):
            out, qg, kg, vg = self._run_backward(bwd_options)
        golden_out, gq, gk, gv = self._golden_bwd()
        torch.testing.assert_close(out, golden_out, **TOL)
        for grad, expected in ((qg, gq), (kg, gk), (vg, gv)):
            torch.testing.assert_close(grad, expected, **TOL)
        self.assertEqual(1, len(backward_calls))
        self.assertEqual(4, backward_calls[0]["bwd_" + KEY])
        self.assertNotIn(KEY, backward_calls[0])
        self.assertEqual(bwd_snapshot, bwd_options)

    def test_num_warps_forward_value_spellings(self):
        """Bare num_warps, its fwd_ prefix and a FlexKernelOptions instance are accepted.

        Eager execution does not consume the warp count, so this checks public
        entry acceptance and numeric compatibility with the CPU Golden only.
        """
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        baseline = self._run_forward(None)
        # Fails if the omitted-key path is mishandled or default math is wrong.
        torch.testing.assert_close(baseline, golden, **TOL)

        cases = (
            ("bare_4", {KEY: 4}),
            ("bare_8", {KEY: 8}),
            ("fwd_4", {"fwd_" + KEY: 4}),
            ("fwd_8", {"fwd_" + KEY: 8}),
        )
        for name, options in cases:
            with self.subTest(spelling=name):
                # Fails if a documented spelling is rejected or math is wrong.
                out = self._run_forward(dict(options))
                torch.testing.assert_close(out, golden, **TOL)
                # Fails if an explicit option perturbs eager numerics relative
                # to the no-options default path.
                torch.testing.assert_close(out, baseline, **TOL)

        instance: FlexKernelOptions = FlexKernelOptions(num_warps=8)
        with self.subTest(spelling="typed_dict_instance"):
            # Fails if the documented TypedDict form is rejected or rewritten.
            out = self._run_forward(instance)
            torch.testing.assert_close(out, golden, **TOL)
            self.assertEqual({KEY: 8}, dict(instance))

    def test_num_warps_backward_bare_and_bwd(self):
        """Backward accepts bwd_num_warps 4/8, bare num_warps and fwd_num_warps.

        dQ/dK/dV must match the CPU Golden for every spelling. The fwd_/bwd_
        prefix isolation only happens in the fused inductor path
        (torch/_inductor/kernel/flex/flex_attention.py:1077-1085); eager
        backward does not consume the value.
        """
        golden_out, gq, gk, gv = self._golden_bwd()
        cases = (
            ("bwd_4", {"bwd_" + KEY: 4}),
            ("bwd_8", {"bwd_" + KEY: 8}),
            ("bare_8", {KEY: 8}),
            ("fwd_8", {"fwd_" + KEY: 8}),
        )
        for name, options in cases:
            with self.subTest(spelling=name):
                # Fails if a legitimate spelling is rejected or gradients are wrong.
                out, qg, kg, vg = self._run_backward(dict(options))
                torch.testing.assert_close(out, golden_out, **TOL)
                for grad, expected in ((qg, gq), (kg, gk), (vg, gv)):
                    torch.testing.assert_close(grad, expected, **TOL)

    def test_num_warps_combined_with_num_stages(self):
        """num_warps coexists with num_stages on both forward and backward paths."""
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        golden_out, gq, gk, gv = self._golden_bwd()
        # Fails if the two documented knobs conflict or change the numerics.
        out = self._run_forward({KEY: 4, "num_stages": 2})
        torch.testing.assert_close(out, golden, **TOL)
        out, qg, kg, vg = self._run_backward(
            {"bwd_" + KEY: 8, "bwd_num_stages": 2})
        torch.testing.assert_close(out, golden_out, **TOL)
        for grad, expected in ((qg, gq), (kg, gk), (vg, gv)):
            torch.testing.assert_close(grad, expected, **TOL)

    def test_num_warps_caller_dict_not_mutated(self):
        """Public calls never rewrite the caller's kernel_options dict."""
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        options = {KEY: 8, "num_stages": 2}
        snapshot = dict(options)
        out = self._run_forward(options)
        torch.testing.assert_close(out, golden, **TOL)
        # Fails if the implementation strips prefixes or setdefaults defaults
        # (BACKEND, PRESCALE_QK, OUTPUT_LOGSUMEXP, ...) into the caller dict.
        self.assertEqual(snapshot, options)
        for leaked in ("BACKEND", "PRESCALE_QK", "ROWS_GUARANTEED_SAFE",
                       "OUTPUT_LOGSUMEXP", "BLOCK_M", "BLOCK_N"):
            self.assertNotIn(leaked, options)

        bwd_options = {"bwd_" + KEY: 4, "bwd_num_stages": 2}
        bwd_snapshot = dict(bwd_options)
        golden_out, gq, gk, gv = self._golden_bwd()
        out, qg, kg, vg = self._run_backward(bwd_options)
        torch.testing.assert_close(out, golden_out, **TOL)
        for grad, expected in ((qg, gq), (kg, gk), (vg, gv)):
            torch.testing.assert_close(grad, expected, **TOL)
        # Fails if the bwd_ prefix is stripped or defaults are written back.
        self.assertEqual(bwd_snapshot, bwd_options)


if __name__ == "__main__":
    run_tests()
