# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.num_stages 键功能正确性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.num_stages
API 签名：num_stages: NotRequired[int]；FlexKernelOptions(TypedDict, total=False) 的可选键注解，
          经 kernel_options 传入 flex_attention，不是运行时类属性；默认值由 autotuning 决定

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况（对应 test 方法） |
|----------|------|------------------------------|
| 空/非空 | 键缺省、空 options 与显式传键 | 已覆盖（key_metadata、default_equals_explicit） |
| 枚举选项/等价类 | int 合法取值 1 与 2（文档未给示例） | 已覆盖（forward_value_matrix、backward_bwd_prefix） |
| 参数类型 | NotRequired[int]、可选键、非 required、非类属性 | 已覆盖（key_metadata） |
| 传参与不传参 | 裸键、fwd_/bwd_ 前缀、FlexKernelOptions 实例 | 已覆盖（forward_value_matrix、backward_bwd_prefix、typed_dict_instance） |
| 正常传参场景 | 前向输出 / 反向 dQ,dK,dV 对照 CPU Golden | 已覆盖（forward_value_matrix、backward_bwd_prefix） |
| 组合键 | 与 num_warps 同时传入（前向与反向） | 已覆盖（combined_with_num_warps） |
| 副作用/隔离 | 公开调用不改写调用方 dict、不注入默认键 | 已覆盖（caller_dict_not_mutated） |
| 异常传参场景 | 该键无稳定异常路径 | 未覆盖（eager 不消费取值，_apply_kernel_options 不校验） |
| 混合设备类型 | q/k/v 必须同设备 | 未覆盖（无合法 CPU/NPU 混合输入） |

各用例的独立验证点与可证伪性：
- key_metadata：键存在、NotRequired[int]、可选、非 required、非类属性，且空 FlexKernelOptions()
  不含隐式键；实现删除注解/改为必填/改为非 int 注解即失败。
- forward_value_matrix：裸键 num_stages=1/2 与前缀 fwd_num_stages=1/2 均被公开入口接受，输出在设备上
  且数值等于 fp32 CPU Golden；入口拒绝合法拼写或注意力数学错误即失败。
- default_equals_explicit：不传 kernel_options、传空 dict `{}`、显式 1/2 三条路径都等于 Golden；
  空 dict 与缺省结果、显式 1/2 与缺省结果、num_stages=1 与 2 的结果两两满足
  `torch.equal`（eager 惰性，逐位一致）；缺省路径处理 kernel_options=None/空 dict 出错或显式键
  改变 eager 数值即失败。
- backward_bwd_prefix：反向用文档通用前缀拼出的 bwd_num_stages=1/2，dQ/dK/dV 等于 CPU Golden；
  入口拒绝 bwd_ 拼写或反向梯度错误即失败。
- combined_with_num_warps：num_stages+num_warps（前向）与 bwd_num_stages+bwd_num_warps（反向）
  是两个独立键、可同时接受且数值等于 Golden；两键不能同时接受、互相覆盖或数值错误即失败。
- typed_dict_instance：按文档 Example Usage 直接传 FlexKernelOptions(num_stages=2) 实例，输出等于
  Golden，实例内容保持 {num_stages: 2}；实例形式被拒绝或被改写即失败。
- caller_dict_not_mutated：前向/反向公开调用后调用方 dict 与快照逐项相等，且不出现 BACKEND、
  PRESCALE_QK、OUTPUT_LOGSUMEXP 等内部默认键；实现原地 setdefault/剥前缀写回即失败。

平台性质（重要，不得把“键被接受”记为 pipeline stages 调度已验证）：
- 目标版本 2.15 文档仅说明 num_stages 是 CUDA kernel 的流水线阶段数，默认由 autotuning 决定；
  未定义 NPU 对应语义。
- eager 数学路径不读取 kernel_options 的取值：torch/_higher_order_ops/flex_attention.py:175-226
  的 _math_attention_inner 接收该参数但未使用（math_attention 仅转发），公开 flex_attention 未编译时
  走未融合分解路径并告警 materializes full scores，因此 num_stages 在 eager 下只影响接受性。
- torch.compile 对照探针（2026-12-02，ASCEND_RT_VISIBLE_DEVICES=2，Ascend910B4，
  torch 2.15.0+cpu / torch_npu 2.15.0.dev20261118；探针
  attempts/torch_nn_attention_flex_attention_FlexKernelOptions_num_stages_r2/probe_compile.py，
  日志 probe_compile.log）：同形状/dtype（1,2,64,32, fp32）分别运行
  （a）无 kernel_options、（b）kernel_options={"num_stages": 1} 前向、
  （c）kernel_options={"bwd_num_stages": 1} 反向的
  torch.compile(flex_attention, fullgraph=True)。三组都在 Inductor scheduler 的
  `_split_iteration_ranges` 阶段抛出同一条
  torch._inductor.exc.InductorError: SympifyError: [2, 64, 32]。
  无 kernel_options 的对照组与带 num_stages/bwd_num_stages 的组异常完全一致，证明该
  SympifyError 与 num_stages 键无因果关系，属本环境 fused 编译路径不可用；探针的失败不写成通过，
  fused 前向/反向的取键与调度效果在本环境不可观察。
- torch_npu 的 fused tiling 由自身 config generator 生成，非 decoding 的 fused 前向/反向随后
  cur_kernel_options.update(cfg) 覆盖 num_stages（torch_npu/_inductor/kernel/flex_attention.py:
  1758-1759、2013-2014、2575-2576、3561-3562，注释 "NPU tiling owns block sizes and launch
  dimensions" / "Generated tiling config is authoritative"）。因此即使编译可用，用户 num_stages
  在非 decoding fused 路径也被 tiling 覆盖，调度效果不可观察。
- decode 路径不受上述覆盖：torch_npu/_inductor/kernel/flex_attention.py:1180-1213 在
  `_create_npu_flex_decoding_kernel` 中用 setdefault("num_stages", num_stages) 提供默认值，
  用户显式传入的 num_stages 会被保留。
- Ascend910B4 不在 torch_npu 文档声明的 fused flex 支持型号内
  （torch_npu/_inductor/docs/feature/flex_attention/overview.md:125-127 仅列 950PR&950DT）。
- 结论：本文件验证键注解契约、eager 接受性、fwd_/bwd_ 前缀接受性、数值等价、TypedDict 实例、
  调用隔离；不宣称 pipeline stages 调度或前缀在 fused kernel 中生效。
- 文档只写通用 fwd_/bwd_ 前缀规则，bwd_num_stages 另见上游 Inductor 反向示例
  （torch/_inductor/kernel/flex/common.py:79-82）。

源码依据：
- 键注解与 autotuning 默认：torch/nn/attention/flex_attention.py:192-194。
- fwd_/bwd_ 前缀通用规则：同文件 :151-152（“can be prefixed with fwd_ or bwd_”）。
- 调用方 dict 先复制、内部默认键 setdefault：同文件 :2138-2141、:2161-2166。
- CUDA inductor 剥前缀：torch/_inductor/kernel/flex/flex_attention.py:462-470（前向 fwd_），
  :1077-1085（反向 bwd_）；bwd_num_stages 上游示例见 torch/_inductor/kernel/flex/common.py:79-82。
- NPU tiling 覆盖：torch_npu/_inductor/kernel/flex_attention.py:1758-1759、2013-2014、
  2575-2576、3561-3562 的 update(cfg)，仅限非 decoding fused fwd/bwd。
- decode 路径保留用户值：同文件 :1180-1213 的 setdefault("num_stages", num_stages)。

注意：非图模式浮点结果以 CPU Golden 为基准，设备输出移至 CPU 后用
     torch.testing.assert_close 比较，容差 rtol=1e-4 / atol=1e-5。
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

KEY = "num_stages"
BWD_KEY = "bwd_num_stages"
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
class TestFlexKernelOptionsNumStages(TestCase):
    """Cases for the documented FlexKernelOptions.num_stages contract."""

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
        return out

    def _run_backward(self, kernel_options):
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        out.backward(self.grad_out_cpu.to(self.device_name))
        return (out.float().cpu(), q.grad.float().cpu(),
                k.grad.float().cpu(), v.grad.float().cpu())

    def _golden_bwd(self):
        return _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu)

    def test_num_stages_key_metadata(self):
        """num_stages is an optional NotRequired[int] key, absent by default."""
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

    def test_num_stages_forward_value_matrix(self):
        """num_stages and its documented fwd_ prefix accept 1/2; output matches Golden.

        Eager execution does not consume the stage count, so this checks the
        public entry's acceptance and forward numerics, not pipeline scheduling.
        """
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        for options in (
                {"num_stages": 1},
                {"num_stages": 2},
                {"fwd_num_stages": 1},
                {"fwd_num_stages": 2},
        ):
            with self.subTest(kernel_options=options):
                # Fails if a documented spelling is rejected or math is wrong.
                out = self._run_forward(dict(options))
                self.assertEqual(self.device_name, out.device.type)
                torch.testing.assert_close(out.float().cpu(), golden, **TOL)

    def test_num_stages_default_equals_explicit(self):
        """Omitting the key, passing {}, and passing it explicitly agree bitwise."""
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        baseline = self._run_forward(None).float().cpu()
        # Fails if kernel_options=None is mishandled or default math is wrong.
        torch.testing.assert_close(baseline, golden, **TOL)
        # An empty dict must take the same public path as kernel_options=None.
        empty = self._run_forward({}).float().cpu()
        torch.testing.assert_close(empty, golden, **TOL)
        self.assertTrue(
            torch.equal(empty, baseline),
            "empty kernel_options must match the default path bitwise")
        explicit_outputs = {}
        for value in (1, 2):
            with self.subTest(num_stages=value):
                explicit = self._run_forward({KEY: value}).float().cpu()
                # Golden check preserves the numerical contract.
                torch.testing.assert_close(explicit, golden, **TOL)
                # Eager ignores the stage count: bitwise-identical to baseline.
                self.assertTrue(
                    torch.equal(explicit, baseline),
                    f"num_stages={value} changed eager output vs default path")
                explicit_outputs[value] = explicit
        # Reject any eager difference between the two stage counts.
        self.assertTrue(
            torch.equal(explicit_outputs[1], explicit_outputs[2]),
            "num_stages=1 and num_stages=2 differ in eager mode")

    def test_num_stages_backward_bwd_prefix(self):
        """bwd_num_stages drives the backward spelling and matches CPU gradients.

        The 2.15 FlexKernelOptions docstring gives only the general fwd_/bwd_
        prefix rule; the upstream Inductor example lists bwd_num_stages
        explicitly. Eager ignores the value, so this checks the bwd_ spelling's
        acceptance and dQ/dK/dV numerics, not pipeline scheduling in a kernel.
        """
        golden_out, gq, gk, gv = self._golden_bwd()
        for value in (1, 2):
            with self.subTest(bwd_num_stages=value):
                # Fails if bwd_ spelling is rejected or gradients are wrong.
                out, qg, kg, vg = self._run_backward({BWD_KEY: value})
                torch.testing.assert_close(out, golden_out, **TOL)
                for grad, expected in ((qg, gq), (kg, gk), (vg, gv)):
                    torch.testing.assert_close(grad, expected, **TOL)

    def test_num_stages_combined_with_num_warps(self):
        """Two independent keys (num_stages, num_warps) are accepted together."""
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        golden_out, gq, gk, gv = self._golden_bwd()
        # Fails if the two independent knobs cannot coexist or change numerics.
        out = self._run_forward({KEY: 2, "num_warps": 4}).float().cpu()
        torch.testing.assert_close(out, golden, **TOL)
        out, qg, kg, vg = self._run_backward({BWD_KEY: 1, "bwd_num_warps": 4})
        torch.testing.assert_close(out, golden_out, **TOL)
        for grad, expected in ((qg, gq), (kg, gk), (vg, gv)):
            torch.testing.assert_close(grad, expected, **TOL)

    def test_num_stages_typed_dict_instance(self):
        """A FlexKernelOptions instance carrying num_stages is accepted directly."""
        kernel_options: FlexKernelOptions = FlexKernelOptions(num_stages=2)
        self.assertEqual({KEY: 2}, dict(kernel_options))
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        # Fails if the documented TypedDict form is rejected or rewritten.
        out = self._run_forward(kernel_options)
        self.assertEqual(self.device_name, out.device.type)
        torch.testing.assert_close(out.float().cpu(), golden, **TOL)
        self.assertEqual({KEY: 2}, dict(kernel_options))

    def test_num_stages_caller_dict_not_mutated(self):
        """Public calls never rewrite the caller's kernel_options dict."""
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        options = {KEY: 2, "num_warps": 4}
        snapshot = dict(options)
        out = self._run_forward(options).float().cpu()
        torch.testing.assert_close(out, golden, **TOL)
        # Fails if the implementation strips prefixes or setdefaults defaults
        # (BACKEND, PRESCALE_QK, OUTPUT_LOGSUMEXP, ...) into the caller dict.
        self.assertEqual(snapshot, options)
        for leaked in ("BACKEND", "PRESCALE_QK", "ROWS_GUARANTEED_SAFE",
                       "OUTPUT_LOGSUMEXP", "BLOCK_M", "BLOCK_N"):
            self.assertNotIn(leaked, options)

        bwd_options = {BWD_KEY: 1}
        bwd_snapshot = dict(bwd_options)
        self._run_backward(bwd_options)
        # Fails if the bwd_ prefix is stripped or defaults are written back.
        self.assertEqual(bwd_snapshot, bwd_options)


if __name__ == "__main__":
    run_tests()
