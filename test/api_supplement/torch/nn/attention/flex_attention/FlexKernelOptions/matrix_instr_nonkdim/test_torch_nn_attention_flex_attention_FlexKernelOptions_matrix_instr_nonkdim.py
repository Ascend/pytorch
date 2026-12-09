# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.matrix_instr_nonkdim
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.matrix_instr_nonkdim
API 签名：matrix_instr_nonkdim: NotRequired[int]；FlexKernelOptions(TypedDict, total=False)
          的可选键注解，经 kernel_options 传入 flex_attention，不是运行时类属性

平台性质（不得把“键被接受”记为 ROCm kernel 行为已验证）：
- 目标版本 2.15 文档把该键标注为 ROCm-specific（matrix instruction non-K dimension）。
- NPU eager 不读取该键取值：公开 flex_attention 未编译时走未融合分解路径，并告警
  “flex_attention called without torch.compile() - ... materializes the full scores
  matrix”；eager 的 _math_attention_inner 接收 kernel_options 参数但未使用。
- NPU fused flex lowering 未按名处理 matrix_instr_nonkdim，但也没有过滤它：
  torch_npu/_inductor/kernel/flex_attention.py:1197-1204、:1750-1756、:2005-2011
  复制 kernel_options、剥掉 fwd_ 前缀并丢弃 bwd_ 前缀，随后以 **cur_kernel_options
  传入 flex_decoding_template/flex_attention_template 的 maybe_append_choice
  （同文件 :1235、:1788、:2052）。NPU 模板的通用读点会读到该键：
  torch_npu/_inductor/select_algorithm.py:822-824
  （matrix_instr_nonkdim=kwargs.get("matrix_instr_nonkdim", 0)）与 :1231-1239
  （meta -> triton_meta["matrix_instr_nonkdim"]），最终进入 NPUTritonTemplate.generate。
  该路径的运行时效果本轮未验证，不能写成“全仓无消费点”。
- 本环境 torch.compile(flex_attention, fullgraph=True) 实测失败：
  torch._inductor.exc.InductorError: SympifyError: SympifyError: [2, 64, 32]；
  设备 Ascend910B4 不在
  torch_npu/_inductor/docs/feature/flex_attention/overview.md 声明的 fused flex 支持型号
  内（仅 950PR&950DT），fused 路径不可观察（证据见本次尝试目录 probes/ 与 UT_REPORT.md）。
- 故本文件只验证：键注解契约、eager 接受性、缺省与显式数值等价、反向 dQ/dK/dV 数值、
  fwd_/bwd_ 拼写与 kpack 组合的接受性、调用方 dict 不被改写；不宣称 ROCm kernel 行为、
  枚举/边界/组合语义或调度效果已验证。

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况（对应 test 方法） |
|----------|------|------------------------------|
| 空/非空 | 键缺省 vs 显式传 32 与 1 | 已覆盖（default_vs_explicit_zero_tolerance） |
| int 接受性采样 | 文档未列枚举或边界；仅采样 32 与 1，只证明被接受 | 仅接受性采样（forward_sample_and_positive_control、acceptance_only） |
| 参数类型 | NotRequired[int]、可选键、非 required、非类属性 | 已覆盖（key_metadata） |
| 传参与不传参 | 裸键 dict、fwd_/bwd_ 前缀、FlexKernelOptions 实例 | 已覆盖（forward_sample、backward、acceptance_only） |
| 等价类 | 缺省 vs 显式 32/1 位级一致（rtol=0, atol=0） | 已覆盖（default_vs_explicit_zero_tolerance） |
| 正常传参场景 | 前向输出 / 反向 dQ,dK,dV 对照 CPU fp32 Golden | 已覆盖（forward_sample、backward、acceptance_only） |
| 处理证据（positive control） | 同一 dict 加 BACKEND="INVALID" 抛 ValueError | 已覆盖（forward_sample_and_positive_control） |
| 组合语义 | 与 kpack 同时传入只验证被接受且数值对 Golden | 仅接受性（acceptance_only） |
| 调用方状态 | 公开调用不改写调用方 dict | 已覆盖（backward_and_caller_dict） |
| 异常传参场景 | matrix_instr_nonkdim 本身无拒绝契约 | 未覆盖（见下） |
| 混合设备类型 | 无合法的混合设备输入契约 | 不适用（见下） |

各用例的独立验证点与可证伪性：
- key_metadata：键存在、NotRequired[int]、可选、非 required、非类属性，空 options 不含
  隐式键；实现删除注解/改为必填/改为非 int 注解即失败。
- forward_sample_and_positive_control：int 样本 32 前向对 CPU fp32 Golden；同一 dict 追加
  BACKEND="INVALID" 后公开入口抛 ValueError（torch/nn/attention/flex_attention.py:2153-2159），
  证明 kernel_options 确实被处理而非被整体丢弃；样本被拒、数值错误或入口丢弃 options 即失败。
- default_vs_explicit_zero_tolerance：缺省路径与显式 32/1 位级一致（rtol=0, atol=0）且都
  对 Golden；缺省处理 None 出错、eager 解释该键或默认路径数值不同即失败。
- backward_and_caller_dict：按文档反向拼写 bwd_matrix_instr_nonkdim=32，dQ/dK/dV 对 CPU
  fp32 Golden；公开入口返回后调用方 dict 与快照相等且未被注入 BACKEND/PRESCALE_QK 等默认键；
  bwd_ 拼写被拒、梯度错误或实现原地 setdefault/剥前缀即失败。
- acceptance_only：fwd_/bwd_ 拼写与 kpack 组合只声明“被接受且数值对 Golden”，不声明枚举、
  前缀路由或组合语义已覆盖；合法拼写/实例形式被拒或数值改变即失败。

未覆盖项及原因：
- 异常传参：matrix_instr_nonkdim 是 ROCm-only 调参键，目标版本 eager 与 NPU fused 路径都不
  校验其取值，因此没有该键自身的拒绝契约。本文件只用同一 dict 追加 BACKEND="INVALID" 作为
  “kernel_options 被处理”的 positive control，不把它当作该键的异常语义。
- 混合设备：不存在合法的 CPU/NPU 混合输入契约。NPU 导入时把 _validate_device 打过补丁
  （torch_npu/utils/patch_flexattention.py:112-136；torch_npu/_inductor/kernel/
  flex_attention.py:1312 为空实现），所以本项不以“源码会拒绝混合设备”为依据，也不构造
  混合设备输入。上游 _validate_device 的 cuda/cpu/mps 白名单
  （torch/nn/attention/flex_attention.py:2229-2252）不是本项的可测契约。
- kernel 级效果：本环境 torch.compile 失败（Ascend910B4），fused 路径不可观察；这是平台
  限制，不是通过，也不代表 ROCm kernel 行为已验证。

源码依据：
- 键注解：torch/nn/attention/flex_attention.py:282-283。
- fwd_/bwd_ 前缀通用规则：同文件 :151-152（“can be prefixed with fwd_ or bwd_”）。
- 调用方 dict 先复制、内部默认键 setdefault：同文件 :2130-2141、:2153-2166。
- BACKEND 取值校验：同文件 :2153-2159。
- NPU fused lowering 透传/通用读点：见上文 torch_npu 文件与行号。

注意：eager 分解路径仍在设备上完成全部计算，故以 CPU fp32 结果为 Golden，
      NPU 输出移至 CPU 后使用 torch.testing.assert_close 对照；接受性本身不作为唯一断言。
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

KEY = "matrix_instr_nonkdim"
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
class TestFlexKernelOptionsMatrixInstrNonkdim(TestCase):
    """Cases for the documented FlexKernelOptions.matrix_instr_nonkdim contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        torch.manual_seed(0)
        self.q_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.k_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.v_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.grad_out_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)

    def _device_inputs(self, requires_grad=False):
        q = self.q_cpu.to(self.device_name).requires_grad_(requires_grad)
        k = self.k_cpu.to(self.device_name).requires_grad_(requires_grad)
        v = self.v_cpu.to(self.device_name).requires_grad_(requires_grad)
        return q, k, v

    def _forward(self, kernel_options):
        q, k, v = self._device_inputs()
        return flex_attention(q, k, v, kernel_options=kernel_options)

    def _backward(self, kernel_options):
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        out.backward(self.grad_out_cpu.to(self.device_name))
        return (out.float().cpu(), q.grad.float().cpu(),
                k.grad.float().cpu(), v.grad.float().cpu())

    def _golden_bwd(self):
        return _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu)

    def test_matrix_instr_nonkdim_key_metadata(self):
        """The key is an optional NotRequired[int] entry, absent by default.

        Fails if the key is dropped, made required, or annotated with a
        non-int type.
        """
        self.assertFalse(FlexKernelOptions.__total__)
        self.assertIn(KEY, FlexKernelOptions.__annotations__)
        self.assertIn(KEY, FlexKernelOptions.__optional_keys__)
        self.assertNotIn(KEY, FlexKernelOptions.__required_keys__)
        hints = typing.get_type_hints(FlexKernelOptions, include_extras=True)
        self.assertIs(typing.NotRequired, typing.get_origin(hints[KEY]))
        self.assertEqual((int,), typing.get_args(hints[KEY]))
        # Omission is the documented default: no value is injected.
        self.assertEqual({}, FlexKernelOptions())
        # TypedDict keys are type metadata, not runtime class attributes.
        self.assertFalse(hasattr(FlexKernelOptions, KEY))

    def test_matrix_instr_nonkdim_forward_sample_and_positive_control(self):
        """One int sample matches Golden; a poisoned sibling proves processing.

        The sample 32 must be accepted and reproduce the reference attention.
        The same dict plus BACKEND="INVALID" must raise ValueError from
        _apply_kernel_options, proving kernel_options is actually processed
        rather than dropped wholesale. Fails if the sample is rejected, the
        numerics are wrong, or the entry ignores kernel_options entirely.
        """
        options = {KEY: 32}
        out = self._forward(dict(options))
        # Fails if the documented int sample is rejected or math is wrong.
        self.assertEqual(self.device_name, out.device.type)
        torch.testing.assert_close(out.float().cpu(), self.golden, **TOL)

        poisoned = dict(options)
        poisoned["BACKEND"] = "INVALID"
        # Fails if kernel_options is dropped before validation.
        with self.assertRaisesRegex(ValueError, "Invalid BACKEND"):
            self._forward(poisoned)

    def test_matrix_instr_nonkdim_default_vs_explicit_zero_tolerance(self):
        """Default vs explicit 32/1 are bit-identical; eager does not consume it.

        Eager has no fused kernel and its _math_attention_inner does not read
        matrix_instr_nonkdim, so an explicit value must not change any bit.
        Fails if eager interprets the key, the default path mishandles None,
        or the explicit path diverges from the default path.
        """
        default_out = flex_attention(*self._device_inputs()).float().cpu()
        torch.testing.assert_close(default_out, self.golden, **TOL)
        for value in (32, 1):
            with self.subTest(matrix_instr_nonkdim=value):
                out = self._forward({KEY: value}).float().cpu()
                torch.testing.assert_close(out, self.golden, **TOL)
                torch.testing.assert_close(out, default_out, rtol=0, atol=0)

    def test_matrix_instr_nonkdim_backward_and_caller_dict(self):
        """bwd_ spelling drives backward; dQ/dK/dV match Golden; dict unchanged.

        The documented reverse spelling is bwd_<KEY>; eager does not consume the
        value, so this checks acceptance plus gradient numerics, not scheduling.
        The public entry must not rewrite the caller-owned dict. Fails if the
        bwd_ spelling is rejected, gradients are wrong, or defaults/prefix
        rewriting leak back into the caller dict.
        """
        golden_out, gq, gk, gv = self._golden_bwd()
        options = {"bwd_" + KEY: 32}
        snapshot = dict(options)
        out, qg, kg, vg = self._backward(options)
        torch.testing.assert_close(out, golden_out, **TOL)
        for grad, expected in ((qg, gq), (kg, gk), (vg, gv)):
            torch.testing.assert_close(grad, expected, **TOL)
        self.assertEqual(snapshot, options)
        for leaked in ("BACKEND", "PRESCALE_QK", "ROWS_GUARANTEED_SAFE",
                       "BLOCKS_ARE_CONTIGUOUS", "OUTPUT_LOGSUMEXP",
                       "BLOCK_M", "BLOCK_N"):
            self.assertNotIn(leaked, options)

    def test_matrix_instr_nonkdim_acceptance_only(self):
        """fwd_/bwd_ spellings and a kpack combination are accepted only.

        Eager does not consume the value, so this method claims acceptance and
        Golden numerics only. It does not claim that enum values, prefix
        routing, or kpack combination semantics are covered. Fails if a
        documented spelling or the legal kpack/instance combination is
        rejected or perturbs the numerics.
        """
        fwd_out = self._forward({"fwd_" + KEY: 32}).float().cpu()
        torch.testing.assert_close(fwd_out, self.golden, **TOL)

        golden_out, gq, gk, gv = self._golden_bwd()
        out, qg, kg, vg = self._backward({"bwd_" + KEY: 1})
        torch.testing.assert_close(out, golden_out, **TOL)
        for grad, expected in ((qg, gq), (kg, gk), (vg, gv)):
            torch.testing.assert_close(grad, expected, **TOL)

        combined = FlexKernelOptions(**{KEY: 32, "kpack": 2})
        self.assertEqual({KEY: 32, "kpack": 2}, dict(combined))
        combined_out = self._forward(combined).float().cpu()
        torch.testing.assert_close(combined_out, self.golden, **TOL)


if __name__ == "__main__":
    run_tests()
