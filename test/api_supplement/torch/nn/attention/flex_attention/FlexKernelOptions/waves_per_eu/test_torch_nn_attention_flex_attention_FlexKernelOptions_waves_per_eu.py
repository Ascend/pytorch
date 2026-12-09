# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.waves_per_eu 键功能正确性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.waves_per_eu
API 签名：waves_per_eu: NotRequired[int]；TypedDict 的 NotRequired 键注解，经 kernel_options 传入 flex_attention

平台性质（重要，不得把“键被接受”记为 ROCm kernel 行为已验证）：
- 目标版本 2.15 文档把该键明确标为 ROCm-specific：``waves_per_eu: int# ROCm-specific waves per execution unit``。
- 上游实际值域见 torch/_inductor/heuristics/template/triton.py：ROCmGemmConfig.waves_per_eu 默认 0（第 352 行），
  ROCm autotune 搜索取值 [0, 2]（第 1764 行）；本文件 subTest 采用 0/2，1 仅为额外采样，不表示上游枚举。
- 上游 torch_npu flex 代码没有按名读取 waves_per_eu 的读取点；但 torch_npu/_inductor/kernel/flex_attention.py
  以 **cur_kernel_options 把用户键值送入 NPU 模板 meta（第 1195-1235、1750-1788、2052 行），
  torch_npu/_inductor/select_algorithm.py 再把 meta 中的 waves_per_eu/kpack/matrix_instr_nonkdim 写入
  triton_meta（第 518、523、1232-1237 行）。通用模板是否最终消费该值尚未验证，故不得声称“绝对无消费点”。
- 本环境不编译时公开 flex_attention 走未融合路径并警告 "flex_attention called without torch.compile()"
  （torch/nn/attention/flex_attention.py:2621）；该 eager 路径的输出不随该键变化。
- 本环境 torch.compile(flex_attention, fullgraph=True) 实测失败：
  torch._inductor.exc.InductorError: SympifyError: [2, 64, 32]；设备为 Ascend910B4，fused 路径
  不可用，因此 ROCm kernel 级调度/数值效果不可观察（证据见尝试目录 probes/probe_compile.log）。
- 故本文件只验证：注解契约、eager 接受性、_apply_kernel_options 的键携带契约、缺省与显式数值等价、
  fwd_/bwd_ 前缀与 kpack 组合的接受性、调用方 dict 不被改写，以及反向数值正确性。
  不声称 ROCm kernel 行为，也不声称 fwd_/bwd_ 前缀路由已经验证。

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 空/非空 | 键缺省 vs 显式传入 | 已覆盖（forward_values_zero_tolerance） |
| 枚举选项 | 上游值域 0/2，另采样 1；只断言数值接受性 | 已覆盖（forward_values_zero_tolerance，仅接受性） |
| 参数类型 | 注解类型 int | 已覆盖（key_metadata） |
| 传参与不传参 | dict/None 经 _apply_kernel_options；fwd_/bwd_ 前缀；kpack 组合 | 已覆盖（options_carried、acceptance_only） |
| 等价类/边界值 | 缺省与显式 bit-identical；调用方 dict 不变 | 已覆盖（forward_values_zero_tolerance、options_carried） |
| 正常传参场景 | 前向/反向对照 CPU Golden | 已覆盖（forward_values_zero_tolerance、backward_and_caller_dict） |
| 异常传参场景 | 非法 BACKEND 抛 ValueError 作阳性对照；该键本身无拒绝契约 | 已覆盖（acceptance_only 阳性对照）/ 未覆盖（键值校验） |
| 混合设备类型 | q/k/v 必须同设备，无合法 CPU/NPU 混合输入 | 未覆盖（无合法场景） |
| 调用方状态 | 传入 dict 不被改写 | 已覆盖（options_carried、backward_and_caller_dict） |

未覆盖项及原因：
- ROCm kernel 级效果：本环境 Ascend910B4 上 torch.compile(flex_attention) 失败，fused 路径不可观察，不声称已验证。
- fwd_/bwd_ 前缀路由：eager 路径只接受映射，不按前缀路由；表中登记为仅接受性。
- waves_per_eu 取值校验：上游没有针对该键的公开拒绝契约。
- 混合设备：flex_attention 要求 q/k/v 同设备，不存在合法的 CPU/NPU 混合输入。

注意：eager 分解路径仍在设备上完成全部计算，故以 CPU fp32 结果为 Golden，
      NPU 输出移至 CPU 后使用 torch.testing.assert_close 对照；接受性本身不作为唯一断言。
      “输出不变”只证明输出未被改变，不证明该键未被任何 kernel 消费。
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
    _apply_kernel_options,
    flex_attention,
)


def _golden_attention(query, key, value, mask=None):
    """Reference attention computed with fp32 math (device-independent)."""
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), value.float())


def _golden_backward(query, key, value, grad_out):
    """Reference gradients from a manual CPU autograd graph."""
    q = query.clone().requires_grad_(True)
    k = key.clone().requires_grad_(True)
    v = value.clone().requires_grad_(True)
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    out = torch.matmul(torch.softmax(scores, dim=-1), v.float())
    out.backward(grad_out.float())
    return q.grad, k.grad, v.grad


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFlexKernelOptionsWavesPerEu(TestCase):
    """Cases for the documented FlexKernelOptions.waves_per_eu contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        torch.manual_seed(0)
        self.q_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.k_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.v_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)

    def _q(self):
        return self.q_cpu.to(self.device_name)

    def _k(self):
        return self.k_cpu.to(self.device_name)

    def _v(self):
        return self.v_cpu.to(self.device_name)

    def _device_inputs(self, requires_grad=False):
        q = self.q_cpu.to(self.device_name).requires_grad_(requires_grad)
        k = self.k_cpu.to(self.device_name).requires_grad_(requires_grad)
        v = self.v_cpu.to(self.device_name).requires_grad_(requires_grad)
        return q, k, v

    def test_waves_per_eu_key_metadata(self):
        """waves_per_eu is an optional int TypedDict key, not a required runtime attribute."""
        self.assertIs(False, FlexKernelOptions.__total__)
        self.assertIn("waves_per_eu", FlexKernelOptions.__annotations__)
        self.assertIn("waves_per_eu", FlexKernelOptions.__optional_keys__)
        self.assertNotIn("waves_per_eu", FlexKernelOptions.__required_keys__)
        hints = typing.get_type_hints(FlexKernelOptions)
        self.assertIs(int, hints["waves_per_eu"])
        # The documented construction form produces a plain dict entry.
        self.assertEqual({"waves_per_eu": 2}, dict(FlexKernelOptions(waves_per_eu=2)))

    def test_waves_per_eu_options_carried(self):
        """Helper regression: _apply_kernel_options carries the keys without rewriting them.

        This helper is the only entry-layer point that touches the key: it copies
        the caller mapping, keeps waves_per_eu/kpack untouched, and adds internal
        defaults. An implementation that dropped or defaulted over the key, or
        mutated the caller dict, fails here. CPU tensors suffice and this says
        nothing about kernel consumption.
        """
        q = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        k = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        v = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        caller_opts = {"waves_per_eu": 2, "kpack": 2}
        snapshot = dict(caller_opts)

        carried = _apply_kernel_options(q, k, v, False, caller_opts)

        self.assertEqual(2, carried["waves_per_eu"])
        self.assertEqual(2, carried["kpack"])
        # Internal defaults are added alongside, not instead of, the user keys.
        self.assertEqual("AUTO", carried["BACKEND"])
        self.assertEqual(snapshot, caller_opts)

        absent = _apply_kernel_options(q, k, v, False, None)
        self.assertNotIn("waves_per_eu", absent)
        self.assertNotIn("kpack", absent)

    def test_waves_per_eu_forward_values_zero_tolerance(self):
        """Accepted values leave the forward output bit-identical to the default.

        Sub-tests use the upstream values 0/2 (triton.py:352,1764); 1 is only an
        extra sample. Output equality proves the eager result is unchanged; it
        does not prove that no kernel consumes the value (the fused ROCm path is
        unavailable here). A wrong scale/softmax path would fail the Golden check.
        """
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        default_out = flex_attention(self._q(), self._k(), self._v())
        torch.testing.assert_close(default_out.float().cpu(), golden)
        for waves_per_eu in (0, 2, 1):
            with self.subTest(waves_per_eu=waves_per_eu):
                explicit_out = flex_attention(
                    self._q(), self._k(), self._v(),
                    kernel_options={"waves_per_eu": waves_per_eu})
                self.assertEqual(self.device_name, explicit_out.device.type)
                torch.testing.assert_close(explicit_out.float().cpu(), golden)
                torch.testing.assert_close(
                    explicit_out.float().cpu(), default_out.float().cpu(),
                    rtol=0, atol=0)

    def test_waves_per_eu_backward_and_caller_dict(self):
        """Backward under the bwd_ key matches the reference gradients.

        The documented backward spelling is bwd_waves_per_eu. A wrong gradient
        path fails the dQ/dK/dV Golden comparison; an options mapping that
        rewrote the caller dict fails the snapshot checks before and after
        backward.
        """
        q, k, v = self._device_inputs(requires_grad=True)
        grad_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        caller_opts = {"bwd_waves_per_eu": 2, "kpack": 2}
        snapshot = dict(caller_opts)

        out = flex_attention(q, k, v, kernel_options=caller_opts)
        self.assertEqual(snapshot, caller_opts)
        out.backward(grad_cpu.to(self.device_name))
        self.assertEqual(snapshot, caller_opts)

        expected = _golden_backward(self.q_cpu, self.k_cpu, self.v_cpu, grad_cpu)
        for name, actual, golden in zip(
                ("dq", "dk", "dv"), (q.grad, k.grad, v.grad), expected):
            with self.subTest(grad=name):
                self.assertIsNotNone(actual)
                torch.testing.assert_close(actual.float().cpu(), golden)

    def test_waves_per_eu_acceptance_only(self):
        """fwd_/bwd_ spellings and kpack combinations are accepted, not routed.

        The eager path accepts these mappings and returns the Golden result; the
        coverage table records them as acceptance-only, not verified kernel
        routing. The invalid BACKEND case proves the options mapping is really
        processed (ValueError), so these acceptances are not vacuous.
        """
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        variants = (
            {"fwd_waves_per_eu": 2},
            {"bwd_waves_per_eu": 2},
            {"fwd_waves_per_eu": 0, "bwd_waves_per_eu": 2, "kpack": 2},
        )
        for kernel_options in variants:
            with self.subTest(kernel_options=kernel_options):
                out = flex_attention(
                    self._q(), self._k(), self._v(),
                    kernel_options=kernel_options)
                torch.testing.assert_close(out.float().cpu(), golden)

        with self.assertRaisesRegex(ValueError, "Invalid BACKEND"):
            flex_attention(
                self._q(), self._k(), self._v(),
                kernel_options={"BACKEND": "INVALID"})


if __name__ == "__main__":
    run_tests()
