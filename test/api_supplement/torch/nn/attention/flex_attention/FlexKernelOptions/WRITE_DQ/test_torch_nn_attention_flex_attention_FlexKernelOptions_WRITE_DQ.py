# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.WRITE_DQ 键功能正确性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.WRITE_DQ
API 签名：WRITE_DQ: NotRequired[bool]（TypedDict 可选键，经 kernel_options 传给 flex_attention）

真实消费点（源码依据，eager 不读取该值）：
- 反向模板 torch/_inductor/kernel/flex/templates/flex_backwards.py.jinja:570 在 DQ 迭代循环内
  `if WRITE_DQ:` 执行 subgraph_number=3 的 captured-buffer scatter；
  同文件 :805 `if not WRITE_DQ:` 把同一 scatter（subgraph_number=3）改到 DK/DV 迭代循环执行。
- torch/nn/attention/flex_attention.py:2166 `kernel_options.setdefault("WRITE_DQ", True)`
  注入默认 True；字段注解见同文件 :252，前缀语法说明见 :151-152。
- 未编译的公开 flex_attention 走 eager / 分解路径，不读取 WRITE_DQ 的取值。故本文件验证的是
  键接受性、默认注入传递、captured-buffer 数值兼容；scatter 落在 DQ 还是 DK 迭代未验证。

本环境实测（Ascend910B4，CANN 9.2.0，torch 2.15.0+cpu，torch_npu 2.15.0.dev20261118）：
- source env.sh 后实测 torch.utils._triton.has_triton() 为 True；import triton 得到 3.6.0
  （来自 venv/npu-inductor/packages 的 Ascend 构建）；不存在名为 triton_ascend 的模块。
- torch.compile(flex_attention, fullgraph=True) 前向即失败：
  torch._inductor.exc.InductorError: SympifyError: [2, 64, 32]；反向在编译前向阶段即被阻断，
  未取得 fused 反向结果，因此 fused kernel / scatter 位置不可观察。
- torch_npu 自带 _inductor 集成与 NPU FlexAttention 模板，但本环境 fused 路径被上述
  SympifyError 阻断；torch_npu 源码未单独引用 WRITE_DQ，键由 PyTorch 模板消费，故
  torch_npu 独立 tiling 对 WRITE_DQ 的覆盖本轮无法实测。
- 910B4 型号限制：本机只有 Ascend910B4，fused 路径结论仅代表该型号。

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 键注解 | 可选 bool、非 required 键、非运行时属性 | 已覆盖（key_metadata） |
| 默认传递 | 省略键后下游 hop 副本 WRITE_DQ is True | 已覆盖（default_reaches_hop） |
| 显式与前缀 | WRITE_DQ=False、bwd_WRITE_DQ=False 原样到 hop，调用方 dict 不变 | 已覆盖（explicit_and_bwd_prefix_reach_hop） |
| captured-buffer | True/False/省略三态 q/k/v/bias 梯度对 CPU Golden 且互相一致 | 已覆盖（captured_buffer_true_false） |
| 组合键 | 上述场景叠加 PRESCALE_QK=True 的数值兼容 | 已覆盖（combined_with_prescale_qk_captured_buffer） |
| 键共存 | WRITE_DQ=False 与 bwd_WRITE_DQ=True 同时传入的接受性与数值 | 已覆盖（bare_vs_bwd_key_priority） |
| scatter 位置 | DQ/DK 迭代中的 scatter 归属 | 未覆盖：fused 路径不可用，eager 不消费 |
| 异常传参 | WRITE_DQ 自身无稳定异常契约 | 未覆盖（不构造无关键的冲突用例） |
| 混合设备 | q/k/v 必须同设备，无合法混合输入 | 未覆盖 |

未覆盖项及原因：
- scatter 位置未验证：fused 前向即抛 InductorError SympifyError，反向未开始；eager 不读该值。
  不得把“字典接受”写成 scatter 生效。
- fused 前向/反向未取得成功结果：编译前向抛上述异常，反向未开始。
- 异常传参：上游未规定 WRITE_DQ 的稳定异常输入，故不构造与 WRITE_DQ 无关的 BACKEND 冲突用例。
- 混合设备：flex_attention 要求 q/k/v/block_mask 位于同一设备，无合法 CPU/NPU 混合场景。

注意：本文件为框架类 B 类（硬件感知）用例。captured-buffer 数值以 CPU Golden 对照，
     使用设备无关的 torch.testing.assert_close；PRESCALE_QK 允许浮点顺序差异，容差见常量。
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
        _npu_available = torch.npu.is_available()
    except (ImportError, AttributeError):
        _npu_available = False
    if _npu_available:
        DEVICE_NAME = 'npu'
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

# CPU Golden vs device: observed max abs diff is about 1.6e-6 on 910B4.
# PRESCALE_QK may change the floating-point order in fused kernels, so allow
# a small relative/absolute margin rather than requiring bitwise equality.
ATOL = 1e-5
RTOL = 1e-4
OMITTED = object()


def _golden_attention(query, key, value, bias, grad_out):
    """Manual CPU autograd graph; returns output and all gradients as Golden."""
    q = query.clone().requires_grad_(True)
    k = key.clone().requires_grad_(True)
    v = value.clone().requires_grad_(True)
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    if bias is not None:
        b = bias.clone().requires_grad_(True)
        scores = scores + b
    else:
        b = None
    out = torch.matmul(torch.softmax(scores, dim=-1), v.float())
    out.backward(grad_out.float())
    bias_grad = b.grad if b is not None else None
    return out.detach(), q.grad, k.grad, v.grad, bias_grad


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFlexKernelOptionsWriteDq(TestCase):
    """Cases for the documented FlexKernelOptions.WRITE_DQ contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        torch.manual_seed(0)
        self.q_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.k_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.v_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.bias_cpu = torch.randn(1, 2, 64, 64, dtype=torch.float32)
        self.grad_out_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)

    def _device_inputs(self, requires_grad=False):
        q = self.q_cpu.to(self.device_name).requires_grad_(requires_grad)
        k = self.k_cpu.to(self.device_name).requires_grad_(requires_grad)
        v = self.v_cpu.to(self.device_name).requires_grad_(requires_grad)
        return q, k, v

    def _forward_on_device(self, kernel_options):
        q, k, v = self._device_inputs()
        return flex_attention(q, k, v, kernel_options=kernel_options).float().cpu()

    def _hop_spy_forward(self, caller_options):
        """Spy on the module-level flex_attention_hop and record its dict copy.

        The public entry is still flex_attention(); the spy wraps the HOP symbol
        it calls so the downstream kernel_options copy can be inspected. The
        recorded dict is a copy, then the original HOP is invoked for real.
        """
        original_hop = flex_attention_module.flex_attention_hop
        records = []

        def spy(*args, **kwargs):
            downstream = args[6] if len(args) > 6 else kwargs.get("kernel_options")
            records.append({"obj": downstream, "copy": dict(downstream)})
            return original_hop(*args, **kwargs)

        # Drop any traced graph so this spy is observed on every scenario.
        torch._dynamo.reset()
        flex_attention_module.flex_attention_hop = spy
        try:
            out = self._forward_on_device(caller_options)
        finally:
            flex_attention_module.flex_attention_hop = original_hop
        self.assertEqual(1, len(records),
                         "flex_attention_hop must be observed exactly once")
        return records[0], out

    def _captured_buffer_backward(self, kernel_options):
        """Run forward+backward with a captured bias buffer; return CPU tensors."""
        bias = self.bias_cpu.to(self.device_name).requires_grad_(True)
        q, k, v = self._device_inputs(requires_grad=True)

        def score_mod(score, b, h, m, n):
            return score + bias[b, h, m, n]

        out = flex_attention(q, k, v, score_mod, kernel_options=dict(kernel_options))
        out.backward(self.grad_out_cpu.to(self.device_name))
        return (
            out.detach().float().cpu(),
            q.grad.float().cpu(),
            k.grad.float().cpu(),
            v.grad.float().cpu(),
            bias.grad.float().cpu(),
        )

    def _plain_backward(self, kernel_options):
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=dict(kernel_options))
        out.backward(self.grad_out_cpu.to(self.device_name))
        return (
            out.detach().float().cpu(),
            q.grad.float().cpu(),
            k.grad.float().cpu(),
            v.grad.float().cpu(),
        )

    def _assert_matches_golden(self, got, golden, label):
        names = ("out", "dq", "dk", "dv", "dbias")
        for name, actual, expected in zip(names, got, golden):
            if expected is None:
                continue
            with self.subTest(case=label, tensor=name):
                torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)

    def test_write_dq_key_metadata(self):
        """WRITE_DQ is an optional bool TypedDict key, not a runtime attribute."""
        self.assertIn("WRITE_DQ", FlexKernelOptions.__annotations__)
        self.assertIn("WRITE_DQ", FlexKernelOptions.__optional_keys__)
        self.assertNotIn("WRITE_DQ", FlexKernelOptions.__required_keys__)
        self.assertIs(bool, typing.get_type_hints(FlexKernelOptions)["WRITE_DQ"])
        # TypedDict keys are type metadata; the class exposes no WRITE_DQ attribute.
        self.assertFalse(hasattr(FlexKernelOptions, "WRITE_DQ"))
        # Constructing an instance accepts the optional key without a required-key error.
        self.assertEqual({"WRITE_DQ": False}, dict(FlexKernelOptions(WRITE_DQ=False)))

    def test_write_dq_default_reaches_hop(self):
        """Omitting the key still delivers WRITE_DQ=True to the downstream hop copy.

        Falsifier: deleting the setdefault("WRITE_DQ", True) injection makes the
        key absent (or not True) in the dict the hop receives.
        """
        record, out = self._hop_spy_forward(None)
        downstream = record["copy"]
        self.assertIn("WRITE_DQ", downstream,
                      "default WRITE_DQ was not injected before the hop")
        self.assertIs(True, downstream["WRITE_DQ"])
        # The hop receives a fresh copy, not a caller-owned object.
        self.assertIsNotNone(record["obj"])
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu, None,
                                   self.grad_out_cpu)[0]
        torch.testing.assert_close(out, golden, rtol=RTOL, atol=ATOL)

    def test_write_dq_explicit_and_bwd_prefix_reach_hop(self):
        """Explicit WRITE_DQ=False and bwd_WRITE_DQ=False reach the hop unchanged.

        ``bwd_`` is the generic prefix grammar documented on FlexKernelOptions
        (flex_attention.py:151-152), not a spelling required by the WRITE_DQ
        docstring. The eager path forwards it but does not consume its value.
        """
        explicit = {"WRITE_DQ": False}
        record, out = self._hop_spy_forward(explicit)
        self.assertEqual({"WRITE_DQ": False}, explicit, "caller dict was mutated")
        self.assertIs(False, record["copy"]["WRITE_DQ"])
        self.assertIsNot(record["obj"], explicit, "hop must receive a dict copy")

        prefixed = {"bwd_WRITE_DQ": False}
        record_bwd, out_bwd = self._hop_spy_forward(prefixed)
        self.assertEqual({"bwd_WRITE_DQ": False}, prefixed, "caller dict was mutated")
        self.assertIn("bwd_WRITE_DQ", record_bwd["copy"])
        self.assertIs(False, record_bwd["copy"]["bwd_WRITE_DQ"])
        self.assertIsNot(record_bwd["obj"], prefixed, "hop must receive a dict copy")
        # A prefixed key alone does not stand in for the bare key: the bare default
        # is still injected, which is why "bwd_WRITE_DQ only" is not the documented
        # spelling for this shared key.
        self.assertIs(True, record_bwd["copy"]["WRITE_DQ"])

        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu, None,
                                   self.grad_out_cpu)[0]
        torch.testing.assert_close(out, golden, rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(out_bwd, golden, rtol=RTOL, atol=ATOL)

    def test_write_dq_captured_buffer_true_false(self):
        """True/False/omitted give equal captured-buffer gradients against CPU Golden.

        Eager does not consume WRITE_DQ, so this checks the captured-buffer
        numerical path and compatibility of the three settings; it does not
        verify where the scatter is placed in the fused DQ/DK loops.
        """
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu,
                                   self.bias_cpu, self.grad_out_cpu)
        cases = (("omitted", OMITTED),
                 ("true", True),
                 ("false", False))
        results = {}
        for label, flag in cases:
            options = {} if flag is OMITTED else {"WRITE_DQ": flag}
            with self.subTest(flag=label):
                results[label] = self._captured_buffer_backward(options)
                self._assert_matches_golden(results[label], golden, label)

        # All three settings must agree with each other on q/k/v/bias gradients.
        labels = [label for label, _ in cases]
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                names = ("out", "dq", "dk", "dv", "dbias")
                for name, left, right in zip(
                        names, results[labels[i]], results[labels[j]]):
                    with self.subTest(pair=(labels[i], labels[j]), tensor=name):
                        torch.testing.assert_close(left, right, rtol=RTOL, atol=ATOL)

    def test_write_dq_combined_with_prescale_qk_captured_buffer(self):
        """PRESCALE_QK=True plus WRITE_DQ True/False keeps captured-buffer numerics.

        PRESCALE_QK may change floating-point evaluation order in fused kernels,
        so ATOL/RTOL allow a small margin; the values still track the CPU Golden.
        """
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu,
                                   self.bias_cpu, self.grad_out_cpu)
        results = {}
        for flag in (True, False):
            options = {"WRITE_DQ": flag, "PRESCALE_QK": True}
            with self.subTest(write_dq=flag):
                results[flag] = self._captured_buffer_backward(options)
                self._assert_matches_golden(results[flag], golden, "prescale_%s" % flag)

        names = ("out", "dq", "dk", "dv", "dbias")
        for name, left, right in zip(names, results[True], results[False]):
            with self.subTest(tensor=name, comparison="true_vs_false"):
                torch.testing.assert_close(left, right, rtol=RTOL, atol=ATOL)

    def test_write_dq_bare_vs_bwd_key_priority(self):
        """WRITE_DQ=False and bwd_WRITE_DQ=True coexist and keep correct numerics.

        In eager both values are only forwarded, so no priority is observable.
        In the fused backward kernel the bwd_ prefixed value overrides the bare
        one: torch/_inductor/kernel/flex/flex_attention.py:1080-1085 pops each
        bwd_ key and writes it back as the bare key. Covered here: acceptance
        of the combination and numerical correctness, not fused precedence.
        """
        caller = {"WRITE_DQ": False, "bwd_WRITE_DQ": True}
        record, out = self._hop_spy_forward(caller)
        self.assertEqual({"WRITE_DQ": False, "bwd_WRITE_DQ": True}, caller,
                         "caller dict was mutated")
        self.assertIs(False, record["copy"]["WRITE_DQ"])
        self.assertIs(True, record["copy"]["bwd_WRITE_DQ"])

        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu, None,
                                   self.grad_out_cpu)
        result = self._plain_backward(caller)
        self.assertEqual({"WRITE_DQ": False, "bwd_WRITE_DQ": True}, caller,
                         "caller dict was mutated during backward")
        self._assert_matches_golden(result, golden, "bare_plus_bwd")
        torch.testing.assert_close(out, golden[0], rtol=RTOL, atol=ATOL)


if __name__ == "__main__":
    run_tests()
