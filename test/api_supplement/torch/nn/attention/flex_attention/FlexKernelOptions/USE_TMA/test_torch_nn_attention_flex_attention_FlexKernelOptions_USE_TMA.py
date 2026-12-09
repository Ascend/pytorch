# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.USE_TMA 键的契约与公开入口行为
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.USE_TMA
API 签名：USE_TMA: NotRequired[bool]；TypedDict 可选键，经 kernel_options 传给 flex_attention

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 空/非空 | 键缺省 vs 显式 True/False | 已覆盖（key_metadata 的 HOP 捕获） |
| 枚举选项 | True 与 False | 已覆盖（options_reach_hop、prefix_and_combined） |
| 参数类型 | bool、NotRequired 可选键、非运行时类属性 | 已覆盖（key_metadata） |
| 传参与不传参 | 不传、裸键、fwd_/bwd_ 前缀、TypedDict 实例 | 已覆盖（各方法） |
| 等价类/边界值 | True/False/缺省前向等价；bwd_ True/False 反向等价 | 已覆盖（prefix_and_combined、backward_gradient_equivalence） |
| 正常传参场景 | 前向/反向输出对照 CPU Golden | 已覆盖（prefix_and_combined、反向、实例） |
| 异常传参场景 | 该键无 eager 可稳定断言的异常契约 | 未覆盖（见下） |
| 混合设备类型 | q/k/v 必须同设备 | 未覆盖（见下） |
| 键透传 HOP | 前向+反向经公开入口后 HOP 收到的 dict 保留原键 | 已覆盖（options_reach_hop） |
| 组合键 | USE_TMA 与 PRESCALE_QK 组合 | 已覆盖（prefix_and_combined） |
| 调用方状态 | 调用后不改写调用方 dict、不注入默认键 | 已覆盖（caller_dict_not_mutated） |

各用例的独立验证点：
- test_use_tma_key_metadata：键存在且可选、注解 bool、非运行时属性；缺省不注入 USE_TMA、
  显式 False 透传为 False、显式 True 透传为 True（默认 False 由缺省与显式 False 的透传结果体现）。
- test_use_tma_options_reach_hop：公开入口前向+反向时，_math_attention_inner 收到的 dict
  原样保留 USE_TMA/fwd_USE_TMA/bwd_USE_TMA，且调用方 dict 不变。NPU 上唯一能区分
  “键被识别/透传”与“键被丢弃”的观测点。
- test_use_tma_backward_gradient_equivalence：bwd_USE_TMA True/False 的 dQ/dK/dV 对 CPU
  Golden 且相互一致；eager 不消费该值，只证明 bwd_ 拼写被接受与数值兼容。
- test_use_tma_prefix_and_combined：fwd_USE_TMA 前向被接受并对 Golden；USE_TMA 与
  PRESCALE_QK 四种布尔组合的前向/反向均对 Golden。
- test_use_tma_caller_dict_not_mutated：前向+反向后调用方 dict 内容与键序不变，默认键只
  出现在 HOP 内部副本中。
- test_use_tma_typed_dict_instance：FlexKernelOptions(USE_TMA=True) 实例直传，HOP 透传
  USE_TMA=True，前向/反向数值对 Golden。

未覆盖项及原因：
- 异常传参场景：USE_TMA 取值由 fused Triton 模板消费
  （torch/_inductor/kernel/flex/templates/common.py.jinja），eager 数学路径不读取该值，
  _apply_kernel_options 只补默认值、不校验该键，故无 eager 可稳定断言的异常契约。
- 混合设备类型：flex_attention 要求 q/k/v 位于同一设备，不存在合法的 CPU/NPU 混合输入。

平台限制与源码依据（实测记录，不得记为通过）：
- 硬件条件：torch/nn/attention/flex_attention.py:262-275 规定 USE_TMA 仅适用于 NVIDIA
  Hopper+（TMA）、Intel GPU 与 AMD gfx1250（TDM）；AMD 路径只覆盖 forward/decode，不含
  backward。其余后端默认 False，False 强制 pointer 路径，True 在 dtype/layout 不合格时
  回退 pointer 路径。本机为 Ascend910B4，不在上述任一条件内。
- NPU codegen 没有 USE_TMA 消费者：torch_npu/_inductor/kernel/flex_attention.py:1214-1216、
  1768-1772、2023-2027 只有 setdefault("USE_TMA", bool(torch.xpu.is_available())) 与
  can_use_tma 门控；can_use_tma（torch/_inductor/utils.py:2325-2448）要求
  has_triton_tma_device()（torch/utils/_triton.py:142-154）。本机实测
  has_triton_tma_device()=False、torch.xpu.is_available()=False，故 USE_TMA 被降为 False。
  本文件不宣称 NPU 使用或使用了 TMA。
- 本环境 torch.compile 实测失败：shape (1,2,64,32)、fp32、kernel_options={"USE_TMA": True}
  时抛 torch._inductor.exc.InductorError: SympifyError: [2, 64, 32]；栈落在
  torch_npu/_inductor/scheduler.py:363 fuse_nodes_once 与 :303 fuse_two_nodes（融合阶段），
  不是 TMA 选择阶段。该现象单列为待 Step1 判定的证据，不能简单归因为“910B4 不支持 TMA”。
- 910B4 不在 fused flex 声明支持型号内：torch_npu/_inductor/docs/feature/flex_attention/
  overview.md:125-127「支持的型号」仅列 Ascend 950PR&950DT 系列。
- 未编译的公开 flex_attention 经 setup_compilation_env -> lookup_backend("eager") 走未融合
  路径并告警 materializes full scores；eager 的 _math_attention_inner
  （torch/_higher_order_ops/flex_attention.py:177-217）接收 kernel_options 但从不使用。
  因此本文件只验证键注解契约、公开入口接受性、HOP 透传、fwd_/bwd_ 前缀、数值/梯度等价与
  调用方 dict 不变；True/False 的 eager 数值等价不代表 kernel 层生效。

源码依据：
- USE_TMA docstring 与硬件条件：torch/nn/attention/flex_attention.py:262-275。
- fwd_/bwd_ 前缀说明：同文件 FlexKernelOptions docstring（:151）。
- 公开入口复制调用方 dict：同文件 :2140（dict(kernel_options)）。
- 前向/反向 eager 数学实现接收 kernel_options：torch/_higher_order_ops/flex_attention.py:
  177-217（forward）、1056-1066（backward）。
- torch_npu use_tma 门控：torch_npu/_inductor/kernel/flex_attention.py:1214-1216、
  1768-1772、2023-2027。

注意：非图模式浮点结果以 CPU Golden 为基准，将设备输出移至 CPU 后用
     torch.testing.assert_close 比较；True/False/缺省数学等价，容差取
     rtol=1e-4 / atol=1e-5。
"""
import importlib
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

from torch.nn.attention.flex_attention import FlexKernelOptions, flex_attention


def _golden_attention(query, key, value):
    """Reference attention output computed with fp32 math on CPU."""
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
class TestFlexKernelOptionsUseTma(TestCase):
    """Cases for the documented FlexKernelOptions.USE_TMA contract."""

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

    def _device_inputs(self, requires_grad=False):
        q = self.q_cpu.to(self.device_name).requires_grad_(requires_grad)
        k = self.k_cpu.to(self.device_name).requires_grad_(requires_grad)
        v = self.v_cpu.to(self.device_name).requires_grad_(requires_grad)
        return q, k, v

    def _capture_hop_calls(self, kernel_options, requires_grad=False):
        """Run the public entry and record kernel_options reaching the eager HOP.

        The package attribute torch._higher_order_ops.flex_attention is shadowed
        by the HOP instance, so the module object is fetched through importlib.
        Dynamo can reuse a graph across dict arguments with the same keys, so
        reset before each capture to guarantee the HOP sees this call's options.
        """
        hop_module = importlib.import_module("torch._higher_order_ops.flex_attention")
        captured = []
        real_inner = hop_module._math_attention_inner

        def spy(*args, **kwargs):
            options = args[6] if len(args) > 6 else kwargs["kernel_options"]
            captured.append(dict(options))
            return real_inner(*args, **kwargs)

        torch._dynamo.reset()
        with mock.patch.object(hop_module, "_math_attention_inner", spy):
            q, k, v = self._device_inputs(requires_grad=requires_grad)
            out = flex_attention(q, k, v, kernel_options=kernel_options)
            if requires_grad:
                out.backward(self.grad_out_cpu.to(self.device_name))
        return out, captured, (q, k, v)

    def test_use_tma_key_metadata(self):
        """USE_TMA is an optional bool TypedDict key, not a class attribute.

        Falsified by: a missing/required key, a non-bool annotation, or a key
        exposed as a runtime class attribute. Default False is observed through
        passthrough: omitting USE_TMA does not inject it into the HOP dict (the
        backend default stays False), explicit False arrives as False, and
        explicit True arrives as True.
        """
        self.assertIn("USE_TMA", FlexKernelOptions.__annotations__)
        self.assertIn("USE_TMA", FlexKernelOptions.__optional_keys__)
        self.assertNotIn("USE_TMA", FlexKernelOptions.__required_keys__)
        self.assertIs(bool, typing.get_type_hints(FlexKernelOptions)["USE_TMA"])
        # TypedDict keys are type metadata, not runtime class attributes.
        self.assertFalse(hasattr(FlexKernelOptions, "USE_TMA"))
        opts = FlexKernelOptions(USE_TMA=True)
        self.assertIsInstance(opts, dict)
        self.assertEqual({"USE_TMA": True}, opts)

        _, omitted, _ = self._capture_hop_calls(None)
        _, explicit_false, _ = self._capture_hop_calls({"USE_TMA": False})
        _, explicit_true, _ = self._capture_hop_calls({"USE_TMA": True})
        self.assertNotIn("USE_TMA", omitted[0])
        self.assertIs(False, explicit_false[0].get("USE_TMA"))
        self.assertIs(True, explicit_true[0]["USE_TMA"])

    def test_use_tma_options_reach_hop(self):
        """Forward+backward keep USE_TMA/fwd_/bwd_ verbatim at the HOP boundary.

        Eager ignores the values, so this is the only observation point on NPU
        that distinguishes "option recognized and forwarded" from "option
        silently dropped". Falsified by: any layer that strips the fwd_/bwd_
        prefixes or drops unknown keys before the HOP.
        """
        opts = {"USE_TMA": True, "fwd_USE_TMA": True, "bwd_USE_TMA": False}
        snapshot = dict(opts)
        _, captured, _ = self._capture_hop_calls(opts, requires_grad=True)
        self.assertGreaterEqual(len(captured), 2)  # forward and backward
        for index, call in enumerate(captured):
            with self.subTest(call=index):
                self.assertIs(True, call.get("USE_TMA"))
                self.assertIs(True, call.get("fwd_USE_TMA"))
                self.assertIs(False, call.get("bwd_USE_TMA"))
        self.assertEqual(snapshot, opts)

    def test_use_tma_backward_gradient_equivalence(self):
        """bwd_USE_TMA True/False keep dQ/dK/dV equal to the CPU golden.

        Eager does not consume the value; this proves only that the documented
        bwd_ spelling is accepted and numerically compatible, not that a kernel
        applied it. Falsified by: rejecting bwd_USE_TMA or corrupting gradients.
        """
        golden_out, golden_q, golden_k, golden_v = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu
        )
        results = {}
        for value in (True, False):
            with self.subTest(bwd_use_tma=value):
                out, captured, (q, k, v) = self._capture_hop_calls(
                    {"bwd_USE_TMA": value}, requires_grad=True
                )
                self.assertIs(value, captured[0].get("bwd_USE_TMA"))
                torch.testing.assert_close(out.float().cpu(), golden_out, **self.TOL)
                torch.testing.assert_close(q.grad.float().cpu(), golden_q, **self.TOL)
                torch.testing.assert_close(k.grad.float().cpu(), golden_k, **self.TOL)
                torch.testing.assert_close(v.grad.float().cpu(), golden_v, **self.TOL)
                results[value] = (out.float().cpu(), q.grad.float().cpu(),
                                  k.grad.float().cpu(), v.grad.float().cpu())
        for actual, expected in zip(results[True], results[False]):
            torch.testing.assert_close(actual, expected, **self.TOL)

    def test_use_tma_prefix_and_combined(self):
        """fwd_USE_TMA is accepted, and USE_TMA combines with PRESCALE_QK.

        The prefix path proves the documented fwd_ spelling is forwarded under
        fwd_USE_TMA (the bare key is not injected) and keeps forward numerics.
        The combined path covers all four USE_TMA x PRESCALE_QK boolean pairs on
        forward+backward. Falsified by: rejecting the prefix or combination, or
        any output/gradient mismatch against the CPU golden.
        """
        golden_out, golden_q, golden_k, golden_v = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu
        )
        for value in (True, False):
            with self.subTest(stage="fwd_prefix", fwd_use_tma=value):
                out, captured, _ = self._capture_hop_calls({"fwd_USE_TMA": value})
                self.assertIs(value, captured[0].get("fwd_USE_TMA"))
                self.assertNotIn("USE_TMA", captured[0])
                torch.testing.assert_close(out.float().cpu(), golden_out, **self.TOL)
        for use_tma in (False, True):
            for prescale in (False, True):
                with self.subTest(stage="combined", use_tma=use_tma, prescale_qk=prescale):
                    opts = {"USE_TMA": use_tma, "PRESCALE_QK": prescale}
                    out, captured, (q, k, v) = self._capture_hop_calls(
                        opts, requires_grad=True
                    )
                    self.assertIs(use_tma, captured[0].get("USE_TMA"))
                    self.assertIs(prescale, captured[0].get("PRESCALE_QK"))
                    torch.testing.assert_close(out.float().cpu(), golden_out, **self.TOL)
                    torch.testing.assert_close(q.grad.float().cpu(), golden_q, **self.TOL)
                    torch.testing.assert_close(k.grad.float().cpu(), golden_k, **self.TOL)
                    torch.testing.assert_close(v.grad.float().cpu(), golden_v, **self.TOL)

    def test_use_tma_caller_dict_not_mutated(self):
        """The caller dict is untouched and no defaults are injected into it.

        The HOP capture must show the internal defaults (BACKEND, PRESCALE_QK,
        ...) only on the copy while the caller dict still holds exactly
        USE_TMA. Falsified by: mutating the caller dict in place instead of
        copying it with dict(kernel_options).
        """
        opts = {"USE_TMA": True}
        snapshot = dict(opts)
        out, captured, (q, k, v) = self._capture_hop_calls(opts, requires_grad=True)
        self.assertEqual(snapshot, opts)
        self.assertEqual(["USE_TMA"], list(opts))
        self.assertGreaterEqual(len(captured), 2)
        for index, call in enumerate(captured):
            with self.subTest(call=index):
                self.assertIn("BACKEND", call)
                self.assertIn("PRESCALE_QK", call)
        self.assertNotIn("BACKEND", opts)
        self.assertNotIn("PRESCALE_QK", opts)

        golden_out, golden_q, golden_k, golden_v = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu
        )
        torch.testing.assert_close(out.float().cpu(), golden_out, **self.TOL)
        torch.testing.assert_close(q.grad.float().cpu(), golden_q, **self.TOL)
        torch.testing.assert_close(k.grad.float().cpu(), golden_k, **self.TOL)
        torch.testing.assert_close(v.grad.float().cpu(), golden_v, **self.TOL)

    def test_use_tma_typed_dict_instance(self):
        """A FlexKernelOptions(USE_TMA=True) instance is accepted and forwarded.

        Falsified by: rejecting a TypedDict-constructed instance, dropping the
        key before the HOP, or wrong forward/backward values.
        """
        opts = FlexKernelOptions(USE_TMA=True)
        self.assertEqual({"USE_TMA": True}, dict(opts))
        out, captured, (q, k, v) = self._capture_hop_calls(opts, requires_grad=True)
        self.assertGreaterEqual(len(captured), 2)  # forward and backward
        for index, call in enumerate(captured):
            with self.subTest(call=index):
                self.assertIs(True, call.get("USE_TMA"))

        golden_out, golden_q, golden_k, golden_v = _golden_forward_backward(
            self.q_cpu, self.k_cpu, self.v_cpu, self.grad_out_cpu
        )
        torch.testing.assert_close(out.float().cpu(), golden_out, **self.TOL)
        torch.testing.assert_close(q.grad.float().cpu(), golden_q, **self.TOL)
        torch.testing.assert_close(k.grad.float().cpu(), golden_k, **self.TOL)
        torch.testing.assert_close(v.grad.float().cpu(), golden_v, **self.TOL)


if __name__ == "__main__":
    run_tests()
