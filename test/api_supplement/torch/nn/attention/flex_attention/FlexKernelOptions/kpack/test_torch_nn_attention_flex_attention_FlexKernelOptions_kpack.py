# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.kpack 键功能正确性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.kpack
API 签名：kpack: NotRequired[int]；TypedDict 的可选键注解，经 kernel_options 传给 flex_attention

平台性质（重要，不得把“键被接受”记为 ROCm kernel 行为已验证）：
- 目标版本 2.15 文档把该键标为 ROCm-specific：kpack: int# ROCm-specific kernel packing parameter
  （torch/nn/attention/flex_attention.py:276-280）。
- 全仓不存在 flex 专用 kpack 消费点；通用模板管线 torch_npu/_inductor/select_algorithm.py:822-824、
  1231-1239 可把 kpack 透传到 triton_meta，但只有 AMD 后端读取
  （triton/backends/amd/compiler.py:51,85-89,219），ascend 后端无命中；故 NPU 无可控调度作用。
- eager 数学路径不读取该键：torch/_higher_order_ops/flex_attention.py:177-217 的 math_attention/
  _math_attention_inner 接收 kernel_options 但未使用；公开 flex_attention 未融合时发
  "flex_attention called without torch.compile()" 警告并物化完整 scores，只可观察键的接受与保留。
- 用户显式 torch.compile(flex_attention, fullgraph=True) 在本环境实测失败：
  torch._inductor.exc.InductorError: SympifyError: [2, 64, 32]（Ascend910B4，
  torch 2.15.0 / torch_npu 2.15.0.dev20261118；日志见尝试目录 probe_torch_compile.log）。
  故 fused kernel 的数值/调度效果不可观察；本文件只验证注解契约、eager 接受性、缺省/显式数值等价、
  反向梯度等价、已知选项被处理（负向对照）以及键到达 HOP 的保留性。
- 反向的 bwd_ 前缀只是文档拼写约定；eager 不消费取值，前缀路由未验证。
- num_warps 组合只验证共存被接受与数值对 Golden，不声明组合语义。

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况（对应 test 方法） |
|----------|------|------------------------------|
| 空/非空 | 键缺省 vs 显式传入 | 已覆盖（forward_values_zero_tolerance） |
| 枚举选项 | 有源码依据的 kpack=1/2（上游 triton.py 配置生成用 [1, 2]） | 已覆盖（forward_values_zero_tolerance） |
| 参数类型 | NotRequired[int]、可选键、非 required | 已覆盖（key_metadata） |
| 传参与不传参 | dict、FlexKernelOptions 实例、裸键、bwd_ 前缀 | 已覆盖（forward/backward 两个零容差方法） |
| 等价类/边界值 | 缺省与显式 1/2 前向/反向逐项 rtol=0,atol=0 相等 | 已覆盖（forward/backward 两个零容差方法） |
| 正常传参场景 | 前向输出、反向 dQ/dK/dV 对照 CPU Golden | 已覆盖（forward/backward 两个零容差方法） |
| 异常传参场景 | 已知非法选项 BACKEND=INVALID/OUTPUT_LOGSUMEXP 被处理并报错 | 已覆盖（known_invalid_options_raise） |
| 键保留/副作用 | 公开调用后 HOP 收到 kpack，调用方 dict 不被改写 | 已覆盖（options_reach_hop） |
| 参数组合 | kpack 与 num_warps 共存被接受，数值对 Golden | 已覆盖（with_num_warps_acceptance） |
| 混合设备类型 | q/k/v 必须同设备 | 未覆盖（无合法 CPU/NPU 混合输入） |

未覆盖项及原因：
- kernel 级效果：ROCm-only；NPU 无消费点，且本环境 fused 路径不可用（见上）。
- 前缀路由：eager 不消费取值，bwd_kpack 只验证文档拼写被接受，不证明反向 kernel 收到该键。
- 混合设备：flex_attention 要求 q/k/v 同设备，不存在合法的 CPU/NPU 混合输入。

注意：eager 分解路径仍在设备上完成全部计算，故以 CPU fp32 结果为 Golden，NPU 输出移至 CPU 后
     使用 torch.testing.assert_close 对照；接受性本身不作为唯一断言。
源码依据：
- 键注解 torch/nn/attention/flex_attention.py:276-280；_apply_kernel_options 同文件 2130-2218。
- HOP 透传 torch/_higher_order_ops/flex_attention.py:177-217；公开驱动同文件 2602-2650。
- kpack 取值来源 torch/_inductor/heuristics/template/triton.py:1765,1885,1909,1923（[1, 2]）。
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

import torch.nn.attention.flex_attention as fa_module
from torch.nn.attention.flex_attention import FlexKernelOptions, flex_attention


def _golden_attention(query, key, value):
    """Reference attention computed with fp32 math (device-independent)."""
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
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
class TestFlexKernelOptionsKpack(TestCase):
    """Cases for the documented FlexKernelOptions.kpack contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        torch.manual_seed(0)
        self.q_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.k_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.v_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        torch.manual_seed(1)
        self.grad_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)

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

    def _run_forward(self, kernel_options=None):
        return flex_attention(self._q(), self._k(), self._v(), kernel_options=kernel_options)

    def _run_backward(self, kernel_options=None):
        q, k, v = self._device_inputs(requires_grad=True)
        out = flex_attention(q, k, v, kernel_options=kernel_options)
        out.backward(self.grad_cpu.to(self.device_name))
        return q.grad, k.grad, v.grad

    def test_kpack_key_metadata(self):
        """kpack is an optional int TypedDict key, not a required runtime attribute."""
        self.assertIs(False, FlexKernelOptions.__total__)
        self.assertIn("kpack", FlexKernelOptions.__annotations__)
        self.assertIn("kpack", FlexKernelOptions.__optional_keys__)
        self.assertNotIn("kpack", FlexKernelOptions.__required_keys__)
        hints = typing.get_type_hints(FlexKernelOptions)
        self.assertIs(int, hints["kpack"])
        # The documented construction form produces a plain dict entry.
        self.assertEqual({"kpack": 2}, dict(FlexKernelOptions(kpack=2)))

    def test_kpack_forward_values_zero_tolerance(self):
        """The default path and explicit kpack=1/2 are bit-identical and match Golden.

        Only 1/2 are exercised because upstream triton.py builds flex configs with
        [1, 2]; arbitrary values have no documented meaning for this key.
        """
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        default_out = self._run_forward()
        self.assertEqual(self.device_name, default_out.device.type)
        torch.testing.assert_close(default_out.float().cpu(), golden)
        variants = ({"kpack": 1}, {"kpack": 2}, FlexKernelOptions(kpack=2))
        for opts in variants:
            with self.subTest(kernel_options=dict(opts)):
                out = self._run_forward(opts)
                self.assertEqual(self.device_name, out.device.type)
                torch.testing.assert_close(out.float().cpu(), golden)
                # Eager ignores the value, so explicit and default are bit-identical.
                torch.testing.assert_close(out.float().cpu(), default_out.float().cpu(),
                                           rtol=0, atol=0)

    def test_kpack_backward_default_vs_bwd_zero_tolerance(self):
        """Default, bare kpack=2 and bwd_kpack=2 yield bit-identical gradients.

        Eager does not consume these values; bwd_ is only the documented spelling.
        Routing of bwd_kpack to a backward kernel is NOT verified here.
        """
        grads_default = self._run_backward()
        grads_bare = self._run_backward({"kpack": 2})
        grads_bwd = self._run_backward({"bwd_kpack": 2})
        golden = _golden_backward(self.q_cpu, self.k_cpu, self.v_cpu, self.grad_cpu)
        for idx, name in enumerate(("dq", "dk", "dv")):
            with self.subTest(grad=name):
                for label, grads in (("bare", grads_bare), ("bwd", grads_bwd)):
                    with self.subTest(spelling=label):
                        self.assertIsNotNone(grads[idx])
                        torch.testing.assert_close(grads[idx].float().cpu(), golden[idx])
                        torch.testing.assert_close(grads[idx].float().cpu(),
                                                   grads_default[idx].float().cpu(),
                                                   rtol=0, atol=0)

    def test_kpack_known_invalid_options_raise(self):
        """Known option validation still runs, proving keys are not silently ignored."""
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        valid_out = self._run_forward({"kpack": 2, "BACKEND": "AUTO"})
        torch.testing.assert_close(valid_out.float().cpu(), golden)
        with self.assertRaises(ValueError):
            self._run_forward({"kpack": 2, "BACKEND": "INVALID"})
        with self.assertRaises(AssertionError):
            self._run_forward({"kpack": 2, "OUTPUT_LOGSUMEXP": True})

    def test_kpack_options_reach_hop(self):
        """The public call hands a kernel_options dict containing kpack to the HOP.

        The debug flag is enabled so the eager HOP runs without torch.compile;
        the mock wraps the real HOP, so the output is still computed for real.
        """
        caller_opts = {"kpack": 2}
        snapshot = dict(caller_opts)
        real_hop = fa_module.flex_attention_hop
        old_debug = fa_module._FLEX_ATTENTION_DISABLE_COMPILE_DEBUG
        fa_module._FLEX_ATTENTION_DISABLE_COMPILE_DEBUG = True
        try:
            with mock.patch.object(fa_module, "flex_attention_hop", wraps=real_hop) as hop_mock:
                out = self._run_forward(caller_opts)
        finally:
            fa_module._FLEX_ATTENTION_DISABLE_COMPILE_DEBUG = old_debug
        self.assertEqual(1, hop_mock.call_count)
        hop_kernel_options = hop_mock.call_args.args[6]
        self.assertIn("kpack", hop_kernel_options)
        self.assertEqual(2, hop_kernel_options["kpack"])
        self.assertIs(int, type(hop_kernel_options["kpack"]))
        # Internal defaults were injected, so the dict passed the option plumbing.
        self.assertIn("BACKEND", hop_kernel_options)
        self.assertEqual(snapshot, caller_opts)
        self.assertEqual(["kpack"], sorted(caller_opts))
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        torch.testing.assert_close(out.float().cpu(), golden)

    def test_kpack_with_num_warps_acceptance(self):
        """kpack and num_warps coexist and the call matches the CPU Golden.

        This only asserts acceptance and numerics; it makes no claim about how
        the two knobs interact inside a kernel.
        """
        out = self._run_forward({"kpack": 2, "num_warps": 8})
        self.assertEqual(self.device_name, out.device.type)
        golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)
        torch.testing.assert_close(out.float().cpu(), golden)


if __name__ == "__main__":
    run_tests()
