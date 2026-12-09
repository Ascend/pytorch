# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.flex_attention.FlexKernelOptions.BLOCK_N 键功能正确性
API 名称：torch.nn.attention.flex_attention.FlexKernelOptions.BLOCK_N
API 签名：BLOCK_N: NotRequired[int]；TypedDict 的 NotRequired 键注解，经 kernel_options 传入
          flex_attention；文档要求 2 的幂（16/32/64/128），默认由 autotuning 决定

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 空/非空 | 键缺省（默认路径）与显式 BLOCK_N=32 | 已覆盖（default_vs_explicit） |
| 枚举选项/边界值 | 文档常见值 16/32/64/128，逐个对照 CPU Golden | 已覆盖（forward_value_matrix） |
| 参数类型 | 注解 int、可选键、非运行时类属性 | 已覆盖（key_metadata） |
| 传参与不传参 | 裸键 dict、fwd_ 前缀、FlexKernelOptions 实例 | 已覆盖（value_matrix/typed_dict_instance/fwd_prefix_accepted） |
| 前缀契约 | fwd_BLOCK_N 被公开入口接受且前向数值正确；eager 不消费该值 | 已覆盖（fwd_prefix_accepted） |
| 组合键 | BLOCK_N=64 与 BLOCK_M=32 组合 | 已覆盖（combined_with_block_m） |
| 正常传参场景 | 前向输出对照 CPU Golden | 已覆盖（上述各方法） |
| 异常传参场景 | 该键无稳定 eager 异常路径；非 2 的幂拒绝仅在 fused kernel 内 | 未覆盖（见下） |
| 调用方 dict 不被改写 | 私有 _apply_kernel_options 仅作回归护栏 | 已覆盖（caller_dict_not_mutated） |
| 混合设备类型 | q/k/v 必须同设备，无合法 CPU/NPU 混合场景 | 未覆盖（见下） |

未覆盖项及原因：
- kernel 级调参（分块调度/性能）效果本环境不可观察，属平台限制，不是通过：
  1. eager 数学路径不读取 kernel_options，源码 torch/_higher_order_ops/flex_attention.py:177-217
     的 _math_attention_inner 虽接收 kernel_options 却不使用；不编译时公开 flex_attention 走该路径。
  2. 本环境 torch.compile(flex_attention) 抛 torch._inductor.exc.InductorError: SympifyError，
     fused 路径不可用（本次实测证据见尝试目录 UT_REPORT.md）。
  3. torch_npu 有独立 tiling 生成，并在 torch_npu/_inductor/kernel/flex_attention.py 中执行
     cur_kernel_options.update(cfg) 覆盖用户传入值，因此用户 BLOCK_N 不直接决定 NPU 分块；
     torch_npu/_inductor/kernel/flex_attention_config_generator.py 只识别裸键 BLOCK_N。
  4. 本机 910B4 不在 torch_npu/_inductor/docs/feature/flex_attention/overview.md「支持的型号」内
     （仅列 Ascend 950PR&950DT 系列），fused flex 未声明支持本型号。
  故本文件只验证键注解契约、公开入口接受性、前向数值等价、fwd_ 前缀接受性与调用方 dict 不变，
  不宣称 kernel 调参效果已验证。
- BLOCK_N 非 2 的幂：文档要求 2 的幂，torch_npu config generator 亦对非 2 的幂抛 ValueError；
  eager 虽不校验，但这不是应承诺的契约，故不构造「非 2 的幂被接受」用例。
- 反向：BLOCK_N 是前向专用键，反向使用 BLOCK_N1/N2（bwd_ 前缀）；本文件不构造反向用例。
- 混合设备：flex_attention 要求 q/k/v 位于同一设备，无合法的 CPU/NPU 混合输入场景。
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


def _golden_attention(query, key, value):
    """Reference attention computed with fp32 math (device-independent)."""
    scale = 1.0 / math.sqrt(query.size(-1))
    scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    return torch.matmul(torch.softmax(scores, dim=-1), value.float())


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFlexKernelOptionsBlockN(TestCase):
    """Cases for the documented FlexKernelOptions.BLOCK_N contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        torch.manual_seed(0)
        self.q_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.k_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.v_cpu = torch.randn(1, 2, 64, 32, dtype=torch.float32)
        self.golden = _golden_attention(self.q_cpu, self.k_cpu, self.v_cpu)

    def _device_inputs(self):
        return (
            self.q_cpu.to(self.device_name),
            self.k_cpu.to(self.device_name),
            self.v_cpu.to(self.device_name),
        )

    def _forward(self, kernel_options):
        q, k, v = self._device_inputs()
        return flex_attention(q, k, v, kernel_options=kernel_options)

    def test_block_n_key_metadata(self):
        """BLOCK_N must be an optional int key of FlexKernelOptions."""
        hints = typing.get_type_hints(FlexKernelOptions)
        self.assertIn("BLOCK_N", FlexKernelOptions.__annotations__)
        self.assertIn("BLOCK_N", FlexKernelOptions.__optional_keys__)
        self.assertNotIn("BLOCK_N", FlexKernelOptions.__required_keys__)
        self.assertIs(int, hints["BLOCK_N"])

    def test_block_n_forward_value_matrix(self):
        """Every documented common BLOCK_N value keeps reference forward numerics."""
        for block_n in (16, 32, 64, 128):
            with self.subTest(BLOCK_N=block_n):
                out = self._forward({"BLOCK_N": block_n})
                torch.testing.assert_close(out.float().cpu(), self.golden)

    def test_block_n_forward_default_vs_explicit(self):
        """Omitting kernel_options and passing BLOCK_N=32 both match the golden output.

        The default block size is chosen by autotuning, so eager execution does not
        expose any concrete default value; only the numeric output is compared.
        """
        default_out = flex_attention(*self._device_inputs())
        explicit_out = self._forward({"BLOCK_N": 32})
        torch.testing.assert_close(default_out.float().cpu(), self.golden)
        torch.testing.assert_close(explicit_out.float().cpu(), self.golden)

    def test_block_n_typed_dict_instance(self):
        """A FlexKernelOptions instance passed directly to flex_attention matches golden."""
        opts = FlexKernelOptions(BLOCK_N=32)
        out = self._forward(opts)
        torch.testing.assert_close(out.float().cpu(), self.golden)

    def test_block_n_fwd_prefix_accepted(self):
        """The public entry accepts fwd_BLOCK_N=64 and preserves forward numerics.

        This only verifies that the public entry accepts the prefixed spelling and
        that the forward result is correct; it does not assert that the prefix is
        consumed in eager execution.
        """
        out = self._forward({"fwd_BLOCK_N": 64})
        torch.testing.assert_close(out.float().cpu(), self.golden)

    def test_block_n_combined_with_block_m(self):
        """BLOCK_N=64 combined with BLOCK_M=32 keeps reference forward numerics.

        The two keys are accepted together; this does not claim that either tiling
        actually takes effect in eager execution.
        """
        out = self._forward({"BLOCK_N": 64, "BLOCK_M": 32})
        torch.testing.assert_close(out.float().cpu(), self.golden)

    def test_block_n_caller_dict_not_mutated(self):
        """Regression guard: _apply_kernel_options must not rewrite the caller's dict.

        The helper is private (underscore-prefixed) and not part of the public API;
        this case only guards that resolving options works on a copy and leaves the
        caller-provided dict unchanged.
        """
        caller_options = {"BLOCK_N": 32}
        snapshot = dict(caller_options)
        q, k, v = self._device_inputs()
        resolved = _apply_kernel_options(q, k, v, False, caller_options)
        self.assertEqual(snapshot, caller_options)
        self.assertEqual(32, resolved["BLOCK_N"])


if __name__ == "__main__":
    run_tests()
