# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.LinearCrossEntropyOptions.allow_retain_graph 接口功能正确性
API 名称：torch.nn.LinearCrossEntropyOptions.allow_retain_graph
API 签名：allow_retain_graph: bool = False（dataclass 字段，构造参数 allow_retain_graph=...）

说明：allow_retain_graph 是 LinearCrossEntropyOptions 的反向缓冲保留开关，仅作用于
reduction='mean'/'sum' 的分块路径：False（默认）时反向就地消耗预计算梯度缓冲，第二次
.backward() 抛 RuntimeError；True 时保留缓冲，可连续反向，梯度按次数累加，代价为每次调用
多一份梯度尺寸分配。reduction='none' 的反向从保存的输入重算分块梯度，忽略本字段。
公开入口为 torch.nn.functional.linear_cross_entropy(..., options=LinearCrossEntropyOptions(...))。

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|----------|------|----------|
| 空/非空 | 默认 False 与显式 True/False | 已覆盖（_default_false/_explicit_values_stored） |
| 枚举选项 | bool 两个合法取值 | 已覆盖（_explicit_values_stored） |
| 参数类型 | 布尔字段原样保存 | 已覆盖（_explicit_values_stored） |
| 传参与不传参 | 省略（默认 False）与显式传参，含运行期省略字段 | 已覆盖（_omitted_field_default） |
| 等价类/边界值 | replace/_adjust 仅保留字段 | 已覆盖（_replace_and_adjust_preserved） |
| 正常传参场景 | False 二次抛错、True 二次累加、none 忽略字段、文档 retain_graph 用法 | 已覆盖（见反向方法） |
| 反向分支 | input/weight/bias 三个梯度守卫独立 | 已覆盖（_linear_bias_branch/_independent_grad_guards） |
| 异常传参场景 | 构造期不校验该字段取值，无上游规定稳定异常契约 | 未覆盖（见下） |
| 混合设备类型 | CPU 同 options 分块路径与 reference oracle 对照设备侧 | 已覆盖（_cpu_golden） |
| torch.compile 自动提升 | 编译路径把 False 提升为 True 并告警 | 不适用/由其他条目负责（functional.py:4006-4017） |

未覆盖项及原因：
- 非法值异常文案：allow_retain_graph 在 __post_init__ 中无取值校验（源码仅校验
  acc_policy/chunking_method/batch_chunk_size/acc_dtype），该字段按 dataclass 默认规则保存，
  上游未规定应拒绝的输入，故不构造异常断言。
- torch.compile 自动提升：属编译入口的包装行为（torch/nn/functional.py:4006-4017 在
  torch.compiler.is_compiling() 时 dataclasses.replace 为 True 并告警），不在本文件的 eager
  字段语义范围，由编译路径条目负责。
- 混合设备输入：本字段只控制反向缓冲是否保留，不参与多 Tensor 的设备分派。

注意：本文件包含真实反向执行用例；CPU 侧同时用同 options 分块路径与 options=None
     reference oracle 对照设备侧，浮点结果使用 torch.testing.assert_close 比较。
"""
import dataclasses
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Probe the accelerator only when the supplement tests actually run.
DEVICE_NAME = "cpu"
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = "cuda" if torch.cuda.is_available() else "cpu"

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLinearCrossEntropyOptionsAllowRetainGraph(TestCase):
    """Test cases for the allow_retain_graph field of LinearCrossEntropyOptions."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        torch.manual_seed(2026)

    def _make_inputs(self):
        """Deterministic tensors; a fresh seeded generator makes CPU and device
        runs receive identical inputs regardless of global RNG state."""
        generator = torch.Generator().manual_seed(2026)
        x = torch.randn(8, 4, dtype=torch.float32, generator=generator)
        weight = torch.randn(10, 4, dtype=torch.float32, generator=generator)
        target = torch.randint(0, 10, (8,), dtype=torch.int64, generator=generator)
        bias = torch.randn(10, dtype=torch.float32, generator=generator)
        return x, weight, target, bias

    def _options(self, allow_retain_graph):
        # A fixed chunk size disables the chunking heuristic, so the chunked
        # op executes several chunks deterministically on every backend.
        return torch.nn.LinearCrossEntropyOptions(
            allow_retain_graph=allow_retain_graph,
            batch_chunk_size=3,
            chunking_method=None,
        )

    def _run(
        self,
        device,
        reduction,
        allow_retain_graph,
        reference=False,
        keep_graph=False,
        with_bias=False,
        require_input_grad=True,
        require_weight_grad=True,
        require_bias_grad=True,
    ):
        x, weight, target, bias = self._make_inputs()
        x = x.to(device).requires_grad_(require_input_grad)
        weight = weight.to(device).requires_grad_(require_weight_grad)
        target = target.to(device)
        if with_bias:
            bias = bias.to(device).requires_grad_(require_bias_grad)
        else:
            bias = None
        options = None if reference else self._options(allow_retain_graph)
        loss = torch.nn.functional.linear_cross_entropy(
            x, weight, target, linear_bias=bias, reduction=reduction, options=options
        )
        grad_output = None if loss.dim() == 0 else torch.ones_like(loss)
        loss.backward(grad_output, retain_graph=keep_graph)
        return loss, x, weight, bias, grad_output

    def test_allow_retain_graph_default_false(self):
        """Omitted allow_retain_graph resolves to the documented False default."""
        options = torch.nn.LinearCrossEntropyOptions()
        self.assertFalse(options.allow_retain_graph)
        field = {f.name: f for f in dataclasses.fields(torch.nn.LinearCrossEntropyOptions)}
        self.assertIs(field["allow_retain_graph"].default, False)

    def test_allow_retain_graph_explicit_values_stored(self):
        """Both legal bool values are stored verbatim and are real bools."""
        for value in (True, False):
            with self.subTest(value=value):
                options = torch.nn.LinearCrossEntropyOptions(allow_retain_graph=value)
                self.assertIs(options.allow_retain_graph, value)

    def test_allow_retain_graph_replace_and_adjust_preserved(self):
        """replace() and _adjust() only need to carry this field through."""
        original = torch.nn.LinearCrossEntropyOptions(allow_retain_graph=True)
        derived = dataclasses.replace(original, batch_chunk_size=3)
        self.assertIs(derived.allow_retain_graph, True)

        # _adjust resolves acc_policy/acc_dtype; those belong to the acc_dtype
        # entry, so this method asserts only that the field itself survives.
        resolved = original._adjust(
            num_batches=8,
            in_features=4,
            num_classes=10,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        self.assertIs(resolved.allow_retain_graph, True)

        kept_false = torch.nn.LinearCrossEntropyOptions(allow_retain_graph=False)._adjust(
            num_batches=8,
            in_features=4,
            num_classes=10,
            dtype=torch.float32,
            device=None,
        )
        self.assertIs(kept_false.allow_retain_graph, False)

    def test_allow_retain_graph_false_second_backward_raises(self):
        """Default False consumes the forward gradient buffers on first backward."""
        for reduction in ("mean", "sum"):
            with self.subTest(reduction=reduction):
                loss, x, weight, _, grad_output = self._run(
                    self.device_name, reduction, allow_retain_graph=False
                )
                self.assertIn("linear_cross_entropy", str(loss.grad_fn))
                self.assertTrue(torch.isfinite(x.grad).all().item())
                self.assertTrue(torch.isfinite(weight.grad).all().item())
                with self.assertRaisesRegex(RuntimeError, "chunked backward called twice"):
                    loss.backward(grad_output)

    def test_allow_retain_graph_true_second_backward_accumulates(self):
        """True preserves the buffers, so a second backward doubles the gradients."""
        for reduction in ("mean", "sum"):
            with self.subTest(reduction=reduction):
                loss, x, weight, _, grad_output = self._run(
                    self.device_name, reduction, allow_retain_graph=True
                )
                grad_x_first = x.grad.clone()
                grad_weight_first = weight.grad.clone()
                loss.backward(grad_output)
                torch.testing.assert_close(x.grad, grad_x_first * 2)
                torch.testing.assert_close(weight.grad, grad_weight_first * 2)

    def test_allow_retain_graph_linear_bias_branch(self):
        """The bias gradient obeys the same retain/consume contract as input/weight."""
        for reduction in ("mean", "sum"):
            for allow_retain_graph in (False, True):
                with self.subTest(reduction=reduction, allow_retain_graph=allow_retain_graph):
                    loss, _, _, bias, grad_output = self._run(
                        self.device_name,
                        reduction,
                        allow_retain_graph,
                        with_bias=True,
                    )
                    self.assertIn("linear_cross_entropy", str(loss.grad_fn))
                    self.assertTrue(torch.isfinite(bias.grad).all().item())
                    self.assertGreater(bias.grad.abs().sum().item(), 0.0)
                    bias_grad_first = bias.grad.clone()
                    if allow_retain_graph:
                        loss.backward(grad_output)
                        torch.testing.assert_close(bias.grad, bias_grad_first * 2)
                    else:
                        with self.assertRaisesRegex(
                            RuntimeError, "chunked backward called twice"
                        ):
                            loss.backward(grad_output)

    def test_allow_retain_graph_independent_grad_guards(self):
        """weight and bias each consume their own buffer when the input needs no grad."""
        # Only the linear weight requires grad; the input does not.
        loss, x, weight, _, grad_output = self._run(
            self.device_name,
            "mean",
            allow_retain_graph=False,
            with_bias=False,
            require_input_grad=False,
            require_weight_grad=True,
        )
        self.assertIsNone(x.grad)
        self.assertTrue(torch.isfinite(weight.grad).all().item())
        self.assertGreater(weight.grad.abs().sum().item(), 0.0)
        with self.assertRaisesRegex(RuntimeError, "chunked backward called twice"):
            loss.backward(grad_output)

        # Only the linear bias requires grad; the input and weight do not.
        loss, x, weight, bias, grad_output = self._run(
            self.device_name,
            "mean",
            allow_retain_graph=False,
            with_bias=True,
            require_input_grad=False,
            require_weight_grad=False,
            require_bias_grad=True,
        )
        self.assertIsNone(x.grad)
        self.assertIsNone(weight.grad)
        self.assertTrue(torch.isfinite(bias.grad).all().item())
        self.assertGreater(bias.grad.abs().sum().item(), 0.0)
        with self.assertRaisesRegex(RuntimeError, "chunked backward called twice"):
            loss.backward(grad_output)

    def test_allow_retain_graph_documented_retain_graph_usage(self):
        """The first backward(retain_graph=True) is legal; only the second one differs."""
        # False: the first retain_graph=True call still has its buffers, so it
        # succeeds; the second call hits the consumed-buffer guard.
        loss, x, weight, _, grad_output = self._run(
            self.device_name, "mean", allow_retain_graph=False, keep_graph=True
        )
        self.assertTrue(torch.isfinite(x.grad).all().item())
        self.assertTrue(torch.isfinite(weight.grad).all().item())
        with self.assertRaisesRegex(RuntimeError, "chunked backward called twice"):
            loss.backward(grad_output, retain_graph=True)

        # True: both calls use retain_graph=True and gradients accumulate.
        loss, x, weight, _, grad_output = self._run(
            self.device_name, "mean", allow_retain_graph=True, keep_graph=True
        )
        grad_x_first = x.grad.clone()
        grad_weight_first = weight.grad.clone()
        loss.backward(grad_output, retain_graph=True)
        torch.testing.assert_close(x.grad, grad_x_first * 2)
        torch.testing.assert_close(weight.grad, grad_weight_first * 2)

    def test_allow_retain_graph_omitted_field_default(self):
        """Omitting the field at construction keeps the consuming False default at runtime."""
        options = torch.nn.LinearCrossEntropyOptions(
            batch_chunk_size=3, chunking_method=None
        )
        self.assertIs(options.allow_retain_graph, False)
        x, weight, target, _ = self._make_inputs()
        x = x.to(self.device_name).requires_grad_(True)
        weight = weight.to(self.device_name).requires_grad_(True)
        target = target.to(self.device_name)
        loss = torch.nn.functional.linear_cross_entropy(
            x, weight, target, reduction="mean", options=options
        )
        self.assertIn("linear_cross_entropy", str(loss.grad_fn))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all().item())
        with self.assertRaisesRegex(RuntimeError, "chunked backward called twice"):
            loss.backward()

    def test_allow_retain_graph_reduction_none_ignores_field(self):
        """reduction='none' recomputes gradients and ignores allow_retain_graph."""
        for allow_retain_graph in (False, True):
            with self.subTest(allow_retain_graph=allow_retain_graph):
                loss, x, weight, _, grad_output = self._run(
                    self.device_name,
                    "none",
                    allow_retain_graph=allow_retain_graph,
                    keep_graph=True,
                )
                # Prove the chunked no-reduction op, not the reference path, ran.
                self.assertIn("linear_cross_entropy", str(loss.grad_fn))
                grad_x_first = x.grad.clone()
                grad_weight_first = weight.grad.clone()
                loss.backward(grad_output, retain_graph=True)
                torch.testing.assert_close(x.grad, grad_x_first * 2)
                torch.testing.assert_close(weight.grad, grad_weight_first * 2)

    def test_allow_retain_graph_cpu_golden(self):
        """Device chunked loss/grads match CPU chunked and the CPU reference oracle."""
        for reduction in ("mean", "sum"):
            for allow_retain_graph in (False, True):
                with self.subTest(reduction=reduction, allow_retain_graph=allow_retain_graph):
                    # Reference oracle: CPU options=None reference implementation.
                    ref_loss, ref_x, ref_weight, _, _ = self._run(
                        "cpu", reduction, allow_retain_graph, reference=True
                    )
                    # CPU with the same options exercises the same chunked op.
                    cpu_loss, cpu_x, cpu_weight, _, _ = self._run(
                        "cpu", reduction, allow_retain_graph
                    )
                    dev_loss, dev_x, dev_weight, _, _ = self._run(
                        self.device_name, reduction, allow_retain_graph
                    )
                    self.assertIn("linear_cross_entropy", str(dev_loss.grad_fn))
                    torch.testing.assert_close(cpu_loss, ref_loss)
                    torch.testing.assert_close(cpu_x.grad, ref_x.grad)
                    torch.testing.assert_close(cpu_weight.grad, ref_weight.grad)
                    torch.testing.assert_close(dev_loss.cpu(), cpu_loss)
                    torch.testing.assert_close(dev_x.grad.cpu(), cpu_x.grad)
                    torch.testing.assert_close(dev_weight.grad.cpu(), cpu_weight.grad)


if __name__ == "__main__":
    run_tests()
