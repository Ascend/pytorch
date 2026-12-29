# -*- coding: utf-8 -*-
"""
测试目的：验证函数式 Adadelta 原地更新参数、两个累积状态和步数。
API 名称：torch.optim.adadelta.adadelta
API 签名：adadelta(params, grads, square_avgs, acc_deltas, state_steps,
                   capturable=False, foreach=None, differentiable=False, has_complex=False,
                   *, lr, rho, eps, weight_decay, maximize) -> None

| 覆盖维度 | 用例和故障 |
| --- | --- |
| 空/非空、参数类型 | 空列表、空张量、两组张量、浮点或标量 Tensor 学习率 |
| 枚举和默认 | foreach 三种取值、maximize 双分支、可微开关、capturable 设备约束、实数和复数 |
| 等价类/边界值 | FP32/FP16、标量和矩阵、rho=0/1、lr=0、无衰减和有衰减 |
| 正常路径 | CPU 独立公式验算参数、两个累积状态及步数，检查原地更新、梯度不变和反向梯度 |
| 异常路径 | 非 Tensor 步数、缺少关键字、分组长度不匹配和不可捕获的步数设备 |
| 混合设备 | CPU 与加速器参数同一调用；非 capturable 状态允许 CPU 步数 |
"""
import os
import unittest

import torch
from torch.optim.adadelta import adadelta

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
DEVICE_NAME = "cpu"
TestCase = unittest.TestCase
run_tests = unittest.main

if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"

    if DEVICE_NAME == "npu":
        from torch_npu.testing.testcase import TestCase, run_tests
    elif torch.cuda.is_available():
        DEVICE_NAME = "cuda"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestFunctionalAdadelta(TestCase):
    @classmethod
    def setUpClass(cls):
        expected = os.environ.get("SUPPLEMENT_EXPECT_DEVICE")
        if expected and DEVICE_NAME != expected:
            raise RuntimeError(f"Expected device {expected!r}, but selected {DEVICE_NAME!r}")
        super().setUpClass()

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _options(self, **overrides):
        return {"lr": 0.5, "rho": 0.75, "eps": 0.125, "weight_decay": 0.0, "maximize": False} | overrides

    def _reference(self, param, grad, square, delta, options):
        lr, rho, eps = float(options["lr"]), options["rho"], options["eps"]
        grad = -grad if options["maximize"] else grad
        grad = grad + options["weight_decay"] * param
        updated_square = rho * square + (1 - rho) * grad.square()
        update = (delta + eps).sqrt() / (updated_square + eps).sqrt() * grad
        updated_delta = rho * delta + (1 - rho) * update.square()
        return param - lr * update, updated_square, updated_delta

    def _exercise(self, inputs, *, complex_input=False, capturable=False, **kwargs):
        options = self._options(**kwargs)
        params, grads, squares, deltas, steps = [], [], [], [], []
        expected = []
        for value, gradient, device in inputs:
            square = torch.full_like(value, 0.25)
            delta = torch.full_like(value, 0.125)
            arguments = (value, gradient, square, delta)
            if complex_input:
                arguments = tuple(torch.view_as_real(tensor) for tensor in arguments)
            result = self._reference(*arguments, options)
            if complex_input:
                result = tuple(torch.view_as_complex(tensor) for tensor in result)
            expected.append(result)
            params.append(value.to(device, copy=True))
            grads.append(gradient.to(device, copy=True))
            squares.append(square.to(device, copy=True))
            deltas.append(delta.to(device, copy=True))
            steps.append(torch.tensor(2.0, dtype=torch.float32, device=device if capturable else "cpu"))

        self.assertIsNone(adadelta(params, grads, squares, deltas, steps, capturable=capturable,
                                   has_complex=complex_input, **options))

        for index, (param, grad, square, delta, step) in enumerate(zip(params, grads, squares, deltas, steps)):
            value, gradient, _ = inputs[index]
            for actual, golden in zip((param, square, delta), expected[index]):
                self.assertEqual(actual.device, param.device)
                torch.testing.assert_close(actual.cpu(), golden)
            torch.testing.assert_close(grad.cpu(), gradient, rtol=0, atol=0)
            self.assertEqual(param.dtype, value.dtype)
            self.assertEqual(step.device, param.device if capturable else torch.device("cpu"))
            self.assertEqual(step.item(), 3)

    def test_default_foreach_and_explicit_modes(self):
        inputs = [
            (torch.tensor([1.0, -2.0]), torch.tensor([0.5, -1.0]), self.device),
            (torch.tensor(3.0), torch.tensor(0.25), self.device),
        ]
        for mode in (None, False, True):
            with self.subTest(foreach=mode):
                self._exercise(inputs, foreach=mode)

    def test_maximize_weight_decay_and_tensor_learning_rate(self):
        inputs = [(torch.tensor([[1.0, -2.0]]), torch.tensor([[-0.5, 0.25]]), self.device)]
        for mode in (False, True):
            with self.subTest(foreach=mode):
                self._exercise(inputs, maximize=True, weight_decay=0.25, lr=torch.tensor(0.5), foreach=mode)

    def test_zero_lr_and_rho_endpoints(self):
        inputs = [(torch.tensor([1.0]), torch.tensor([0.5]), self.device)]
        for rho in (0.0, 1.0):
            with self.subTest(rho=rho):
                self._exercise(inputs, rho=rho, lr=0.0, foreach=False)

    def test_updates_half_precision_and_empty_tensor(self):
        half = torch.tensor([[1.0, -2.0]], dtype=torch.float16)
        half_grad = torch.tensor([[0.125, -0.25]], dtype=torch.float16)
        empty = torch.empty((0, 2))
        self._exercise([(half, half_grad, self.device), (empty, empty, self.device)], foreach=False)

    def test_updates_complex_components(self):
        value = torch.tensor([1.0 + 0.5j, -2.0 + 0.25j])
        gradient = torch.tensor([0.5 - 0.25j, -1.0 + 0.25j])
        for mode in (False, True):
            with self.subTest(foreach=mode):
                self._exercise([(value, gradient, self.device)], complex_input=True, foreach=mode)

    def test_handles_empty_lists(self):
        lists = ([], [], [], [], [])
        for mode in (False, True):
            with self.subTest(foreach=mode):
                self.assertIsNone(adadelta(*lists, foreach=mode, **self._options()))
                self.assertEqual(lists, ([], [], [], [], []))

    def test_is_differentiable_in_single_tensor_mode(self):
        host = torch.tensor([2.0, -3.0], requires_grad=True)
        leaf = host.detach().to(self.device, copy=True).requires_grad_()
        param = leaf.clone()
        grad = leaf * 0.5
        square, delta = torch.zeros_like(leaf), torch.zeros_like(leaf)
        step = torch.tensor(0.0)
        options = self._options(weight_decay=0.25)
        golden, square_ref, delta_ref = self._reference(
            host, host * 0.5, torch.zeros_like(host), torch.zeros_like(host), options
        )
        expected_grad, = torch.autograd.grad(golden.sum(), host)

        adadelta([param], [grad], [square], [delta], [step],
                 differentiable=True, foreach=False, **options)
        actual_grad, = torch.autograd.grad(param.sum(), leaf)

        for actual, expected in ((param, golden), (square, square_ref), (delta, delta_ref),
                                 (actual_grad, expected_grad)):
            torch.testing.assert_close(actual.detach().cpu(), expected.detach())
        self.assertEqual(step.item(), 1)

    def test_capturable_uses_device_step(self):
        if self.device.type == "cpu":
            self.skipTest("No accelerator available for capturable Adadelta")
        inputs = [(torch.tensor([1.0, -2.0]), torch.tensor([0.5, -1.0]), self.device)]
        for mode in (False, True):
            with self.subTest(foreach=mode):
                self._exercise(inputs, capturable=True, foreach=mode)

    def test_mixed_device_parameter_lists(self):
        if self.device.type == "cpu":
            self.skipTest("No accelerator available for mixed-device Adadelta")
        inputs = [
            (torch.tensor([1.0, -2.0]), torch.tensor([0.5, -1.0]), torch.device("cpu")),
            (torch.tensor([3.0, -4.0]), torch.tensor([0.25, 0.5]), self.device),
        ]
        self._exercise(inputs, foreach=True)

    def test_rejects_non_tensor_step(self):
        param = torch.ones(2, device=self.device)
        state = torch.zeros_like(param)
        with self.assertRaisesRegex(RuntimeError, "state_steps.*singleton tensors"):
            adadelta([param], [param.clone()], [state], [state.clone()], [0], **self._options())
        torch.testing.assert_close(param.cpu(), torch.ones(2), rtol=0, atol=0)
        torch.testing.assert_close(state.cpu(), torch.zeros(2), rtol=0, atol=0)

    def test_rejects_missing_required_keyword(self):
        options = self._options()
        del options["rho"]
        with self.assertRaisesRegex(TypeError, r"missing .* argument: 'rho'"):
            adadelta([], [], [], [], [], **options)

    def test_rejects_mismatched_tensor_list_lengths(self):
        param = torch.ones(2, device=self.device)
        state = torch.zeros_like(param)
        step = torch.tensor(0.0)
        with self.assertRaisesRegex(ValueError, "shorter than"):
            adadelta([param], [], [state], [state.clone()], [step], foreach=False, **self._options())
        self.assertEqual(step.item(), 0)
        torch.testing.assert_close(param.cpu(), torch.ones(2), rtol=0, atol=0)

    def test_rejects_cpu_step_when_capturable(self):
        param = torch.ones(2, device=self.device)
        state = torch.zeros_like(param)
        step = torch.tensor(0.0)
        with self.assertRaisesRegex(AssertionError, "capturable=True"):
            adadelta([param], [param.clone()], [state], [state.clone()], [step],
                     capturable=True, foreach=False, **self._options())
        self.assertEqual(step.item(), 0)
        torch.testing.assert_close(param.cpu(), torch.ones(2), rtol=0, atol=0)


if __name__ == "__main__":
    if RUN_FLAG:
        print(f"PyTorch {torch.__version__}, selected device: {DEVICE_NAME}", flush=True)
    run_tests()
