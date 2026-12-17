# -*- coding: utf-8 -*-
"""
测试目的：验证 Muon.zero_grad 的 None 和原地清零语义、优化器状态及后续更新。
API 名称：torch.optim.Muon.zero_grad
API 签名：zero_grad(self, set_to_none: bool = True) -> None

| 覆盖维度 | 用例和故障 |
| --- | --- |
| 默认及枚举 | 省略、True、False 各自验证；保留原地清零时的梯度对象 |
| 空/非空 | 未分配梯度、空参数组和零元素梯度；防止创建多余梯度 |
| 副作用 | 未注册参数不受影响，已保存动量保留，验证后续 step 跳过 None 梯度 |
| 异常 | 多元素 Tensor 无法转换真值，调用失败后原梯度保留 |
| 混合设备 | 同一优化器管理 CPU 和加速器梯度，验证全部清零 |
"""
import os
import unittest

import torch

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
class TestMuonZeroGrad(TestCase):
    @classmethod
    def setUpClass(cls):
        expected = os.environ.get("SUPPLEMENT_EXPECT_DEVICE")
        if expected and DEVICE_NAME != expected:
            raise RuntimeError(f"Expected device {expected!r}, but selected {DEVICE_NAME!r}")
        if not hasattr(torch.optim, "Muon"):
            raise unittest.SkipTest("This PyTorch build does not provide torch.optim.Muon")
        super().setUpClass()

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _parameter(self, value=2.0, *, device=None):
        return torch.nn.Parameter(torch.full((1, 1), value, dtype=torch.float32, device=device or self.device))

    def _optimizer(self, params, *, lr=0.125):
        return torch.optim.Muon(params, lr=lr, weight_decay=0.0, momentum=0.5, nesterov=False,
                                ns_coefficients=(1.0, 0.0, 0.0), ns_steps=1)

    def _step(self, optimizer, param, gradient):
        param.grad = torch.full_like(param, gradient)
        optimizer.step()

    def _assert_buffer(self, buffer, param, expected):
        self.assertEqual(buffer.device, param.device)
        self.assertEqual(buffer.dtype, param.dtype)
        torch.testing.assert_close(buffer.cpu(), torch.full((1, 1), expected, dtype=torch.float32),
                                   rtol=0, atol=0)

    def _assert_sets_none(self, **kwargs):
        first, second, absent, outsider = [self._parameter() for _ in range(4)]
        optimizer = self._optimizer([{"params": [first, absent]}, {"params": [second]}, {"params": []}])
        first.grad = torch.full_like(first, 2.0)
        second.grad = torch.full_like(second, -2.0)
        outsider.grad = torch.ones_like(outsider)
        outsider_grad = outsider.grad
        optimizer.step()
        before = first.detach().clone()

        self.assertIsNone(optimizer.zero_grad(**kwargs))

        self.assertIsNone(first.grad)
        self.assertIsNone(second.grad)
        self.assertIsNone(absent.grad)
        self.assertIs(outsider.grad, outsider_grad)
        torch.testing.assert_close(outsider_grad.cpu(), torch.tensor([[1.0]]), rtol=0, atol=0)
        optimizer.step()
        torch.testing.assert_close(first.detach().cpu(), before.cpu(), rtol=0, atol=0)
        self._assert_buffer(optimizer.state[first]["momentum_buffer"], first, 1.0)
        self.assertNotIn(absent, optimizer.state)

    def test_default_sets_grad_to_none(self):
        self._assert_sets_none()

    def test_true_sets_grad_to_none(self):
        self._assert_sets_none(set_to_none=True)

    def test_false_zeroes_existing_gradient_in_place(self):
        param, absent = self._parameter(), self._parameter()
        optimizer = self._optimizer([param, absent])
        self._step(optimizer, param, 2.0)
        original_grad = param.grad
        before = param.detach().clone()
        optimizer.zero_grad(set_to_none=False)

        self.assertIs(param.grad, original_grad)
        self.assertIsNone(absent.grad)
        torch.testing.assert_close(param.grad.cpu(), torch.tensor([[0.0]]), rtol=0, atol=0)
        torch.testing.assert_close(param.detach().cpu(), before.cpu(), rtol=0, atol=0)
        self._assert_buffer(optimizer.state[param]["momentum_buffer"], param, 1.0)
        optimizer.step()
        torch.testing.assert_close(param.detach().cpu(), torch.tensor([[1.75]]), rtol=0, atol=0)
        self._assert_buffer(optimizer.state[param]["momentum_buffer"], param, 0.5)

    def test_false_preserves_empty_gradient(self):
        param = torch.nn.Parameter(torch.empty((0, 2), dtype=torch.float32, device=self.device))
        optimizer = self._optimizer([param])
        param.grad = torch.empty_like(param)
        original_grad = param.grad

        optimizer.zero_grad(set_to_none=False)

        self.assertIs(param.grad, original_grad)
        self.assertEqual(param.grad.shape, (0, 2))
        self.assertEqual(param.grad.device, param.device)
        self.assertNotIn(param, optimizer.state)

    def test_rejects_ambiguous_truth_value_without_clearing_grad(self):
        param = self._parameter()
        optimizer = self._optimizer([param])
        param.grad = torch.ones_like(param)
        original_grad = param.grad
        flag = torch.tensor([True, False])

        with self.assertRaisesRegex(RuntimeError, "Boolean value of Tensor with more than one value"):
            optimizer.zero_grad(set_to_none=flag)

        self.assertIs(param.grad, original_grad)
        torch.testing.assert_close(param.grad.cpu(), torch.tensor([[1.0]]), rtol=0, atol=0)

    def test_clears_gradients_across_mixed_devices(self):
        if self.device.type == "cpu":
            self.skipTest("No accelerator available for mixed-device gradients")
        params = [self._parameter(device="cpu"), self._parameter()]
        optimizer = self._optimizer(params)
        for param in params:
            param.grad = torch.ones_like(param)
        gradients = [param.grad for param in params]

        optimizer.zero_grad(False)

        self.assertNotEqual(params[0].device, params[1].device)
        for param, gradient in zip(params, gradients):
            self.assertIs(param.grad, gradient)
            self.assertEqual(gradient.device, param.device)
            torch.testing.assert_close(gradient.cpu(), torch.tensor([[0.0]]), rtol=0, atol=0)


if __name__ == "__main__":
    if RUN_FLAG:
        print(f"PyTorch {torch.__version__}, selected device: {DEVICE_NAME}", flush=True)
    run_tests()
