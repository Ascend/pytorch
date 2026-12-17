# -*- coding: utf-8 -*-
"""
测试目的：验证 Muon step 更新前的钩子注册、调用和解除。
API 名称：torch.optim.Muon.register_step_pre_hook
API 签名：register_step_pre_hook(self, hook) -> RemovableHandle

| 覆盖维度 | 用例和故障 |
| --- | --- |
| 参数和默认 | hook 为必传回调；检查 step 有及无 closure 的实参和返回值 |
| 正常路径 | 双钩子顺序、独立移除、动量和参数值；可发现阶段或顺序错误及移除无效 |
| 异常路径 | 省略 hook 被拒绝；非法回调返回值阻止更新 |
| 可选项和设备 | 注册无枚举或张量输入；回调验证目标设备上的实际更新 |
| 回调返回 | None 保留参数，返回新参数和关键字可替换 closure；错误分支不得更新参数 |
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
class TestMuonStepPreHook(TestCase):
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

    def test_orders_two_hooks_and_removes_them_independently(self):
        param = self._parameter()
        optimizer = self._optimizer([param])
        calls = []
        expected_weight = 2.0

        def closure():
            calls.append("closure")
            param.grad = torch.full_like(param, 2.0)
            return param.detach().clone()

        def record(current, args, kwargs, name):
            self.assertIs(current, optimizer)
            self.assertEqual(args, (optimizer,))
            self.assertEqual(kwargs, {"closure": closure})
            calls.append(name)
            torch.testing.assert_close(param.detach().cpu(), torch.tensor([[expected_weight]]), rtol=0, atol=0)

        def first(current, args, kwargs):
            record(current, args, kwargs, "first")

        def second(current, args, kwargs):
            record(current, args, kwargs, "second")

        with optimizer.register_step_pre_hook(first) as first_handle:
            with optimizer.register_step_pre_hook(second) as second_handle:
                self.assertIsInstance(first_handle, torch.utils.hooks.RemovableHandle)
                loss = optimizer.step(closure=closure)
                self.assertEqual(calls, ["first", "second", "closure"])
                torch.testing.assert_close(loss.cpu(), torch.tensor([[2.0]]), rtol=0, atol=0)
                second_handle.remove()
            expected_weight = 1.875
            calls.clear()
            optimizer.step(closure=closure)
            self.assertEqual(calls, ["first", "closure"])

        calls.clear()
        optimizer.step(closure=closure)
        self.assertEqual(calls, ["closure"])
        torch.testing.assert_close(param.detach().cpu(), torch.tensor([[1.625]]), rtol=0, atol=0)

    def test_hook_observes_step_without_closure(self):
        param = self._parameter()
        optimizer = self._optimizer([param])
        events = []

        def hook(current, args, kwargs):
            self.assertIs(current, optimizer)
            self.assertEqual(args, (optimizer,))
            self.assertEqual(kwargs, {})
            events.append(param.detach().clone())

        with optimizer.register_step_pre_hook(hook):
            self._step(optimizer, param, 2.0)
        self.assertEqual(len(events), 1)
        torch.testing.assert_close(events[0].cpu(), torch.tensor([[2.0]]), rtol=0, atol=0)
        self._assert_buffer(optimizer.state[param]["momentum_buffer"], param, 1.0)

    def test_rejects_missing_hook(self):
        optimizer = self._optimizer([self._parameter()])
        with self.assertRaisesRegex(TypeError, r"missing .* argument: 'hook'"):
            optimizer.register_step_pre_hook()

    def test_rewrites_positional_closure(self):
        param = self._parameter()
        optimizer = self._optimizer([param])
        events = []

        def original():
            events.append("original")
            param.grad = torch.full_like(param, -2.0)
            return torch.tensor(-1.0)

        def replacement():
            events.append("replacement")
            param.grad = torch.full_like(param, 2.0)
            return torch.tensor(7.0)

        def rewrite(current, args, kwargs):
            self.assertIs(current, optimizer)
            self.assertEqual(args, (optimizer, original))
            self.assertEqual(kwargs, {})
            return (optimizer,), {"closure": replacement}

        with optimizer.register_step_pre_hook(rewrite):
            loss = optimizer.step(original)
        self.assertEqual(events, ["replacement"])
        self.assertEqual(loss.item(), 7.0)
        self._assert_buffer(optimizer.state[param]["momentum_buffer"], param, 1.0)
        torch.testing.assert_close(param.detach().cpu(), torch.tensor([[1.875]]), rtol=0, atol=0)

    def test_invalid_hook_return_stops_step(self):
        param = self._parameter()
        optimizer = self._optimizer([param])
        param.grad = torch.ones_like(param)
        with optimizer.register_step_pre_hook(lambda current, args, kwargs: 1):
            with self.assertRaisesRegex(RuntimeError, r"must return None or a tuple"):
                optimizer.step()
        self.assertNotIn(param, optimizer.state)
        torch.testing.assert_close(param.detach().cpu(), torch.tensor([[2.0]]), rtol=0, atol=0)


if __name__ == "__main__":
    if RUN_FLAG:
        print(f"PyTorch {torch.__version__}, selected device: {DEVICE_NAME}", flush=True)
    run_tests()
