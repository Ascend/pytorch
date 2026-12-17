# -*- coding: utf-8 -*-
"""
测试目的：验证 Muon 状态保存结构、动量、参数组映射，以及反序列化后续跑。
API 名称：torch.optim.Muon.state_dict
API 签名：state_dict(self) -> dict[str, Any]

| 覆盖维度 | 用例和故障 |
| --- | --- |
| 空/非空 | 空组、未更新优化器、部分参数有梯度；防止无状态参数被错误写入或空组丢失 |
| 结构和映射 | 多参数组、带名字的参数、整数 ID 映射和动量形状、类型、设备 |
| 正常路径 | 序列化、重新加载、续跑与原实例和 CPU 参考一致，发现动量或超参漏存 |
| 参数和异常 | 接口无业务参数；传入额外参数时拒绝 |
| 混合设备 | 同一参数组保存 CPU 和加速器动量；分别验证设备及数值 |
"""
import os
import unittest
from copy import deepcopy
from io import BytesIO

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
class TestMuonStateDict(TestCase):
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

    def test_unstepped_parameters_and_empty_group(self):
        param = self._parameter()
        optimizer = self._optimizer([{"params": [param]}, {"params": [], "lr": 0.25}])

        saved = optimizer.state_dict()

        self.assertEqual(saved["state"], {})
        groups = saved["param_groups"]
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["params"], [0])
        self.assertEqual(groups[1]["params"], [])
        self.assertEqual([group["lr"] for group in groups], [0.125, 0.25])
        self.assertIs(optimizer.param_groups[0]["params"][0], param)

    def test_packs_named_groups_and_only_initialized_momentum(self):
        first, untouched, last = self._parameter(), self._parameter(), self._parameter()
        optimizer = self._optimizer([
            {"params": [("first", first), ("untouched", untouched)]},
            {"params": [("last", last)], "lr": 0.25},
        ])
        first.grad = torch.full_like(first, 2.0)
        self._step(optimizer, last, -4.0)

        saved = optimizer.state_dict()

        first_group, last_group = saved["param_groups"]
        self.assertEqual(first_group["params"], [0, 1])
        self.assertEqual(last_group["params"], [2])
        self.assertEqual(first_group["param_names"], ["first", "untouched"])
        self.assertEqual(last_group["param_names"], ["last"])
        self.assertEqual(last_group["lr"], 0.25)
        self.assertEqual(set(saved["state"]), {0, 2})
        self._assert_buffer(saved["state"][0]["momentum_buffer"], first, 1.0)
        self._assert_buffer(saved["state"][2]["momentum_buffer"], last, -2.0)
        self.assertNotIn(untouched, optimizer.state)

    def test_serializes_and_resumes_with_same_momentum(self):
        source, golden = self._parameter(), self._parameter(device="cpu")
        reference, cpu_reference = self._optimizer([source]), self._optimizer([golden])
        self._step(reference, source, 2.0)
        self._step(cpu_reference, golden, 2.0)
        packed = deepcopy(reference.state_dict())
        self._assert_buffer(packed["state"][0]["momentum_buffer"], source, 1.0)
        with BytesIO() as archive:
            torch.save(packed, archive)
            archive.seek(0)
            restored = torch.load(archive, map_location="cpu", weights_only=True)

        target = torch.nn.Parameter(source.detach().clone())
        optimizer = self._optimizer([target], lr=0.5)
        optimizer.load_state_dict(restored)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.125)
        self._assert_buffer(optimizer.state[target]["momentum_buffer"], target, 1.0)
        for opt, param in ((optimizer, target), (reference, source), (cpu_reference, golden)):
            self._step(opt, param, -0.5)

        torch.testing.assert_close(target.detach().cpu(), source.detach().cpu(), rtol=0, atol=0)
        torch.testing.assert_close(target.detach().cpu(), golden.detach(), rtol=0, atol=0)
        self._assert_buffer(optimizer.state[target]["momentum_buffer"], target, 0.25)

    def test_keeps_mixed_device_state_on_its_parameter_device(self):
        if self.device.type == "cpu":
            self.skipTest("No accelerator available for mixed-device state")
        cpu = self._parameter(device="cpu")
        accelerator = self._parameter()
        optimizer = self._optimizer([cpu, accelerator])
        cpu.grad = torch.full_like(cpu, 2.0)
        self._step(optimizer, accelerator, -4.0)

        packed = optimizer.state_dict()

        self.assertNotEqual(cpu.device, accelerator.device)
        self.assertEqual(packed["param_groups"][0]["params"], [0, 1])
        self._assert_buffer(packed["state"][0]["momentum_buffer"], cpu, 1.0)
        self._assert_buffer(packed["state"][1]["momentum_buffer"], accelerator, -2.0)

    def test_rejects_extra_argument(self):
        optimizer = self._optimizer([self._parameter()])
        with self.assertRaisesRegex(TypeError, "unexpected keyword argument"):
            optimizer.state_dict(destination={})


if __name__ == "__main__":
    if RUN_FLAG:
        print(f"PyTorch {torch.__version__}, selected device: {DEVICE_NAME}", flush=True)
    run_tests()
