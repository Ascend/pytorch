from functools import wraps
import os
import types
from unittest import mock

import torch
import torch.distributed as dist

from torch_npu.npu.amp.sharded_grad_scaler import (
    _infer_default_device,
    _ShardedGradScaler as NpuShardedGradScaler,
)
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU


class TestShardedGradScalerDevice(TestCase):
    # Adapted from pytorch/pytorch#200621. Exercise PTA's own helper and scaler.
    def test_infer_default_device_fallbacks(self):
        with mock.patch.object(torch.accelerator, "current_accelerator") as probe:
            for device, expected in ((torch.device("xpu"), "xpu"), (None, "npu"), (torch.device("mps"), "npu")):
                with self.subTest(device=device):
                    probe.return_value = device
                    self.assertEqual(_infer_default_device(), expected)
                    probe.assert_called_with(check_available=True)

            probe.side_effect = RuntimeError
            with self.assertRaises(RuntimeError):
                _infer_default_device()

    def test_device_default_resolution(self):
        with mock.patch.object(torch.accelerator, "current_accelerator") as probe:
            # A non-NPU result distinguishes inference from a hard-coded default.
            probe.return_value = torch.device("xpu")
            self.assertEqual(NpuShardedGradScaler()._device, "xpu")
            self.assertEqual(NpuShardedGradScaler(device=None)._device, "xpu")
            probe.return_value = torch.device("mps")
            self.assertEqual(NpuShardedGradScaler()._device, "npu")
            probe.reset_mock()
            self.assertEqual(NpuShardedGradScaler(device="cpu")._device, "cpu")
            probe.assert_not_called()

    def test_disabled_scaler_does_not_probe_accelerator(self):
        with mock.patch.object(torch.accelerator, "current_accelerator") as probe:
            scaler = NpuShardedGradScaler(enabled=False)
        probe.assert_not_called()
        self.assertEqual(scaler._device, "npu")

    def test_update_growth_and_backoff(self):
        from torch.testing._internal.common_fsdp import DummyProcessGroup

        scaler = NpuShardedGradScaler(
            init_scale=2.0, growth_factor=2.0, backoff_factor=0.5,
            growth_interval=2, process_group=DummyProcessGroup(0, 1),
        )
        self.assertEqual(scaler._device, "npu")
        param = torch.full((1,), 4.0, device="npu", requires_grad=True)
        opt = torch.optim.SGD([param], lr=1.0)
        for _ in range(2):
            opt.zero_grad()
            scaler.scale(param.sum()).backward()
            scaler.step(opt)
            scaler.update()
        self.assertEqual(scaler.get_scale(), 4.0)

        opt.zero_grad()
        scaler.scale(param.sum()).backward()
        param.grad.fill_(float("inf"))
        scaler.step(opt)
        scaler.update()
        self.assertEqual(scaler.get_scale(), 2.0)

    def test_update_new_scale_rejects_requires_grad_tensor(self):
        scaler = NpuShardedGradScaler(device="npu")
        scaler.scale(torch.full((), 1.0, device="npu"))
        bad = torch.full((), 2.0, device="npu", requires_grad=True)
        with self.assertRaisesRegex(ValueError, r"torch\.npu\.FloatTensor with requires_grad=False"):
            scaler.update(new_scale=bad)

    def test_update_new_scale_rejects_device_mismatch(self):
        scaler = NpuShardedGradScaler(device="npu")
        scaler.scale(torch.full((), 1.0, device="cpu"))
        mismatched = torch.full((), 2.0, device="cpu")
        with self.assertRaisesRegex(TypeError, r"torch\.npu\.FloatTensor with requires_grad=False"):
            scaler.update(new_scale=mismatched)


class MyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(2, 2)

    def forward(self, x):
        return self.fc(x)


class TestShardedGradScalerCopy(TestCase):
    def test_cpu_replicas_use_blocking_copies(self):
        from unittest.mock import patch

        # Check both NPU-to-CPU copies without relying on the stream timing.
        scaler = NpuShardedGradScaler(device="npu", init_scale=2.0)
        inv_scale = torch.full((1,), 0.5, device="npu")
        found_inf = torch.zeros(1, device="npu")
        param = torch.zeros(4)
        param.grad = torch.tensor([2.0, 4.0, 8.0, float("inf")])
        opt = torch.optim.SGD([param], lr=1.0)
        cpu = torch.device("cpu")

        with patch.object(inv_scale, "to", wraps=inv_scale.to) as copy_scale, \
                patch.object(found_inf, "to", wraps=found_inf.to) as copy_flag:
            flags = scaler._unscale_grads_(opt, inv_scale, found_inf)

        copy_scale.assert_called_once_with(device=cpu, non_blocking=False, copy=True)
        copy_flag.assert_called_once_with(device=cpu, non_blocking=False, copy=True)
        self.assertEqual(flags[cpu].item(), 1.0)


class TestShardedGradScaler(TestCase):
    MAIN_PROCESS_RANK = -1

    def join_or_run(self, fn):
        @wraps(fn)
        def wrapper(self):
            if self.rank == self.MAIN_PROCESS_RANK:
                for p in self.processes:
                    p.join()
            else:
                fn()

        return types.MethodType(wrapper, self)

    def __init__(self, method_name: str = "runTest") -> None:
        super().__init__(method_name)
        fn = getattr(self, method_name)
        setattr(self, method_name, self.join_or_run(fn))

    def setUp(self):
        super(TestCase, self).setUp()
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = '29588'
        os.environ["BACKEND"] = dist.Backend.HCCL
        self.processes = []
        self.rank = self.MAIN_PROCESS_RANK
        proc = torch.multiprocessing.get_context("spawn").Process

        for rank in range(int(self.world_size)):
            process = proc(
                target=self.__class__._run,
                name="process " + str(rank),
                args=(rank, self._current_test_name()),
            )
            process.start()
            self.processes.append(process)

    def tearDown(self):
        super().tearDown()
        for p in self.processes:
            p.terminate()
        self.processes = []

    def _current_test_name(self) -> str:
        # self.id() == e.g. '__main__.TestDistributed.TestAdditive.test_get_rank'
        return self.id().split(".")[-1]

    @property
    def world_size(self) -> int:
        return 2

    @classmethod
    def _run(cls, rank: int, test_name: str) -> None:
        self = cls(test_name)
        self.rank = rank
        getattr(self, test_name)()

    def dist_init(self):
        torch.npu.set_device(self.rank)
        dist.init_process_group(backend="hccl", rank=self.rank, world_size=self.world_size)

    def float_close(self, a, b, atol=1e-3):
        return abs(a - b) < atol

    @skipIfUnsupportMultiNPU(2)
    def test_sharded_grad_scaler_npu(self):
        '''
        Testcase for non-offload FSDP sharded grad scaler.
        We init scale to 2 ** 16, and overflow every 2 steps. then check if the scale is updated correctly.
        '''
        self.dist_init()
        device = f"npu:{self.rank}"
        model = MyModule().to(device)
        # Set the update interval to 1 to make the scale change more frequently.
        init_scale = 2 ** 16
        growth_factor = 2
        backoff_factor = 0.5
        scaler = NpuShardedGradScaler(init_scale=init_scale,
                                      backoff_factor=backoff_factor,
                                      growth_factor=growth_factor,
                                      growth_interval=1)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        for step in range(4):
            loss = model(torch.ones(2, 2).to(device)).sum()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if step % 2 == 0:  # Overflow every 2 steps
                self.assertTrue(self.float_close(scaler.get_scale(), init_scale * backoff_factor))
            else:
                self.assertTrue(self.float_close(scaler.get_scale(), init_scale))

    @skipIfUnsupportMultiNPU(2)
    def test_sharded_grad_scaler_cpu(self):
        '''
        Testcase for cpu-offload FSDP sharded grad scaler.
        We init scale to 2, scale will increase every step (as not overflow on cpu),
        then check if the scale is updated correctly.
        '''
        # NpuShardedGradScaler also supports CPU as FSDP maybe offload to cpu.
        self.dist_init()
        device = "cpu"
        model = MyModule().to(device)
        # Set the update interval to 1 to make the scale change more frequently.
        init_scale = 2
        growth_factor = 2
        backoff_factor = 0.5
        scaler = NpuShardedGradScaler(init_scale=init_scale,
                                      backoff_factor=backoff_factor,
                                      growth_factor=growth_factor,
                                      growth_interval=1)
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        for step in range(4):
            loss = model(torch.ones(2, 2).to(device)).sum()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            # CPU finite and will increase the scale every step.
            self.assertTrue(self.float_close(scaler.get_scale(), init_scale * (growth_factor ** (step + 1))))


class TestShardedGradScalerCPUOffload(TestCase):
    def test_unscale_cpu_grads_after_overflow(self):
        # Keep both scalars on CPU so this test only exercises CPU unscaling.
        scaler = NpuShardedGradScaler(device="npu", init_scale=2.0)
        inv_scale = torch.tensor([0.5])
        found_inf = torch.zeros(1)
        param = torch.zeros(4)
        param.grad = torch.tensor([2.0, 4.0, 8.0, float("inf")])
        later = torch.zeros(1)
        later.grad = torch.tensor([6.0])
        opt = torch.optim.SGD([param, later], lr=1.0)

        flags = scaler._unscale_grads_(opt, inv_scale, found_inf)

        self.assertEqual(flags[torch.device("cpu")].item(), 1.0)
        self.assertEqual(param.grad[:3], torch.tensor([1.0, 2.0, 4.0]))
        self.assertEqual(later.grad.item(), 3.0)


if __name__ == "__main__":
    run_tests()
