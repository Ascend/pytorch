# Owner(s): ["module: npu"]
import os
import queue
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.distributed_c10d import _world

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU
from torch_npu.testing.common_utils import SupportedDevices

# Symmetric kernels are not available for dtypes like int64, so use float32.
NUMEL = 1024 * 1024 * 2


class HcclMemPoolRegistrationTest(TestCase):

    @classmethod
    def _init_dist_hccl(cls, rank, world_size):
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = '29510'
        os.environ['HCCL_WHITELIST_DISABLE'] = '1'
        torch_npu.npu.set_device(rank)
        dist.init_process_group(backend='hccl', world_size=world_size, rank=rank)

    @classmethod
    def _test_mem_pool_register(cls, rank, world_size, symm, c2p, p2c, expandable_segments=False):
        result, err = None, None
        try:
            if expandable_segments:
                os.environ['PYTORCH_NPU_ALLOC_CONF'] = 'expandable_segments:True'
            cls._init_dist_hccl(rank, world_size)
            device = torch.device(f"npu:{rank}")
            backend = _world.default_pg._get_backend(torch.device('npu'))

            # register_mem_pool needs the HCCL communicator to already exist; a
            # warm-up collective forces its creation (NCCL does this via device_id).
            dist.all_reduce(torch.ones(8, device=device))
            torch_npu.npu.synchronize()

            # Route allocations through the HCCL allocator (hcclMemAlloc).
            pool = torch_npu.npu.MemPool(backend.mem_allocator)
            with torch_npu.npu.use_mem_pool(pool):
                tensor = torch.arange(NUMEL, device=device, dtype=torch.float32)

            if expandable_segments:
                all_segs = torch_npu.npu.memory._snapshot()["segments"]
                default_segs = [
                    s for s in all_segs
                    if s.get("segment_pool_id") == (0, 0)
                ]
                assert any(s.get("is_expandable", False) for s in default_segs), (
                    f"Expected default pool to use expandable_segments, got {default_segs}"
                )
                snap = [
                    s for s in all_segs
                    if s.get("segment_pool_id") == pool.id
                ]
                assert len(snap) > 0 and all(not s.get("is_expandable", False) for s in snap), (
                    f"HCCL MemPool must bypass expandable_segments, got {snap}"
                )

            backend.register_mem_pool(pool, symm=symm)
            dist.all_reduce(tensor)

            # Allocations made after registration must be registered too, via the
            # allocator trace hook installed by register_mem_pool.
            with torch_npu.npu.use_mem_pool(pool):
                tensor_post = torch.arange(NUMEL, device=device, dtype=torch.float32)
            dist.all_reduce(tensor_post)
            torch_npu.npu.synchronize()

            backend.deregister_mem_pool(pool)

            result = (tensor.cpu(), tensor_post.cpu())
            del tensor, tensor_post, pool
        except Exception:
            err = traceback.format_exc()
        finally:
            c2p.put((rank, result, err))
            if err is None:
                p2c.get()

    def _run_multiprocess(self, symm, world_size, expandable_segments=False):
        ctx = mp.get_context('spawn')
        c2p = ctx.Queue(world_size)
        p2c = ctx.Queue(world_size)

        ps = []
        for rank in range(world_size):
            p = ctx.Process(
                target=HcclMemPoolRegistrationTest._test_mem_pool_register,
                args=(rank, world_size, symm, c2p, p2c, expandable_segments))
            p.start()
            ps.append(p)

        expected = torch.arange(NUMEL, dtype=torch.float32) * world_size
        try:
            for _ in range(world_size):
                try:
                    rank, result, err = c2p.get(timeout=180)
                except queue.Empty:
                    self.fail(f"Timed out waiting for child result (exitcodes={[p.exitcode for p in ps]})")
                self.assertIsNone(err, f"rank {rank} failed:\n{err}")
                pre, post = result
                self.assertEqual(pre, expected,
                                 f"rank {rank}: allreduce over pre-registration buffer mismatch")
                self.assertEqual(post, expected,
                                 f"rank {rank}: allreduce over post-registration buffer mismatch")
        finally:
            for _ in range(world_size):
                p2c.put(0)
            for p in ps:
                p.join(timeout=30)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5)

        for rank, p in enumerate(ps):
            self.assertEqual(p.exitcode, 0, f"rank {rank} exited with code {p.exitcode}")

    @skipIfUnsupportMultiNPU(8)
    @SupportedDevices(['Ascend910_93', 'Ascend950'])
    def test_hccl_window_registration(self):
        self._run_multiprocess(symm=True, world_size=8)

    @skipIfUnsupportMultiNPU(1)
    @SupportedDevices(['Ascend910_93', 'Ascend950'])
    def test_hccl_window_registration_single_npu(self):
        # Single-rank smoke test via the symmetric-window path.
        self._run_multiprocess(symm=True, world_size=1)

    @skipIfUnsupportMultiNPU(1)
    @SupportedDevices(['Ascend910_93', 'Ascend950'])
    def test_hccl_window_registration_expandable_segments(self):
        self._run_multiprocess(symm=True, world_size=1, expandable_segments=True)


if __name__ == '__main__':
    run_tests()
