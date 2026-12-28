import glob
import os
import re
import tempfile

import numpy as np

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU
from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.common_utils import SkipIfNotGteCANNVersion


PLOG_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hccl_logs")
# Passthrough evidence: HCCL prints this INFO line before any channel setup,
# so it appears even when the topology later rejects the expression.
HCCL_NET_LAYER_RECEIVED_RE = re.compile(
    r"\[NetLayerSelection\] hcclUseNetLayer set by comm config to \[([^\]]*)\]")


def _worker_entry(fn, args):
    fn(*args)


class PlogCapture:
    r"""Route worker plog to a per-test dir; env must be set before spawn.
    Level 1 keeps HCCL INFO lines such as [NetLayerSelection] evidence."""

    def __init__(self, label):
        self.label = label
        self.path = None
        self._saved_env = {}

    def __enter__(self):
        os.makedirs(PLOG_ROOT, exist_ok=True)
        self.path = tempfile.mkdtemp(prefix=f"plog_{self.label}_", dir=PLOG_ROOT)
        # Some CANN versions prefer ASCEND_WORK_PATH; set both to the same root.
        for key, value in (("ASCEND_GLOBAL_LOG_LEVEL", "1"),
                           ("ASCEND_PROCESS_LOG_PATH", self.path),
                           ("ASCEND_WORK_PATH", self.path)):
            self._saved_env[key] = os.environ.get(key)
            os.environ[key] = value
        self._saved_env["ASCEND_SLOG_PRINT_TO_STDOUT"] = os.environ.pop(
            "ASCEND_SLOG_PRINT_TO_STDOUT", None)
        return self

    def __exit__(self, *args):
        for key, value in self._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        return False

    def text_for_pid(self, pid):
        chunks = []
        pattern = os.path.join(self.path, "**", f"plog-{pid}*.log")
        for log_path in sorted(glob.glob(pattern, recursive=True)):
            with open(log_path, "r", errors="replace") as f:
                chunks.append(f.read())
        return "".join(chunks)


class HcclUseNetLayerTest(TestCase):
    r"""Test the hccl_use_net_layer option; effective on Ascend950 only."""

    @classmethod
    def _init_dist_hccl(cls, rank, options, world_size, seq):
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = str(seq + 32500)
        os.environ['HCCL_WHITELIST_DISABLE'] = '1'
        torch_npu.npu.set_device(rank)
        dist.init_process_group(backend='hccl', pg_options=options, world_size=world_size, rank=rank)

    @classmethod
    def _test_net_layer_all_reduce(cls, rank, ranks, world_size, input1, expr, tolerate_fail=False):
        # Comm setup may fail on some A5 topologies (layer unavailable); the
        # pass criterion is the plog evidence, not the comm creation itself.
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        if expr is not None:
            options.hccl_config = {"hccl_use_net_layer": expr}
        try:
            HcclUseNetLayerTest._init_dist_hccl(rank, options, world_size, seq=10)
            dist.all_reduce(input1.npu(rank))
        except RuntimeError:
            if not tolerate_fail:
                raise

    @classmethod
    def _test_options_wrong_value(cls, rank, ranks, world_size, input1, hccl_config, error_expect):
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = hccl_config
        try:
            HcclUseNetLayerTest._init_dist_hccl(rank, options, world_size, seq=40)
            dist.all_reduce(input1.npu(rank))
        except RuntimeError as e:
            assert error_expect in str(e), f"expected {error_expect!r}, got: {e}"
        else:
            raise RuntimeError(f"expected {error_expect!r}, but init succeeded")

    def _test_multiprocess(self, f, world_size, *args):
        ctx = mp.get_context('spawn')
        # create_common_tensor returns NPU tensors; pass CPU copies to avoid aliasing.
        cpu_args = [arg.cpu() if isinstance(arg, torch.Tensor) else arg for arg in args]

        ps = []
        rank_pids = []
        with PlogCapture(label=f.__name__) as plog:
            for rank in range(world_size):
                p = ctx.Process(
                    target=_worker_entry,
                    args=(f, (rank, range(world_size), world_size, *cpu_args)))
                p.start()
                ps.append(p)
                rank_pids.append((rank, p.pid))

            for p in ps:
                p.join()

            for p in ps:
                self.assertEqual(p.exitcode, 0)

            evidence = {}
            for rank, pid in rank_pids:
                evidence[rank] = (plog.text_for_pid(pid), plog.path)
            return evidence

    def _received_expressions(self, evidence):
        r"""Expressions HCCL acknowledges receiving, keyed by rank."""
        return {
            rank: set(HCCL_NET_LAYER_RECEIVED_RE.findall(evidence[rank][0]))
            for rank in sorted(evidence)
        }

    @skipIfUnsupportMultiNPU(2)
    def test_hccl_use_net_layer_config_values(self):
        r"""On all platforms, these configs must not break comm creation."""
        world_size = 2
        shape = [np.float32, 0, [2, 3, 16]]
        for expr in ("0", "", None):
            _, input1 = create_common_tensor(shape, -10, 10)
            self._test_multiprocess(
                HcclUseNetLayerTest._test_net_layer_all_reduce, world_size, input1, expr)

    @skipIfUnsupportMultiNPU(2)
    def test_hccl_use_net_layer_wrong_type(self):
        world_size = 2
        shape = [np.float32, 0, [2, 3, 16]]
        _, input1 = create_common_tensor(shape, -10, 10)
        evidence = self._test_multiprocess(
            HcclUseNetLayerTest._test_options_wrong_value, world_size, input1,
            {"hccl_use_net_layer": 123}, "Value type of hccl_use_net_layer should be string.")
        # An invalid type must be rejected before HCCL sees anything.
        self.assertFalse(
            any(self._received_expressions(evidence).values()),
            "HCCL received a net-layer config after an invalid type")

    @skipIfUnsupportMultiNPU(2)
    @SupportedDevices(["Ascend950"])
    @SkipIfNotGteCANNVersion("9.3.0")
    def test_hccl_use_net_layer_applied_on_a5(self):
        r"""On A5 with CANN >= 9.3, expressions must reach HCCL."""
        world_size = 2
        shape = [np.float32, 0, [2, 3, 16]]
        for expr, tolerate_fail in (("0", False), ("not(0)", True)):
            _, input1 = create_common_tensor(shape, -10, 10)
            evidence = self._test_multiprocess(
                HcclUseNetLayerTest._test_net_layer_all_reduce, world_size,
                input1, expr, tolerate_fail)
            received = self._received_expressions(evidence)
            for rank in sorted(evidence):
                self.assertIn(
                    expr, received[rank],
                    f"rank {rank}: HCCL did not receive '{expr}' "
                    f"(received: {received[rank]})")


if __name__ == '__main__':
    run_tests()
