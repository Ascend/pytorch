# Owner(s): ["module: dynamo"]

import importlib.util
import unittest

import torch
import torch_npu  # noqa: F401
from torch._dynamo.test_case import TestCase, run_tests

# Target busy duration (ms) for the independent worker stream.
# Why real float32 matmul + adaptive iteration count instead of _sleep():
# 1. torch.npu._sleep() / get_cycles_per_ms() rely on aclnnSleep, which is not
#    supported on all NPU SoCs (e.g. Ascend 910B in CI raises EZ1009).
# 2. A fixed matmul count could run too fast on future/higher-compute NPUs and
#    cause false failures on the do_sync=False control; calibrating once per
#    device via NPU Event hardware timing keeps the workload near ~100 ms
#    across 910B, 950DT, and faster chips without being skewed by host CPU jitter.
# 3. 100 ms leaves ~100x margin over cached graph launch (<1 ms) against host
#    CI scheduling pauses while keeping total probe overhead around ~1.3 s.
_WORKER_BUSY_MS = 100
_WORKER_MATMUL_DIM = 4096
_WORKER_MAX_ITERS = 256


@unittest.skipUnless(torch.npu.is_available(), "requires NPU")
@unittest.skipUnless(importlib.util.find_spec("triton"), "requires triton-ascend")
class TestNpuDeviceSynchronize(TestCase):
    # Maps device_index -> calibrated matmul iteration count (int only; does
    # not retain any NPU tensors across tests).
    _worker_iters_cache = {}

    # Scenario: Implicit current-device wait on a non-zero NPU card.
    # Because this PR's Dynamo handler takes over compile-time device-index
    # resolution for synchronize(), we explicitly switch to the last visible
    # card (non-zero on multi-NPU hosts) and test both synchronize() (None)
    # and synchronize(torch.device("npu")). Expected: the handler follows the
    # active card rather than defaulting to card 0, and preserves the runtime
    # wait instead of losing it during AOT make_fx re-tracing.
    def test_synchronize_waits_for_independent_stream(self):
        self.addCleanup(torch.npu.set_device, torch.npu.current_device())
        torch.npu.set_device(torch.npu.device_count() - 1)
        for device in (None, torch.device("npu")):
            with self.subTest(device=device):
                self.check_synchronize_waits(device)

    # Scenario: Explicit cross-device synchronization.
    # From the caller's current device, calls synchronize(device=target) for a
    # different NPU card. Expected: the worker stream on `target` finishes
    # before return, and the caller's current_device() remains unchanged.
    @unittest.skipIf(torch.npu.device_count() < 2, "requires two NPUs")
    def test_synchronize_waits_for_other_device(self):
        self.addCleanup(torch.npu.set_device, torch.npu.current_device())
        target = (torch.npu.current_device() + 1) % torch.npu.device_count()
        # Positional form of torch.device(type="npu", index=target)
        self.check_synchronize_waits(torch.device("npu", target))

    # Scenario: Direct utils submodule call paths
    # (torch_npu.npu.utils.synchronize and torch.npu.utils.synchronize).
    # Without dedicated trace rules and handler binding, calling the utils
    # entry directly can inline into torch._utils._get_device_index (marked
    # Skip) and fail under fullgraph=True. Expected: compiles as a full graph
    # and preserves the runtime wait just like torch.npu.synchronize().
    def test_utils_synchronize_waits_for_independent_stream(self):
        for sync_fn in (
            torch_npu.npu.utils.synchronize,
            torch.npu.utils.synchronize,
        ):
            with self.subTest(sync_fn=f"{sync_fn.__module__}.{sync_fn.__name__}"):
                self.check_synchronize_waits(sync_fn=sync_fn)

    # Scenario: Implicit no-argument synchronize() inside a cross-device stream
    # context (caller enters on card 0, enters `with torch.npu.stream(card_1)`).
    # Why this expectation:
    # - In eager NPU, entering a card-1 stream switches the active device to
    #   card 1, so no-arg synchronize() waits on card 1.
    # - During Dynamo tracing, `with stream(...)` only emits a set_stream FX
    #   node and does not switch the tracing thread's device (still 0).
    # - The handler must therefore read the top of tx.symbolic_stream_state
    #   to emit synchronize_device("npu", 1), finishing card 1's worker stream
    #   while leaving the caller's current device restored to 0 on exit.
    @unittest.skipIf(torch.npu.device_count() < 2, "requires two NPUs")
    def test_synchronize_waits_on_current_device_inside_stream_context(self):
        self.addCleanup(torch.npu.set_device, torch.npu.current_device())
        torch.npu.set_device(0)
        x = torch.ones(64, device="npu:0")
        y = torch.ones(64, device="npu:1")
        side_stream = torch.npu.Stream(device=1)
        worker = torch.npu.Stream(device=1)

        def run(x, y, stream, *, do_sync):
            prefix = x + 1
            with torch.npu.stream(stream):
                if do_sync:
                    torch.npu.synchronize()
                result = y * 2
            return prefix, result

        self.check_event_wait(run, (x, y, side_stream), worker)

    # Scenario: Caller switches current_device() outside the graph (0 -> 1 -> 0)
    # while reusing the exact same compiled function and npu:0 input tensor.
    # Why this expectation:
    # - The input tensor's shape, dtype, and device never change, so only the
    #   EQUALS_MATCH guard on torch_npu.npu.current_device() distinguishes
    #   calls on card 0 vs card 1.
    # - If the guard is missing or broken, calling on card 1 would reuse card
    #   0's cached graph and wait on card 0, leaving workers[1] incomplete
    #   (end.query() == False). Passing 0 -> 1 -> 0 confirms recompilation
    #   creates a card-1 graph and switching back safely reuses card 0.
    @unittest.skipIf(torch.npu.device_count() < 2, "requires two NPUs")
    def test_synchronize_waits_after_caller_changes_device(self):
        self.addCleanup(torch.npu.set_device, torch.npu.current_device())
        torch.npu.set_device(0)
        x = torch.ones(64, device="npu:0")
        expected = (x + 1) * 2
        workers = [torch.npu.Stream(device=i) for i in range(2)]

        def run(value):
            prefix = value + 1
            torch.npu.synchronize()
            return prefix * 2

        compiled = torch.compile(
            run, fullgraph=True, options={"npu_backend": "triton_experimental"}
        )
        for caller in (0, 1, 0):
            with self.subTest(caller=caller):
                torch.npu.set_device(caller)
                # Warm up before event probing; restore caller device afterward
                # so this test does not depend on #50046 (first-compile DeviceGuard).
                self.assertEqual(compiled(x), expected)
                torch.npu.set_device(caller)
                self.check_worker_event(
                    compiled, (x,), {}, expected, workers[caller], expect_done=True
                )

    # Helper: Builds a minimal `x + 1 -> sync -> x * 2` graph for a given
    # device argument and synchronize entry point.
    def check_synchronize_waits(self, device=None, *, sync_fn=None):
        worker = torch.npu.Stream(device=device)
        x = torch.ones(64, device="npu")

        def run(value, *, do_sync):
            prefix = value + 1
            if do_sync:
                if sync_fn is not None:
                    sync_fn(device)
                elif device is None:
                    torch.npu.synchronize()
                else:
                    torch.npu.synchronize(device=device)
            return prefix * 2

        self.check_event_wait(run, (x,), worker)

    # Helper: Compiles `fn(*inputs, do_sync=...)` with fullgraph=True +
    # triton_experimental and runs paired controls:
    # - do_sync=False: skips synchronize() inside `fn`, so `end.query()` must
    #   still be False upon return (proving the worker workload is long enough).
    # - do_sync=True: calls synchronize() inside `fn`, so `end.query()` must
    #   already be True upon return (proving the compiled sync actually waited).
    def check_event_wait(self, fn, inputs, worker):
        caller = torch.npu.current_device()
        expected = fn(*inputs, do_sync=False)
        compiled = torch.compile(
            fn, fullgraph=True, options={"npu_backend": "triton_experimental"}
        )
        for do_sync in (False, True):
            with self.subTest(do_sync=do_sync):
                kwargs = {"do_sync": do_sync}
                # Warm up to test the cached compiled graph rather than trace-time execution.
                self.assertEqual(compiled(*inputs, **kwargs), expected)
                torch.npu.set_device(caller)
                self.check_worker_event(
                    compiled,
                    inputs,
                    kwargs,
                    expected,
                    worker,
                    expect_done=do_sync,
                )

    # Helper: Calibrates (once per device) how many float32 matmul iterations
    # keep the target NPU busy for ~_WORKER_BUSY_MS milliseconds.
    # Uses NPU Event hardware timing inside `with torch.npu.device(device)` so
    # calibration measures pure device time on the target card (unaffected by
    # host CPU jitter) and frees the temporary matrices immediately on return.
    @classmethod
    def _get_worker_iters(cls, device):
        iters = cls._worker_iters_cache.get(device.index)
        if iters is not None:
            return iters

        with torch.npu.device(device):
            a = torch.ones(
                (_WORKER_MATMUL_DIM, _WORKER_MATMUL_DIM),
                device=device,
                dtype=torch.float32,
            )
            out = torch.empty_like(a)
            # Warm up matmul kernels before timing so first-launch overhead does
            # not inflate elapsed_ms and underestimate `iters`.
            torch.matmul(a, a, out=out)
            torch.npu.synchronize(device)

            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            torch.matmul(a, a, out=out)
            end.record()
            end.synchronize()
            elapsed_ms = max(start.elapsed_time(end), 0.05)

        iters = max(
            1, min(_WORKER_MAX_ITERS, int(_WORKER_BUSY_MS / elapsed_ms) + 1)
        )
        cls._worker_iters_cache[device.index] = iters
        return iters

    # Helper: Enqueues async work + an Event marker on an independent worker
    # stream, verifies the event is still pending right before calling the
    # compiled function, checks `end.query()` immediately upon return, and
    # verifies the caller's current device and computed tensor values.
    def check_worker_event(
        self, compiled, args, kwargs, expected, worker, *, expect_done
    ):
        caller = torch.npu.current_device()
        # Calibrate before queueing work on `worker` so first-call calibration
        # does not consume part of the worker's busy window.
        iters = self._get_worker_iters(worker.device)
        # Allocate fresh local matrices (freed after this probe). Writing
        # `a @ a` into `out` each iteration avoids numeric overflow and
        # per-iteration allocation overhead.
        a = torch.ones(
            (_WORKER_MATMUL_DIM, _WORKER_MATMUL_DIM),
            device=worker.device,
            dtype=torch.float32,
        )
        out = torch.empty_like(a)
        # `worker` executes enqueued ops in strict FIFO order on the NPU.
        # `end.record()` enqueues a non-blocking marker behind the matmul loop;
        # the NPU flips `end` to completed only after all prior ops on `worker`
        # finish, while `end.query()` immediately polls that status without
        # blocking the CPU.
        end = torch.npu.Event()
        with torch.npu.stream(worker):
            for _ in range(iters):
                torch.matmul(a, a, out=out)
            end.record()
        try:
            self.assertFalse(end.query(), "worker completed before the call")
            result = compiled(*args, **kwargs)
            self.assertEqual(
                end.query(), expect_done, "unexpected state of the worker event"
            )
            self.assertEqual(torch.npu.current_device(), caller)
        finally:
            end.synchronize()
        self.assertEqual(result, expected)


if __name__ == "__main__":
    run_tests()
