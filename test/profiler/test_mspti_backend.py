"""
mspti backend test.

Drives the libkineto PrivateUse1 plugin via torch.profiler. Device operators
export with bare names (matching torch.profiler GPU output), the NPU lane sorts
below the CPU lane, and no Runtime events or ac2g arrows are synthesized.
"""

import ctypes
import glob
import json
import os
import sys
import tempfile
import unittest

sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != os.getcwd()]

import torch  # noqa: E402
import torch_npu  # noqa: E402,F401  # registers the Ascend PrivateUse1 backend


def _workload(device, steps=20):
    import torch.nn as nn
    model = nn.Sequential(nn.Linear(512, 4096), nn.ReLU(), nn.Linear(4096, 512)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.MSELoss()
    x = torch.randn(256, 512, device=device)
    y = torch.randn(256, 512, device=device)
    for _ in range(steps):
        opt.zero_grad()
        crit(model(x), y).backward()
        opt.step()
    torch.npu.synchronize()


def _profile(steps=20, activities=None):
    from torch.profiler import profile, ProfilerActivity
    device = torch.device("npu:0")
    if activities is None:
        activities = [ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]
    _workload(device, steps=3)
    acl = ctypes.CDLL("libascendcl.so")
    buf = torch.empty(4096, dtype=torch.uint8, device=device)
    size = ctypes.c_size_t(buf.numel())
    stream = ctypes.c_void_p(torch.npu.current_stream(device).npu_stream)
    with profile(activities=activities) as prof:
        ret = acl.aclrtMemsetAsync(ctypes.c_void_p(buf.data_ptr()), size, 7, size, stream)
        if ret != 0:
            raise RuntimeError(f"aclrtMemsetAsync failed with error {ret}")
        with torch.profiler.record_function("mspti_user_scope"):
            buf.add_(1)
        _workload(device, steps=steps)
    return _export_events(prof)


def _export_events(prof):
    with tempfile.TemporaryDirectory(prefix="mspti_") as tmpdir:
        path = os.path.join(tmpdir, "trace.json")
        prof.export_chrome_trace(path)
        with open(path) as fh:
            data = json.load(fh)
    return data.get("traceEvents", data) if isinstance(data, dict) else data


def _of_cat(events, cat):
    return [e for e in events if isinstance(e, dict) and str(e.get("cat", "")).lower() == cat]


@unittest.skipUnless(torch.npu.is_available(), "NPU not available")
class TestMsptiBackend(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.events = _profile(steps=20)
        cls.kernels = _of_cat(cls.events, "kernel")

    def test_device_kernels_emitted(self):
        self.assertGreater(len(self.kernels), 0, "backend emitted no device kernels")

    def test_kernel_args_metadata(self):
        typed = [e for e in self.kernels
                 if isinstance(e.get("args"), dict)
                 and "type" in e["args"] and "streamId" in e["args"]]
        self.assertGreater(len(typed), 0, "kernel args missing type/streamId")

    def test_no_mspti_prefix(self):
        prefixed = [e for e in self.events
                    if isinstance(e, dict) and str(e.get("name", "")).startswith("mspti::")]
        self.assertEqual(prefixed, [], "activity names must not carry the 'mspti::' prefix")

    def test_device_lane_sorts_below_cpu(self):
        sort_idx = {e.get("pid"): e.get("args", {}).get("sort_index") for e in self.events
                    if isinstance(e, dict) and e.get("name") == "process_sort_index"}
        kernel_pids = {e.get("pid") for e in self.kernels}
        cpu_pids = {e.get("pid") for e in _of_cat(self.events, "cpu_op")}
        self.assertTrue(kernel_pids and cpu_pids)
        cann_pids = {e["pid"] for e in _of_cat(self.events, "privateuse1_runtime")}
        self.assertTrue(cann_pids)
        for pid in cann_pids:
            self.assertGreater(sort_idx[pid], max(sort_idx[cp] for cp in cpu_pids))
            self.assertLess(sort_idx[pid], min(sort_idx[kp] for kp in kernel_pids))
        for kp in kernel_pids:
            for cp in cpu_pids:
                self.assertGreater(sort_idx.get(kp, 0), sort_idx.get(cp, 0),
                                   "NPU lane must sort below CPU lane")

    def test_no_synthetic_runtime_or_flows(self):
        from torch.profiler import ProfilerActivity
        device_only = _profile(steps=3, activities=[ProfilerActivity.PrivateUse1])
        for mode, events in (("cpu_and_npu", self.events), ("npu_only", device_only)):
            with self.subTest(mode=mode):
                kernel_pids = {e["pid"] for e in _of_cat(events, "kernel")}
                self.assertTrue(kernel_pids)
                runtime = _of_cat(events, "privateuse1_runtime")
                self.assertTrue(runtime)
                self.assertTrue(all("correlation" in e["args"] for e in runtime))
                self.assertFalse(_of_cat(events, "ac2g"))
                scopes = [e for e in _of_cat(events, "gpu_user_annotation") if e["name"] == "mspti_user_scope"]
                self.assertEqual(len(scopes), 1)
                self.assertIn(scopes[0]["pid"], kernel_pids)
                overhead = _of_cat(events, "overhead")
                if overhead:
                    self.assertEqual({(e["pid"], e["tid"]) for e in overhead}, {(-1, 0)})
                    self.assertTrue(any(e.get("name") == "process_name" and e["pid"] == -1
                                        and e["args"]["name"] == "MSPTI Overhead" for e in events))
                self.assertTrue(any(e["name"] == "aclrtMemsetAsync" for e in runtime))
                cann_pids = {e["pid"] for e in events if e.get("name") == "process_name"
                             and e["args"]["name"] == "CANN"}
                self.assertEqual({e["pid"] for e in runtime}, cann_pids)
                self.assertNotIn(os.getpid(), cann_pids)
                threads = {(e["pid"], e["tid"]): e["args"]["name"] for e in events
                           if e.get("name") == "thread_name"}
                if overhead:
                    self.assertEqual(threads[-1, 0], "Overhead")
                for pid, tid in {(e["pid"], e["tid"]) for e in runtime}:
                    self.assertEqual(threads[pid, tid], f"Thread {tid}")
                copies = _of_cat(events, "gpu_memcpy")
                self.assertTrue(any(e["name"] == "Memcpy HtoD" and e["args"]["bytes"] > 0
                                    and e["pid"] in kernel_pids for e in copies))
                fills = _of_cat(events, "gpu_memset")
                self.assertTrue(any(e["args"]["bytes"] == 4096 and e["args"]["value"] == 7
                                    and e["args"]["isAsync"] and e["tid"] == e["args"]["streamId"]
                                    and e["pid"] in kernel_pids for e in fills))

    def test_trace_timeline(self):
        ts = [e["ts"] for e in self.events
              if isinstance(e, dict) and isinstance(e.get("ts"), (int, float))]
        self.assertLess(max(ts) - min(ts), 60e6, "trace spans more than a minute")

    def test_every_schedule_cycle_collects(self):
        from torch.profiler import profile, schedule, ProfilerActivity
        device = torch.device("npu:0")
        repeat, holder = 2, {"n": 0}
        with tempfile.TemporaryDirectory(prefix="mspti_sched_") as outdir:
            def on_ready(prof):
                holder["n"] += 1
                prof.export_chrome_trace(os.path.join(outdir, "c%d.json" % holder["n"]))

            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
                         schedule=schedule(wait=1, warmup=1, active=3, repeat=repeat),
                         on_trace_ready=on_ready) as prof:
                for _ in range(repeat * 5):
                    _workload(device, steps=1)
                    prof.step()
            paths = sorted(glob.glob(os.path.join(outdir, "*.json")))
            self.assertEqual(len(paths), repeat)
            for path in paths:
                with open(path) as fh:
                    data = json.load(fh)
                events = data.get("traceEvents", data) if isinstance(data, dict) else data
                self.assertGreater(len(_of_cat(events, "kernel")), 0,
                                   "%s: no kernels; backend did not re-arm"
                                   % os.path.basename(path))


if __name__ == "__main__":
    unittest.main(verbosity=2)
