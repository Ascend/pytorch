# Owner(s): ["oncall: distributed"]

import json
import os
import tempfile

import torch_npu  # noqa: F401 - registers the NPU device type
from torch.testing._internal.common_utils import run_tests, TestCase

from torch_npu.npu._npugraph_utils import _align_trace, _merge_stream_active, align_trace_json


def _slice(name, tid, ts, dur, task_id, task_type="KERNEL_AIVEC", stream_id=12, extra_args=None):
    args = {"Model Id": 48, "Stream Id": stream_id, "Task Id": task_id, "Task Type": task_type}
    if extra_args:
        args.update(extra_args)
    return {
        "name": name,
        "pid": "1321255 ACL Graph",
        "tid": tid,
        "ts": ts,
        "dur": dur,
        "ph": "X",
        "args": args,
    }


def _metadata(tid):
    return {
        "name": "thread_sort_index",
        "ph": "M",
        "pid": "1321255 ACL Graph",
        "tid": tid,
        "args": {"sort_index": 0},
    }


class TestAlignTrace(TestCase):
    def _write_and_align(self, events):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "trace.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(events, f)
        out = os.path.join(tmp.name, "trace.aligned.json")
        align_trace_json(path, out)
        with open(out, "r", encoding="utf-8") as f:
            return json.load(f)

    def test_metadata_events_survive_alignment(self):
        events = [
            _metadata("model48_stream12"),
            _slice("TransData_590f1d85338b713b7f233f6be19a00e8_high_performance_2000001003",
                   "model48_stream12", 0, 9.5, 0),
            _slice("Relu_5c5e58e043224cccf51a06108010ae13_high_performance_210000000",
                   "model48_stream12", 10, 9.5, 1),
            _slice("NOTIFY_RECORD", "model48_stream12", 20, 4.5, 2, task_type="NOTIFY_RECORD"),
        ]

        aligned = self._write_and_align(events)

        meta = [e for e in aligned if e.get("ph") == "M"]
        self.assertEqual(len(meta), 1)
        self.assertEqual(meta[0]["name"], "thread_sort_index")
        self.assertNotIn("ts", meta[0])
        self.assertNotIn("dur", meta[0])
        slices = sorted((e for e in aligned if e.get("ph") == "X"), key=lambda e: e["ts"])
        self.assertEqual(len(slices), 3)
        self.assertEqual(slices[0]["ts"], 0.0)
        gaps = {round(slices[i + 1]["ts"] - slices[i]["ts"] - slices[i]["dur"], 6) for i in range(len(slices) - 1)}
        self.assertEqual(gaps, {0.2})
        self.assertEqual(
            [e["name"] for e in slices],
            ["TransData_high_performance", "Relu_high_performance", "NOTIFY_RECORD"],
        )

    def test_cross_stream_pair_alignment_keeps_metadata(self):
        events = [
            _metadata("stream0"),
            _metadata("stream1"),
            _slice("EVENT_RECORD_7", "stream0", 0, 5.0, 0, task_type="KERNEL_AIVEC", stream_id=0),
            _slice("Add_233851a3505389e43928a8bba133a74d_high_performance_210000000",
                   "stream0", 10, 3.0, 1, stream_id=0),
            _slice("EVENT_WAIT_7", "stream1", 0, 2.0, 0, task_type="KERNEL_AIVEC", stream_id=1),
            _slice("Mul_233851a3505389e43928a8bba133a74d_high_performance_210000000",
                   "stream1", 10, 2.0, 1, stream_id=1),
        ]

        aligned = self._write_and_align(events)

        meta = [e for e in aligned if e.get("ph") == "M"]
        self.assertEqual(len(meta), 2)
        for m in meta:
            self.assertNotIn("ts", m)
            self.assertNotIn("dur", m)
        record = next(e for e in aligned if e["name"] == "EVENT_RECORD_7")
        wait = next(e for e in aligned if e["name"] == "EVENT_WAIT_7")
        self.assertEqual(wait["ts"] + wait["dur"], record["ts"] + record["dur"])
        follow = next(e for e in aligned if e["name"] == "Mul_high_performance")
        self.assertEqual(follow["ts"], wait["ts"] + wait["dur"] + 0.2)
        flows = [e for e in aligned if e.get("name") == "PAIR_7"]
        self.assertEqual({e.get("ph") for e in flows}, {"s", "f"})

    def test_stream_active_merge_keeps_metadata(self):
        events = [
            _metadata("stream1"),
            _slice("Add_233851a3505389e43928a8bba133a74d_high_performance_210000000",
                   "stream1", 0, 2.0, 0, stream_id=1),
            _slice("STREAM_ACTIVE", "stream0", 0, 1.0, 0, task_type="STREAM_ACTIVE", stream_id=0,
                   extra_args={"Active Stream Id": 1}),
            _slice("Mul_233851a3505389e43928a8bba133a74d_high_performance_210000000",
                   "stream0", 10, 2.0, 1, stream_id=0),
        ]

        merged, moved = _merge_stream_active(events)

        self.assertEqual(moved, [("stream1", "stream0")])
        meta = [e for e in merged if e.get("ph") == "M"]
        self.assertEqual(len(meta), 1)
        self.assertEqual(meta[0]["tid"], "stream1")
        self.assertNotIn("ts", meta[0])
        self.assertNotIn("dur", meta[0])
        moved_slice = next(e for e in merged if e["name"].startswith("Add"))
        self.assertEqual(moved_slice["tid"], "stream0")
        self.assertEqual(moved_slice["args"]["Stream Id"], 0)

        aligned, _, _ = _align_trace(merged)
        meta_after = [e for e in aligned if e.get("ph") == "M"]
        self.assertEqual(len(meta_after), 1)
        self.assertNotIn("ts", meta_after[0])


if __name__ == "__main__":
    run_tests()
