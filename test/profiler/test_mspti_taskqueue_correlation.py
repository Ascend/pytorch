"""Unit tests for MSPTI CPU-to-NPU trace attribution.

Synthetic traces require no NPU or MSPTI runtime.
Hardware integration cases are maintained separately for msprof ST.
"""

import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ITERATIONS = 20
OPERATIONS = (("MatMulV2", "aclnnMatmul"),
              ("Add", "aclnnAdd"),
              ("ReduceSum", "aclnnReduceSum"))


def _trace_events(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["traceEvents"]


def _position(event):
    return event.get("pid"), event.get("tid"), event.get("ts")


def _flow_audit(events):
    """Check all ac2g flows, not just those tied to expected kernel prefixes."""
    kernels = [e for e in events if e.get("cat") == "kernel"]
    starts = [e for e in events if e.get("cat") == "ac2g" and e.get("ph") == "s"]
    finishes = [e for e in events if e.get("cat") == "ac2g" and e.get("ph") == "f"]
    failures = []
    starts_by_id = Counter(str(e.get("id")) for e in starts)
    finishes_by_id = Counter(str(e.get("id")) for e in finishes)
    if set(starts_by_id) != set(finishes_by_id):
        failures.append("unmatched ac2g flow start/finish IDs")
    if any(n != 1 for n in starts_by_id.values()):
        failures.append("duplicate ac2g flow start IDs")
    # A single CPU launch can legitimately generate several NPU kernels. In
    # that case there is one start but multiple finishes with the same ID.

    # Kernel and flow-finish events have the same device lane/time position.
    kernel_positions = Counter(map(_position, kernels))
    finish_positions = Counter(map(_position, finishes))
    if kernel_positions != finish_positions:
        failures.append("orphan kernel or ac2g finish event")
    finish_at_position = defaultdict(list)
    for finish in finishes:
        finish_at_position[_position(finish)].append(finish)
    return failures, starts_by_id, finish_at_position


def _index_cpu_launches(cpus, cpu_names, iterations, failures):
    launches = {}
    for cpu_name in cpu_names:
        cpu_ops = sorted((e for e in cpus if e.get("name") == cpu_name), key=lambda e: e["ts"])
        if len(cpu_ops) != iterations:
            failures.append(f"{cpu_name}: expected {iterations} CPU launches, got {len(cpu_ops)}")
        for ordinal, cpu in enumerate(cpu_ops):
            args = cpu.get("args")
            identifier = args.get("External id") if isinstance(args, dict) else None
            if identifier is None:
                failures.append(f"{cpu_name}#{ordinal}: missing External id")
                continue
            identifier = str(identifier)
            if identifier in launches:
                failures.append(f"duplicate CPU External id {identifier}")
            launches[identifier] = (cpu_name, ordinal)
    return launches


def _linked_ordinal(kernel, cpu_name, launches, starts_by_id, finish_at_position, failures, label):
    landed = finish_at_position.get(_position(kernel), [])
    if len(landed) != 1:
        failures.append(f"{label}: expected one ac2g finish, got {len(landed)}")
        return None
    flow_id = str(landed[0].get("id"))
    if starts_by_id[flow_id] != 1:
        failures.append(f"{label}: missing/duplicate start for flow {flow_id}")
        return None
    name, ordinal = launches.get(flow_id, (None, None))
    if name != cpu_name:
        failures.append(f"{label}: flow {flow_id} points to {name!r} instead of {cpu_name}")
        return None
    return ordinal


def audit_trace(path, iterations=ITERATIONS):
    """Check exact attribution for the deterministic single-stream fixture.

    Missing or ambiguous kernel records are inconclusive, not a PASS.
    """
    events = _trace_events(path)
    cpus = [e for e in events if e.get("cat") == "cpu_op"]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    failures, starts_by_id, finish_at_position = _flow_audit(events)
    launches = _index_cpu_launches(cpus, (name for _, name in OPERATIONS), iterations, failures)

    for prefix, cpu_name in OPERATIONS:
        device_ops = sorted(
            (e for e in kernels if e.get("name", "").split("_", 1)[0] == prefix),
            key=lambda e: e["ts"],
        )
        if len(device_ops) < iterations:
            failures.append(
                f"{prefix}: inconclusive incomplete trace "
                f"({len(device_ops)}/{iterations} kernels)"
            )
        if not device_ops:
            continue
        observed_ordinals = []
        for idx, kernel in enumerate(device_ops):
            ordinal = _linked_ordinal(kernel, cpu_name, launches, starts_by_id,
                                      finish_at_position, failures, f"{prefix} kernel#{idx}")
            if ordinal is not None:
                observed_ordinals.append(ordinal)
        if not observed_ordinals:
            continue
        if len(device_ops) <= iterations and len(set(observed_ordinals)) != len(observed_ordinals):
            failures.append(f"{prefix}: duplicate CPU launch in incomplete/one-to-one trace (indeterminate)")
        # Require consecutive ordinals even when one launch emits multiple kernels.
        last = -1
        for ordinal in observed_ordinals:
            if ordinal < last or ordinal > last + 1:
                failures.append(f"{prefix}: non-prefix kernel-to-CPU ordering (indeterminate)")
                break
            last = ordinal
        if last != iterations - 1:
            failures.append(f"{prefix}: incomplete CPU launch coverage (indeterminate)")
    return failures


def audit_multidevice_trace(path, iterations=ITERATIONS, allow_previous_reduce=False):
    """Require complete per-device captures and correct CPU-to-kernel flows."""
    events = _trace_events(path)
    if allow_previous_reduce:
        # Only the previous recording submits ReduceSum. A late kernel may
        # be present in the new recording, but must not acquire a new flow.
        stale_positions = {
            (e.get("pid"), e.get("tid"), e.get("ts"))
            for e in events
            if e.get("cat") == "kernel" and e.get("name", "").split("_", 1)[0] == "ReduceSum"
        }
        if any(
            e.get("cat") == "ac2g" and e.get("ph") == "f"
            and _position(e) in stale_positions
            for e in events
        ):
            return ["previous-session ReduceSum has a flow in the new session"]
        # Do not exempt any other kernel or flow from the strict audit.
        events = [
            e for e in events
            if not (e.get("cat") == "kernel" and e.get("name", "").split("_", 1)[0] == "ReduceSum")
        ]
    failures, starts_by_id, finish_at_position = _flow_audit(events)
    cpus = [e for e in events if e.get("cat") == "cpu_op"]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    # MSPTI exports device IDs as trace process IDs in this fixture.
    expected = {0: ("MatMulV2", "aclnnMatmul"),
                1: ("Add", "aclnnAdd")}
    total_expected = len(expected) * iterations
    launches = _index_cpu_launches(cpus, (name for _, name in expected.values()), iterations, failures)

    if sum(starts_by_id.values()) != total_expected:
        failures.append(f"expected {total_expected} ac2g starts, got {sum(starts_by_id.values())}")
    n_finishes = sum(map(len, finish_at_position.values()))
    if n_finishes != total_expected:
        failures.append(f"expected {total_expected} ac2g finishes, got {n_finishes}")
    if len(kernels) != total_expected:
        failures.append(f"expected {total_expected} total kernels, got {len(kernels)}")

    for device, (prefix, cpu_name) in expected.items():
        device_kernels = [e for e in kernels if e.get("pid") == device]
        if len(device_kernels) != iterations:
            failures.append(f"npu:{device}: expected {iterations} kernels, got {len(device_kernels)}")
        named = [e for e in device_kernels if e.get("name", "").startswith(prefix)]
        if len(named) != iterations:
            failures.append(f"npu:{device}: expected {iterations} {prefix} kernels, got {len(named)}")
        for kernel in device_kernels:
            _linked_ordinal(kernel, cpu_name, launches, starts_by_id, finish_at_position,
                            failures, f"npu:{device} kernel at {_position(kernel)}")
    unexpected = {e.get("pid") for e in kernels} - set(expected)
    if unexpected:
        failures.append(f"kernels on unexpected device lanes: {sorted(map(str, unexpected))}")
    return failures


class TestTraceAuditor(unittest.TestCase):
    """Synthetic cases verify correctness without relying on CANN flush timing."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "trace.json"

    def _audit(self, events, auditor=audit_trace, **kwargs):
        self.path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
        return auditor(self.path, iterations=2, **kwargs)

    def _trace(self, omit_last_reduce=False, omit_first_matmul=False,
               wrong_cpu=False, wrong_ordinal=False):
        events = []
        cpu_id = 0
        for prefix, cpu_name in OPERATIONS:
            for i in range(2):
                cpu_id += 1
                events.append({"cat": "cpu_op", "name": cpu_name,
                               "ts": 10 * cpu_id,
                               "args": {"External id": cpu_id}})
                if ((omit_last_reduce and prefix == "ReduceSum" and i == 1)
                        or (omit_first_matmul and prefix == "MatMulV2" and i == 0)):
                    continue
                linked_id = cpu_id
                if wrong_cpu and i == 0 and prefix in ("Add", "ReduceSum"):
                    linked_id += 2 if prefix == "Add" else -2
                if wrong_ordinal and prefix == "MatMulV2":
                    linked_id = 3 - cpu_id  # Swap IDs without duplicating a flow start.
                ts = 100 + 10 * cpu_id
                events.extend([
                    {"cat": "kernel", "name": prefix + "_kernel", "pid": 9,
                     "tid": 10, "ts": ts},
                    {"cat": "ac2g", "ph": "s", "id": linked_id,
                     "pid": 1, "tid": 1, "ts": ts},
                    {"cat": "ac2g", "ph": "f", "id": linked_id,
                     "pid": 9, "tid": 10, "ts": ts},
                ])
        return events

    def _add_kernels(self, events, prefix, count):
        kernel = next(
            e for e in events
            if e.get("cat") == "kernel" and e.get("name", "").startswith(prefix)
        )
        finish = next(
            e for e in events
            if e.get("cat") == "ac2g" and e.get("ph") == "f" and _position(e) == _position(kernel)
        )
        for offset in range(1, count + 1):
            timestamp = kernel["ts"] + offset
            events.extend([dict(kernel, ts=timestamp), dict(finish, ts=timestamp)])

    def test_missing_tail_is_inconclusive(self):
        failures = self._audit(self._trace(omit_last_reduce=True))
        self.assertTrue(any("inconclusive" in f for f in failures))

    def test_wrong_cpu_type_is_detected(self):
        failures = self._audit(self._trace(wrong_cpu=True))
        self.assertTrue(any("points to" in f for f in failures))

    def test_missing_early_kernel_cannot_be_certified(self):
        self.assertNotEqual(self._audit(self._trace(omit_first_matmul=True)), [])

    def test_wrong_same_type_ordinal_is_detected(self):
        failures = self._audit(self._trace(wrong_ordinal=True))
        self.assertTrue(any("non-prefix kernel-to-CPU ordering" in f for f in failures))

    def test_orphan_ac2g_start_is_detected(self):
        events = self._trace()
        events.append({"cat": "ac2g", "ph": "s", "id": 900})
        self.assertNotEqual(self._audit(events), [])

    def test_orphan_ac2g_finish_is_detected(self):
        events = self._trace()
        events.append({"cat": "ac2g", "ph": "f", "id": 900})
        self.assertNotEqual(self._audit(events), [])

    def test_duplicate_flow_id_is_detected(self):
        events = self._trace()
        flow = next(e for e in events if e.get("cat") == "ac2g")
        events.append(dict(flow))
        self.assertNotEqual(self._audit(events), [])

    def test_multiple_kernels_from_one_cpu_launch(self):
        events = self._trace()
        self._add_kernels(events, "MatMulV2", 1)
        self.assertEqual(self._audit(events), [])

    def test_extra_kernels_cannot_mask_missing_cpu_launch(self):
        events = self._trace(omit_last_reduce=True)
        self._add_kernels(events, "ReduceSum", 2)
        self.assertNotEqual(self._audit(events), [])

    def test_wrong_link_even_with_missing_tail(self):
        failures = self._audit(self._trace(omit_last_reduce=True, wrong_cpu=True))
        self.assertTrue(any("inconclusive" in f for f in failures))
        self.assertTrue(any("points to" in f for f in failures))

    def test_unmatched_kernel_position_is_detected(self):
        events = self._trace()
        kernel = next(e for e in events if e.get("cat") == "kernel")
        kernel["ts"] += 1
        self.assertNotEqual(self._audit(events), [])

    def _multidevice_trace(self, iterations=2):
        events = []
        for device, prefix, cpu_name in ((0, "MatMulV2", "aclnnMatmul"),
                                         (1, "Add", "aclnnAdd")):
            for i in range(iterations):
                flow_id = 100 * (device + 1) + i
                ts = 1000 * (device + 1) + i
                events.extend([
                    {"cat": "cpu_op", "name": cpu_name, "ts": ts - 10,
                     "args": {"External id": flow_id}},
                    {"cat": "kernel", "name": prefix + "_kernel", "pid": device,
                     "tid": 42 + device, "ts": ts},
                    {"cat": "ac2g", "ph": "s", "id": flow_id,
                     "pid": 99, "tid": 1, "ts": ts - 5},
                    {"cat": "ac2g", "ph": "f", "id": flow_id,
                     "pid": device, "tid": 42 + device, "ts": ts},
                ])
        return events

    def test_multidevice_complete_trace_passes(self):
        self.assertEqual(self._audit(self._multidevice_trace(), audit_multidevice_trace), [])

    def test_multidevice_restart_allows_unlinked_previous_kernel(self):
        events = self._multidevice_trace()
        events.append({"cat": "kernel", "name": "ReduceSum_kernel",
                       "pid": 0, "tid": 42, "ts": 900})
        self.assertEqual(self._audit(events, audit_multidevice_trace, allow_previous_reduce=True), [])
        self.assertNotEqual(self._audit(events, audit_multidevice_trace), [])

    def test_multidevice_restart_rejects_linked_previous_kernel(self):
        events = self._multidevice_trace()
        events.extend([
            {"cat": "kernel", "name": "ReduceSum_kernel", "pid": 0, "tid": 42, "ts": 900},
            {"cat": "ac2g", "ph": "f", "id": 100, "pid": 0, "tid": 42, "ts": 900},
        ])
        self.assertNotEqual(self._audit(events, audit_multidevice_trace, allow_previous_reduce=True), [])

    def test_multidevice_missing_kernel_and_flow_fails(self):
        events = [e for e in self._multidevice_trace() if e.get("id") != 201 and
                  not (e.get("cat") == "kernel" and e.get("pid") == 1 and e.get("ts") == 2001)]
        self.assertNotEqual(self._audit(events, audit_multidevice_trace), [])

    def test_multidevice_wrong_device_lane_fails(self):
        events = self._multidevice_trace()
        for e in events:
            if e.get("pid") == 1 and e.get("ts") == 2000:
                e["pid"] = 0  # Move the kernel and its flow finish together.
        self.assertNotEqual(self._audit(events, audit_multidevice_trace), [])

    def test_multidevice_wrong_cpu_attribution_fails(self):
        events = self._multidevice_trace()
        for e in events:
            if e.get("cat") == "ac2g" and e.get("ph") == "f":
                if e["id"] == 100:
                    e["id"] = 200
                elif e["id"] == 200:
                    e["id"] = 100
        self.assertNotEqual(self._audit(events, audit_multidevice_trace), [])


if __name__ == "__main__":
    unittest.main()
