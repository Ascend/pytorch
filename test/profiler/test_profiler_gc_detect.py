import gc
import os
import struct
import tempfile
from itertools import count
from pathlib import Path
from unittest.mock import patch

from torch_npu.profiler import _profiler_gc_detect as detect
from torch_npu.testing.testcase import TestCase, run_tests


class TestProfGCDetector(TestCase):
    def setUp(self):
        super().setUp()
        if gc.isenabled():
            gc.disable()
            self.addCleanup(gc.enable)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.addCleanup(detect._stop_aclprof_gc)

    @staticmethod
    def records(path):
        return list(struct.iter_unpack("<3Q", path.read_bytes()))

    def test_aclprof_streams_and_isolates_gc_records(self):
        a, b = self.root / "a" / "FRAMEWORK", self.root / "b" / "FRAMEWORK"
        for framework in (a, b):
            framework.mkdir(parents=True)
        file_a, file_b = (path / "torch.gc_record" for path in (a, b))
        callbacks = list(gc.callbacks)
        with (
            patch.object(detect, "_get_syscnt_enable", return_value=True),
            patch.object(detect, "_get_syscnt", side_effect=count(100, 10)),
            patch.object(detect, "_get_monotonic", return_value=1),
        ):
            detect._start_aclprof_gc(str(a))
            self.assertEqual(len(gc.callbacks), len(callbacks) + 1)
            for batch in range(2):
                for _ in range(256):
                    gc.collect(0)
                self.assertEqual(self.records(file_a), [
                    (os.getpid(), 100 + i * 20, 110 + i * 20) for i in range((batch + 1) * 256)
                ])
            for _ in range(3):
                gc.collect(0)
            self.assertEqual(len(self.records(file_a)), 512)
            detect._stop_aclprof_gc()
            self.assertEqual(self.records(file_a)[-1], (os.getpid(), 10380, 10390))
            self.assertEqual(len(self.records(file_a)), 515)
            self.assertEqual(gc.callbacks, callbacks)
            saved = file_a.read_bytes()

            detect._start_aclprof_gc(str(b))
            self.assertEqual(len(gc.callbacks), len(callbacks) + 1)
            gc.collect(0)
            self.assertFalse(file_b.exists())
            detect._stop_aclprof_gc()
            self.assertEqual(self.records(file_b), [(os.getpid(), 10400, 10410)])
            gc.collect(0)
            self.assertEqual(file_a.read_bytes(), saved)
            self.assertEqual(self.records(file_b), [(os.getpid(), 10400, 10410)])
            self.assertEqual(gc.callbacks, callbacks)

    def test_legacy_keeps_threshold_and_writes_at_stop(self):
        output = self.root / "torch.gc_record"
        with (
            patch.object(detect, "_get_syscnt_enable", return_value=True),
            patch.object(detect, "_get_syscnt", side_effect=[100, 200, 300]),
            patch.object(detect, "_get_monotonic", side_effect=[0, 999_999, 1_000_000, 2_000_000]),
            patch.object(detect.ProfilerPathManager, "get_fwk_path", return_value=str(self.root)),
        ):
            detector = detect.ProfGCDetector(1)
            detector.start()
            try:
                gc.collect(0)
                gc.collect(0)
                self.assertFalse(output.exists())
            finally:
                detector.stop()
        self.assertEqual(self.records(output), [(os.getpid(), 200, 300)])


if __name__ == "__main__":
    run_tests()
