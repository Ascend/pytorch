import os
import tarfile
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch_npu
from torch_npu.profiler._kineto_config import _NPUExperimentalConfig
from torch_npu.profiler.profiler import tensorboard_trace_handler


class TestTensorboardTraceHandler(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.prof_path = os.path.join(
            self.temp_dir.name, "msprof_1784298_20260114085947065_ascend_pt"
        )
        os.mkdir(self.prof_path)
        framework_path = os.path.join(self.prof_path, "FRAMEWORK")
        output_path = os.path.join(self.prof_path, "ASCEND_PROFILER_OUTPUT")
        os.mkdir(framework_path)
        os.mkdir(output_path)
        with open(os.path.join(framework_path, "raw.bin"), "wb") as file:
            file.write(b"raw")
        with open(os.path.join(output_path, "trace_view.json"), "w", encoding="utf-8") as file:
            file.write("{}")
        success = Future()
        success.set_result(True)
        self.prof_if = SimpleNamespace(prof_path=self.prof_path, analyse=mock.Mock(return_value=[success]))
        self.prof_inst = SimpleNamespace(prof_if=self.prof_if)

    def test_default_does_not_create_archive(self):
        tensorboard_trace_handler(self.temp_dir.name)(self.prof_inst)

        self.prof_if.analyse.assert_called_once_with(async_mode=False)
        self.assertFalse(os.path.exists(f"{self.prof_path}.tar.gz"))
        self.assertTrue(os.path.isdir(self.prof_path))

    def test_use_gzip_archives_complete_directory_and_removes_source(self):
        def finish_analysis(**_kwargs):
            with open(os.path.join(self.prof_path, "analyse.done"), "w", encoding="utf-8"):
                pass
            return self.prof_if.analyse.return_value

        self.prof_if.analyse.side_effect = finish_analysis
        tensorboard_trace_handler(self.temp_dir.name, use_gzip=True)(self.prof_inst)

        with tarfile.open(f"{self.prof_path}.tar.gz", "r:gz") as archive:
            names = archive.getnames()
            self.assertIn(os.path.basename(self.prof_path), names)
            self.assertIn(f"{os.path.basename(self.prof_path)}/analyse.done", names)
            self.assertIn(
                f"{os.path.basename(self.prof_path)}/ASCEND_PROFILER_OUTPUT/trace_view.json",
                names,
            )
            self.assertIn(f"{os.path.basename(self.prof_path)}/FRAMEWORK/raw.bin", names)
        self.assertFalse(os.path.exists(self.prof_path))

    def test_async_mode_archives_after_all_analysis(self):
        first_future = Future()
        second_future = Future()
        self.prof_if.analyse.return_value = [first_future, second_future]
        tensorboard_trace_handler(
            self.temp_dir.name, async_mode=True, use_gzip=True
        )(self.prof_inst)

        archive_path = f"{self.prof_path}.tar.gz"
        self.assertFalse(os.path.exists(archive_path))
        with open(os.path.join(self.prof_path, "analyse.done"), "w", encoding="utf-8"):
            pass
        first_future.set_result(None)
        self.assertFalse(os.path.exists(archive_path))
        self.assertTrue(os.path.isdir(self.prof_path))
        second_future.set_result(None)
        with tarfile.open(archive_path, "r:gz") as archive:
            self.assertIn(f"{os.path.basename(self.prof_path)}/analyse.done", archive.getnames())
        self.assertFalse(os.path.exists(self.prof_path))

    def test_compression_failure_preserves_source(self):
        with mock.patch(
            "torch_npu.profiler.profiler.FileManager.compress_to_tar_gz",
            side_effect=RuntimeError("compression failed"),
        ):
            tensorboard_trace_handler(self.temp_dir.name, use_gzip=True)(self.prof_inst)

        self.assertTrue(os.path.isdir(self.prof_path))
        self.assertFalse(os.path.exists(f"{self.prof_path}.tar.gz"))

    def test_async_analysis_failure_preserves_source(self):
        for async_mode in (False, True):
            for failure in (False, RuntimeError("analysis failed")):
                with self.subTest(async_mode=async_mode, failure=failure):
                    future = Future()
                    self.prof_if.analyse.return_value = [future]
                    if isinstance(failure, Exception):
                        future.set_exception(failure)
                    else:
                        future.set_result(failure)
                    tensorboard_trace_handler(
                        self.temp_dir.name, async_mode=async_mode, use_gzip=True
                    )(self.prof_inst)
                    self.assertTrue(os.path.isdir(self.prof_path))
                    self.assertFalse(os.path.exists(f"{self.prof_path}.tar.gz"))

    def _bind_native(self, **options):
        handler = tensorboard_trace_handler(self.temp_dir.name, use_gzip=True, **options)
        prof = torch.profiler.profile(experimental_config=_NPUExperimentalConfig(), on_trace_ready=handler)
        return handler, prof

    def test_native_two_paths_with_sync_or_deferred_analysis(self):
        for async_mode in (False, True):
            with self.subTest(async_mode=async_mode):
                handler, prof = self._bind_native(async_mode=async_mode)
                pending = {}

                def analyse(path, **options):
                    self.assertEqual(options, {"async_mode": async_mode})
                    self.assertTrue(list(Path(path).glob("profiler_info*.json")))
                    output = Path(path) / "ASCEND_PROFILER_OUTPUT"
                    output.mkdir()
                    (output / "trace_view.json").write_text("[]", encoding="utf-8")
                    future = pending[path] = Future()
                    if not async_mode:
                        future.set_result(True)
                    return [future]

                with (
                    mock.patch.object(torch_npu._C._profiler, "_get_completed_aclprof_window") as completed,
                    mock.patch("torch_npu.profiler.profiler.NpuProfiler.analyse", side_effect=analyse),
                ):
                    for index in range(2):
                        window = Path(self.temp_dir.name) / f"worker_1_{async_mode:d}{index}_ascend_pt"
                        (window / "FRAMEWORK").mkdir(parents=True)
                        (window / "FRAMEWORK" / "raw.bin").write_bytes(b"framework")
                        completed.return_value = (str(window), (False, 100, 0, 1))
                        handler(prof)
                self.assertEqual(len(pending), 2)
                for path, future in reversed(pending.items()):
                    if async_mode:
                        self.assertTrue(os.path.isdir(path))
                        future.set_result(True)
                    with tarfile.open(f"{path}.tar.gz", "r:gz") as archive:
                        self.assertIn(f"{Path(path).name}/FRAMEWORK/raw.bin", archive.getnames())
                        self.assertIn(f"{Path(path).name}/ASCEND_PROFILER_OUTPUT/trace_view.json", archive.getnames())
                    self.assertFalse(os.path.exists(path))

    def test_native_gzip_preserves_failed_windows_and_archives_raw(self):
        path = Path(self.prof_path)
        with (
            mock.patch.object(torch_npu._C._profiler, "_get_completed_aclprof_window",
                              return_value=(str(path), (False, 100, 0, 1))),
            mock.patch("torch_npu.profiler.profiler.NpuProfiler.analyse") as analyse,
        ):
            for async_mode in (False, True):
                for result in ("missing", "false", "cancelled", "exception", "compression"):
                    with self.subTest(async_mode=async_mode, result=result):
                        future = Future()
                        if result == "cancelled":
                            future.cancel()
                        elif result == "exception":
                            future.set_exception(RuntimeError("analysis failed"))
                        else:
                            future.set_result(result != "false")
                        analyse.return_value = [] if result == "missing" else [future]
                        handler, prof = self._bind_native(async_mode=async_mode)
                        with mock.patch("torch_npu.profiler.profiler.FileManager.compress_to_tar_gz",
                                        side_effect=RuntimeError("compression failed")) as pack:
                            handler(prof)
                        self.assertEqual(pack.call_count, int(result == "compression"))
                        self.assertTrue(path.is_dir())
                        self.assertFalse(Path(f"{path}.tar.gz").exists())
            analyse.reset_mock()
            (path / "ASCEND_PROFILER_OUTPUT" / "trace_view.json").unlink()
            (path / "ASCEND_PROFILER_OUTPUT").rmdir()
            handler, prof = self._bind_native(analyse_flag=False)
            handler(prof)
            analyse.assert_not_called()
            with tarfile.open(f"{path}.tar.gz", "r:gz") as archive:
                self.assertIn(f"{path.name}/FRAMEWORK/raw.bin", archive.getnames())
                self.assertNotIn(f"{path.name}/ASCEND_PROFILER_OUTPUT", archive.getnames())
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
