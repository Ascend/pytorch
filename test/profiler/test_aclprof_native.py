import copy
import json
import os
import pickle
import tempfile
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch_npu
from torch_npu.profiler import _add_native_entry_patch as entry
from torch_npu.profiler._kineto_config import _custom_profiler_config, _NPUExperimentalConfig
from torch_npu.profiler.profiler import tensorboard_trace_handler
from torch_npu.profiler.analysis._profiler_config import ProfilerConfig
from torch_npu.profiler.analysis.prof_common_func._path_manager import ProfilerPathManager
from torch_npu.testing.testcase import TestCase, run_tests


class TestAclprofNative(TestCase):
    @staticmethod
    def _stub_capture(stack, prof, prepare, start, stop):
        import torch.autograd.profiler as native
        import torch.profiler.profiler as public

        prof.use_device = "npu"
        stack.enter_context(patch.object(public, "_get_privateuse1_backend_name", return_value="npu"))
        stack.enter_context(patch.object(torch.npu, "synchronize"))
        stack.enter_context(patch.multiple(
            native, _get_privateuse1_backend_name=lambda: "npu",
            _supported_activities=lambda: {torch.profiler.ProfilerActivity.PrivateUse1},
            _prepare_profiler=prepare, _enable_profiler=start, _disable_profiler=stop,
        ))

    def test_constructor_is_the_only_capture_patch(self):
        target = torch.profiler.profile
        with patch.object(target, "__init__", entry.original_profile_init):
            before = dict(vars(target))
            entry._apply_native_entry_patch()
            after = dict(vars(target))
            self.assertEqual({key for key in after if before.get(key) is not after[key]}, {"__init__"})
            self.assertIs(after["__init__"], entry._custom_profile_init)

    def test_native_and_mspti_configs_pass_through(self):
        with patch.object(entry, "original_profile_init") as original:
            for config in (None, torch._C._profiler._ExperimentalConfig(), _NPUExperimentalConfig(profiler_level="Level1")):
                entry._custom_profile_init(SimpleNamespace(), experimental_config=config)
                self.assertIs(original.call_args.kwargs["experimental_config"], config)

    def test_handler_selects_aclprof_before_validation(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch("torch_npu.profiler.experimental_config.print_warn_msg") as warn:
            cfg = _NPUExperimentalConfig(profiler_level="Level3", export_type="csv", data_simplification=1)
            raw = str(cfg)
            with patch.object(entry, "original_profile_init") as original:
                entry._custom_profile_init(SimpleNamespace(), experimental_config=cfg)
                self.assertIs(original.call_args.kwargs["experimental_config"], cfg)
            warn.assert_not_called()
            handler = tensorboard_trace_handler(directory, analyse_flag=False)
            prof = torch.profiler.profile(experimental_config=cfg, on_trace_ready=handler)
            payload = json.loads(_custom_profiler_config(prof.experimental_config))
            self.assertEqual(payload["backend"], "aclprof")
            for key, expected in (("profiler_level", "Level0"), ("export_type", ["text"])):
                self.assertEqual(payload[key], expected)
                self.assertEqual(handler._aclprof_config["experimental_config"]["_" + key], expected)
            self.assertIs(handler._aclprof_config["experimental_config"]["_data_simplification"], True)
            self.assertEqual(str(cfg), raw)

    def test_handler_paths_are_unique_and_device_settings_survive_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            first = tensorboard_trace_handler(directory, analyse_flag=False)
            second = tensorboard_trace_handler(directory, analyse_flag=False)
            self.assertNotEqual(first.prof_path, second.prof_path)
        validate = _NPUExperimentalConfig._get_device_config
        with patch.object(_NPUExperimentalConfig, "_get_device_config", autospec=True, side_effect=validate) as build:
            cfg = _NPUExperimentalConfig(profiler_level="Level1", l2_cache=True, op_attr=True)
            cfg.extra = Lock()
            copies = (cfg, copy.copy(cfg), pickle.loads(pickle.dumps(cfg)))
            build.assert_not_called()
            for candidate in copies:
                build.reset_mock()
                carrier = candidate.to_custom_profiler_config({"backend": "aclprof", "export_type": ["db"]})
                build.assert_called_once_with(candidate, export_type=["db"])
                payload = json.loads(_custom_profiler_config(carrier))
                self.assertEqual(payload["profiler_level"], "Level1")
                self.assertEqual((payload["l2_cache"], payload["op_attr"]), (True, True))

    def test_op_type_include_reaches_aclprof_config(self):
        op_types = [" MatMul ", "", "Index", "MatMul"]
        explicit_config = _NPUExperimentalConfig(backend="aclprof", op_type_include=op_types)
        restored_config = pickle.loads(pickle.dumps(explicit_config))
        with tempfile.TemporaryDirectory() as directory:
            handler = tensorboard_trace_handler(directory, analyse_flag=False)
            profiles = (
                torch.profiler.profile(experimental_config=restored_config),
                torch.profiler.profile(
                    experimental_config=_NPUExperimentalConfig(op_type_include=op_types),
                    on_trace_ready=handler,
                ),
            )
            for prof in profiles:
                payload = json.loads(_custom_profiler_config(prof.experimental_config))
                self.assertEqual(payload["backend"], "aclprof")
                self.assertEqual(payload["op_type_include"], "MatMul,Index")
            self.assertEqual(
                handler._aclprof_config["experimental_config"]["_op_type_include"],
                "MatMul,Index",
            )

        prof = torch.profiler.profile(experimental_config=_NPUExperimentalConfig(backend="aclprof"))
        payload = json.loads(_custom_profiler_config(prof.experimental_config))
        self.assertNotIn("op_type_include", payload)

    def test_ftrace_reaches_aclprof_config(self):
        options = dict(ftrace=["sched/sched_switch", "sched/sched_switch"], ftrace_period=10, ftrace_bufsize=1024)
        expected = dict(ftrace=["sched/sched_switch"], ftrace_period=10, ftrace_bufsize=1024)
        with tempfile.TemporaryDirectory() as directory:
            handler = tensorboard_trace_handler(directory, analyse_flag=False)
            profiles = (
                torch.profiler.profile(experimental_config=_NPUExperimentalConfig(backend="aclprof", **options)),
                torch.profiler.profile(experimental_config=_NPUExperimentalConfig(**options), on_trace_ready=handler),
            )
            for prof in profiles:
                payload = json.loads(_custom_profiler_config(prof.experimental_config))
                for key, value in expected.items():
                    self.assertEqual(payload[key], value)
            for key, value in expected.items():
                self.assertEqual(handler._aclprof_config["experimental_config"]["_" + key], value)

    def test_binding_preserves_native_config_state(self):
        cfg = _NPUExperimentalConfig(profiler_level="Level1", enable_cuda_sync_events=True)
        before = cfg.__getstate__()
        with tempfile.TemporaryDirectory() as directory:
            handler = tensorboard_trace_handler(directory, analyse_flag=False)
            self.assertFalse(os.path.exists(handler.prof_path))
            prof = torch.profiler.profile(experimental_config=cfg, on_trace_ready=handler)
            state = prof.experimental_config.__getstate__()
            payload = json.loads(_custom_profiler_config(prof.experimental_config))
            self.assertEqual(payload["backend"], "aclprof")
            self.assertEqual(payload["output_path"], os.path.realpath(directory))
            self.assertEqual(payload["handler_id"], handler.prof_path)
            self.assertEqual(prof.activities, {torch.profiler.ProfilerActivity.PrivateUse1})
            self.assertEqual([v for v in state if not isinstance(v, str)],
                             [v for v in before if not isinstance(v, str)])
            self.assertEqual(copy.copy(prof.experimental_config).__getstate__(), state)
            self.assertEqual(cfg.__getstate__(), before)
            with self.assertRaisesRegex(ValueError, "one profiler session"):
                torch.profiler.profile(experimental_config=cfg, on_trace_ready=handler)

    def test_unsupported_aclprof_options_warn_and_are_disabled(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("torch_npu.profiler._kineto_config.print_warn_msg") as device_warn,
        ):
            handler = tensorboard_trace_handler(directory, analyse_flag=False)
            unsupported = dict(msprof_tx=True, gc_detect_threshold=0)
            prof = torch.profiler.profile(
                experimental_config=_NPUExperimentalConfig(**unsupported),
                on_trace_ready=handler, with_modules=True,
            )
            self.assertIs(handler._profile_ref(), prof)
            self.assertFalse(prof.with_modules)
            payload = json.loads(_custom_profiler_config(prof.experimental_config))
            self.assertFalse(payload["mstx"])
            self.assertNotIn("record_python_gc_info", payload)
            for name in unsupported:
                device_warn.assert_any_call(f"ACLprof does not support {name}, ignoring this option.")
                self.assertNotIn(name, payload)
                self.assertNotIn("_" + name, handler._aclprof_config["experimental_config"])
            self.assertIn("with_modules", str(device_warn.call_args_list))

    def test_aclprof_record_op_args_uses_validated_device_setting(self):
        for value in (False, True, 1):
            with self.subTest(value=value), patch("torch_npu.profiler.experimental_config.print_warn_msg") as warn:
                cfg = _NPUExperimentalConfig(backend="aclprof", profiler_level="Level1", record_op_args=value)
                carrier, info = cfg._build_aclprof_config(None)
                payload = json.loads(_custom_profiler_config(carrier))
                self.assertIs(payload["record_op_args"], value is True)
                self.assertIs(info["experimental_config"]["_record_op_args"], value is True)
                if isinstance(value, bool):
                    warn.assert_not_called()
                else:
                    warn.assert_called_once_with(
                        "Invalid parameter record_op_args, which must be of bool type, reset it to False."
                    )

    def test_aclprof_flops_does_not_enable_native_flops_or_force_mstx(self):
        for mstx in (False, True):
            for value in (True, False, 1):
                with self.subTest(mstx=mstx, value=value), \
                        patch("torch_npu.profiler.profiler_interface.print_warn_msg") as warn:
                    prof = torch.profiler.profile(
                        experimental_config=_NPUExperimentalConfig(backend="aclprof", mstx=mstx), with_flops=value,
                    )
                    payload = json.loads(_custom_profiler_config(prof.experimental_config))
                    self.assertIs(payload["with_flops"], value is True and mstx)
                    self.assertIs(payload["mstx"], mstx)
                    self.assertFalse(prof.with_flops)
                    self.assertFalse(prof.record_shapes)
                    if not isinstance(value, bool):
                        warn.assert_called_once_with("Parameter with_flops is of boolean type, reset it to False.")
                    elif value and not mstx:
                        warn.assert_called_once_with("with_flops will not take effect while mstx is disabled.")
                    else:
                        warn.assert_not_called()

    def test_aclprof_flops_uses_effective_config_for_payload_and_metadata(self):
        from torch_npu.profiler.experimental_config import ProfilerLevel

        for npu_trace, mstx, level, enabled in (
            (False, True, ProfilerLevel.Level1, True),
            (True, False, ProfilerLevel.Level1, False),
            (True, True, ProfilerLevel.Level1, True),
            (True, False, ProfilerLevel.Level_none, True),
        ):
            with self.subTest(npu_trace=npu_trace, mstx=mstx, level=level), \
                    patch("torch_npu.profiler.profiler_interface.print_warn_msg") as warn:
                cfg = _NPUExperimentalConfig(backend="aclprof", mstx=mstx, profiler_level=level)
                carrier, info = cfg._build_aclprof_config({"npu_trace": npu_trace, "with_flops": True})
                self.assertIs(json.loads(_custom_profiler_config(carrier))["with_flops"], enabled)
                self.assertIs(info["common_config"]["with_flops"], enabled)
                self.assertEqual(warn.call_count, int(not enabled))

    def test_aclprof_binds_framework_flags_without_kineto_cpu(self):
        cpu, npu = torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.PrivateUse1
        for activities in (None, [cpu], [npu], [cpu, npu]):
            cpu_trace = activities is None or cpu in activities
            npu_trace = activities is None or npu in activities
            for with_stack, record_gc in ((False, True), (True, True), (False, False), (True, False)):
                config = _NPUExperimentalConfig(backend="aclprof", profiler_level="Level1", record_python_gc_info=record_gc)
                with patch("torch_npu.profiler._kineto_config.print_warn_msg") as warn:
                    prof = torch.profiler.profile(
                        activities=activities, experimental_config=config, with_stack=with_stack,
                        profile_memory=True, record_shapes=True,
                    )
                expected = [] if cpu_trace else [
                    key for key, enabled in (("with_stack", with_stack), ("record_python_gc_info", record_gc)) if enabled
                ]
                self.assertEqual(warn.call_count, len(expected))
                for key in expected:
                    warn.assert_any_call(f"{key} will not take effect while ProfilerActivity.CPU is not set.")
                self.assertEqual(prof.activities, {npu})
                payload = json.loads(_custom_profiler_config(prof.experimental_config))
                self.assertEqual(payload["cpu_trace"], cpu_trace)
                self.assertEqual(payload["npu_trace"], npu_trace)
                self.assertEqual(payload["with_stack"], cpu_trace and with_stack)
                self.assertEqual(payload.get("record_python_gc_info", False), cpu_trace and record_gc)
                self.assertTrue(payload["profile_memory"])
                self.assertTrue(payload["record_shapes"])
                self.assertFalse(prof.profile_memory)
                self.assertFalse(prof.record_shapes)
                self.assertFalse(prof.with_stack)

    def test_npu_only_handler_uses_effective_cpu_flags(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(torch.distributed, "is_initialized", return_value=False),
            patch.object(torch_npu._C._profiler, "_get_completed_aclprof_window") as completed,
        ):
            handler = tensorboard_trace_handler(directory, analyse_flag=False)
            prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.PrivateUse1], with_stack=True,
                experimental_config=_NPUExperimentalConfig(record_python_gc_info=True), on_trace_ready=handler,
            )
            payload = json.loads(_custom_profiler_config(prof.experimental_config))
            prof.get_trace_id = Mock(return_value="npu-only")
            prof.schedule = torch.profiler.schedule(wait=1, warmup=1, active=2)
            completed.return_value = (directory, (True, 100, 1, 1000))
            with patch.dict(os.environ, {}, clear=True, ASCEND_HOME_PATH=directory):
                handler(prof)
            info = json.loads((Path(directory) / "profiler_info.json").read_bytes())["config"]
            common = info["common_config"]
            self.assertEqual(common["activities"], ["ProfilerActivity.NPU"])
            self.assertFalse(payload["with_stack"])
            self.assertEqual(common["with_stack"], payload["with_stack"])
            self.assertNotIn("record_python_gc_info", payload)
            self.assertNotIn("_record_python_gc_info", info["experimental_config"])
            self.assertEqual(common["schedule"]["active"], 2)
            self.assertEqual(handler._aclprof_config["common_config"]["schedule"], {})

    def test_automatic_analysis_binds_without_starting_capture(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("torch.autograd.profiler._prepare_profiler") as prepare,
        ):
            for options in ({}, {"analyse_flag": True}):
                handler = tensorboard_trace_handler(directory, **options)
                prof = torch.profiler.profile(experimental_config=_NPUExperimentalConfig(), on_trace_ready=handler)
                self.assertIs(handler._profile_ref(), prof)
                self.assertFalse(os.path.exists(handler.prof_path))
            prepare.assert_not_called()

    def test_invalid_aclprof_payload_state_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as directory:
            handler = tensorboard_trace_handler(directory, analyse_flag=False)
            with patch.object(_NPUExperimentalConfig, "__getstate__", return_value=()), \
                    patch.object(entry, "original_profile_init") as original:
                with self.assertRaisesRegex(RuntimeError, "Incompatible PyTorch"):
                    torch.profiler.profile(experimental_config=_NPUExperimentalConfig(), on_trace_ready=handler)
                original.assert_not_called()

    def test_handler_writes_each_window_without_analysis_or_event_export(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(torch.distributed, "is_initialized", return_value=False),
            patch("torch_npu.profiler.profiler.NpuProfiler.analyse") as analyse,
            patch.object(torch_npu._C._profiler, "_get_completed_aclprof_window") as completed,
        ):
            handler = tensorboard_trace_handler(directory, analyse_flag=False)
            prof = torch.profiler.profile(
                experimental_config=_NPUExperimentalConfig(
                    profiler_level="Level1", export_type="db", mstx=True, record_op_args=True,
                ),
                on_trace_ready=handler, schedule=lambda _: torch.profiler.ProfilerAction.RECORD, with_flops=True,
            )
            prof.schedule.lock = Lock()
            prof._trace_metadata.update(model=json.dumps("ResNet"), invalid="not JSON")
            prof.events = Mock(side_effect=AssertionError("events must not be materialized"))
            written = {}
            for window, rank in ((1, None), (2, "3")):
                path = Path(directory).resolve() / f"worker_1_{window}_ascend_pt"
                host = path / "PROF_1_2_test" / "host"
                host.mkdir(parents=True)
                (path / "FRAMEWORK").mkdir()
                (host / "start_info").write_text('{"collectionTimeBegin":"10","clockMonotonicRaw":1}')
                env = {} if rank is None else {"RANK": rank}
                completed.return_value = (str(path), (True, 100, window, 1000 * window))
                trace_id = f"trace-{window}"
                prof.get_trace_id = Mock(return_value=trace_id)
                prof._trace_metadata["params"] = json.dumps({"window": window})
                before = prof._trace_metadata.copy()
                with patch.dict(os.environ, env, clear=True, ASCEND_HOME_PATH=directory):
                    handler(prof)
                info = path / ("profiler_info.json" if rank is None else f"profiler_info_{rank}.json")
                self.assertEqual(prof._trace_metadata, before)
                metadata = path / "profiler_metadata.json"
                written[metadata] = metadata.read_bytes()
                prof.get_trace_id.assert_called_once_with()
                completed.assert_called_with(handler.prof_path, trace_id)
                self.assertEqual(json.loads(written[metadata]), {
                    "model": "ResNet", "params": {"window": window}, "trace_id": trace_id,
                })
                written[info] = info.read_bytes()
                config = json.loads(written[info])["config"]
                self.assertEqual(config["common_config"]["schedule"], {})
                self.assertTrue(config["common_config"]["with_flops"])
                experimental = config["experimental_config"]
                self.assertEqual(list(config["common_config"]), [
                    "activities", "schedule", "record_shapes", "profile_memory", "with_stack", "with_flops",
                ])
                self.assertEqual(list(experimental), [
                    "_profiler_level", "_aic_metrics", "_l2_cache", "_mstx", "_data_simplification", "_record_op_args",
                    "_export_type", "_host_sys", "_op_attr", "_mstx_domain_include", "_mstx_domain_exclude",
                    "_sys_io", "_sys_interconnection",
                ])
                self.assertTrue(experimental["_mstx"])
                self.assertTrue(experimental["_record_op_args"])
                reader = ProfilerConfig()
                reader.reset_is_load()
                reader.load_info(str(path))
                self.assertTrue(reader.msprof_tx)
                self.assertEqual((reader.activities, reader.export_type, reader.rank_id),
                                 (["ProfilerActivity.CPU", "ProfilerActivity.NPU"], ["db"], rank if rank else -1))
                self.assertEqual(reader.get_timestamp_from_syscnt(window), 1000 * window)
                reader.reset_is_load()
            self.assertEqual({info: info.read_bytes() for info in written}, written)
            analyse.assert_not_called()
            prof.events.assert_not_called()

    def test_body_error_survives_missing_window_or_metadata_failure(self):
        for complete in (False, True):
            with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                handler = tensorboard_trace_handler(directory, analyse_flag=False, use_gzip=True)
                prof = torch.profiler.profile(experimental_config=_NPUExperimentalConfig(), on_trace_ready=handler)
                path = Path(directory).resolve() / "worker_1_1_ascend_pt"
                raw = path / "PROF_1_2_test"
                raw.mkdir(parents=True)
                if not complete:
                    (path / ".aclprof_incomplete").touch()
                self._stub_capture(stack, prof, Mock(), Mock(), Mock())
                native = torch_npu._C._profiler
                output = (str(path), (False, 100, 0, 1)) if complete else None
                window = stack.enter_context(patch.object(native, "_get_completed_aclprof_window", return_value=output))
                finish = stack.enter_context(patch.object(native, "FinalizeAclprofBackend"))
                writer = stack.enter_context(patch(
                    "torch_npu.profiler.profiler.FileManager.create_json_file_by_path",
                    side_effect=RuntimeError("writer failed"),
                ))
                archive = stack.enter_context(patch("torch_npu.profiler.profiler.FileManager.compress_to_tar_gz"))
                with self.assertRaisesRegex(ValueError, "body failed"):
                    with prof:
                        raise ValueError("body failed")
                window.assert_called_once_with(handler.prof_path, prof.get_trace_id())
                finish.assert_not_called()
                archive.assert_not_called()
                self.assertEqual(writer.call_count, int(complete))
                for input_path in (path, path.parent):
                    self.assertEqual(ProfilerPathManager.get_profiler_path_list(str(input_path)),
                                     [str(path)] if complete else [])
                self.assertTrue(raw.is_dir())

    def test_schedule_continues_after_an_incomplete_window(self):
        calls, paths = [], []
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            handler = tensorboard_trace_handler(directory, analyse_flag=False)
            prof = torch.profiler.profile(
                experimental_config=_NPUExperimentalConfig(), on_trace_ready=handler,
                schedule=torch.profiler.schedule(wait=1, warmup=1, active=1, repeat=2),
                profile_memory=True, record_shapes=True, with_stack=True,
            )

            def prepare(*args, **kwargs):
                calls.append("prepare")
                path = Path(directory).resolve() / f"worker_1_{len(paths)}_ascend_pt"
                path.mkdir(parents=True)
                paths.append(path)

            self._stub_capture(stack, prof, prepare, lambda *a: calls.append("start"), lambda: calls.append("stop"))
            torch.npu.synchronize.side_effect = lambda: calls.append("drain")
            start_info = (False, 100, 0, 1)
            output = stack.enter_context(patch.object(
                torch_npu._C._profiler, "_get_completed_aclprof_window",
                side_effect=lambda *_: (str(paths[-1]), start_info) if len(paths) == 2 else None,
            ))
            with prof:
                self.assertEqual(calls, [])
                for _ in range(6):
                    prof.step()
            self.assertEqual(calls, ["prepare", "start", "drain", "stop"] * 2)
            self.assertEqual(output.call_count, 2)
            self.assertNotEqual(output.call_args_list[0].args[1], output.call_args_list[1].args[1])
            self.assertEqual(list(paths[0].iterdir()), [])
            info = next(paths[1].glob("profiler_info*.json"))
            common = json.loads(info.read_bytes())["config"]["common_config"]
            self.assertEqual(list(common["schedule"]),
                             ["wait", "active", "warmup", "repeat", "skip_first", "skip_first_wait"])
            self.assertEqual(common["schedule"], dict(wait=1, warmup=1, active=1, repeat=2,
                                                      skip_first=0, skip_first_wait=0))
            for key in ("profile_memory", "record_shapes", "with_stack"):
                self.assertTrue(common[key])

    def test_active_stop_and_unlimited_schedule(self):
        action = torch.profiler.ProfilerAction

        def custom(step):
            return action.RECORD if step == 0 else action.RECORD_AND_SAVE

        unlimited = torch.profiler.schedule(wait=1, warmup=1, active=2, repeat=0)
        cpu, npu = torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.PrivateUse1
        for schedule, steps, explicit, expected, activities in (
            (None, 0, True, 1, [cpu]), (None, 2, False, 1, [npu]),
            (custom, 0, True, 1, None), (custom, 0, False, 1, None),
            (unlimited, 8, False, 2, [cpu, npu]), (unlimited, 0, False, 0, [cpu, npu]),
        ):
            with (
                self.subTest(schedule=schedule, steps=steps, explicit=explicit),
                tempfile.TemporaryDirectory() as directory,
                ExitStack() as stack,
            ):
                handler = tensorboard_trace_handler(directory)
                options = {} if schedule is None and explicit else {"schedule": schedule}
                prof = torch.profiler.profile(
                    experimental_config=_NPUExperimentalConfig(), on_trace_ready=handler, activities=activities, **options
                )
                paths = []

                def stop():
                    path = Path(directory) / f"worker_1_{len(paths)}_ascend_pt"
                    path.mkdir()
                    paths.append(path)

                self._stub_capture(stack, prof, Mock(), Mock(), stop)
                stack.enter_context(patch.object(
                    torch_npu._C._profiler, "_get_completed_aclprof_window",
                    side_effect=lambda *_: (str(paths[-1]), (False, 100, 0, 1)),
                ))
                analysis = stack.enter_context(patch("torch_npu.profiler.profiler.NpuProfiler.analyse"))
                if explicit:
                    prof.start()
                    prof.stop()
                else:
                    with prof:
                        for _ in range(steps):
                            prof.step()
                self.assertEqual(len(paths), expected)
                names = {cpu: "ProfilerActivity.CPU", npu: "ProfilerActivity.NPU"}
                for path in paths:
                    info = next(path.glob("profiler_info*.json"))
                    common = json.loads(info.read_bytes())["config"]["common_config"]
                    self.assertEqual(common["activities"], [names[a] for a in activities or [cpu, npu]])
                    if schedule is None:
                        self.assertEqual(common["schedule"], {})
                self.assertEqual([Path(call.args[0]) for call in analysis.call_args_list], paths)

    def test_standard_warmup_exit_drains_without_handler(self):
        action = torch.profiler.ProfilerAction
        for step_to_none in (False, True):
            with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                handler = tensorboard_trace_handler(directory, analyse_flag=False)
                prof = torch.profiler.profile(
                    experimental_config=_NPUExperimentalConfig(backend="aclprof"), on_trace_ready=handler,
                    schedule=lambda step: action.NONE if step else action.WARMUP,
                )
                prepare, start, stop = Mock(), Mock(), Mock()
                self._stub_capture(stack, prof, prepare, start, stop)
                window = stack.enter_context(patch.object(torch_npu._C._profiler, "_get_completed_aclprof_window"))
                with prof:
                    if step_to_none:
                        with self.assertWarnsRegex(UserWarning, "WARMUP followed by NONE"):
                            prof.step()
                for phase in (prepare, start, stop):
                    phase.assert_called_once()
                window.assert_not_called()

    def test_legacy_handler_still_uses_legacy_interface(self):
        with tempfile.TemporaryDirectory() as directory:
            for analyse in (True, False):
                prof = SimpleNamespace(prof_if=Mock())
                tensorboard_trace_handler(directory, analyse_flag=analyse)(prof)
                self.assertEqual(prof.prof_if.analyse.call_count, int(analyse))
                if analyse:
                    prof.prof_if.analyse.assert_called_with(async_mode=False)


if __name__ == "__main__":
    run_tests()
