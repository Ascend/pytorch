# ruff: noqa: UP045, UP007
import json
import os.path
from collections.abc import Callable, Iterable
from inspect import getclosurevars, isfunction
from sys import getsizeof
from threading import Lock
from typing import Any, Optional, Union

import torch.autograd.profiler as prof
from torch.profiler.profiler import _ITraceObserver
import torch_npu.npu
from torch_npu._C._profiler import (
    _disable_profiler_in_child_thread,
    _enable_profiler_in_child_thread,
    _ExperimentalConfig as C_ExperimentalConfig,
    NpuProfilerConfig,
    ProfilerActivity,
)

from ..utils._path_manager import PathManager
from ._profiler_action_controller import ProfActionController
from ._profiler_path_creator import ProfPathCreator
from .analysis._npu_profiler import NpuProfiler
from .analysis.prof_common_func._constant import Constant, print_warn_msg
from .analysis.prof_common_func._file_manager import FileManager
from .analysis.prof_common_func._path_manager import ProfilerPathManager
from .analysis.prof_common_func._utils import no_exception_func
from .experimental_config import _ExperimentalConfig
from .profiler_interface import _ProfInterface, supported_activities
from .scheduler import _default_schedule_fn, ProfilerAction


__all__ = ["supported_activities", "analyse", "tensorboard_trace_handler", "profile"]


class _KinetoProfile:
    def __init__(
        self,
        *,
        activities: Optional[Iterable[ProfilerActivity]] = None,
        record_shapes: bool = False,
        profile_memory: bool = False,
        with_stack: bool = False,
        with_flops: bool = False,
        with_modules: bool = False,
        experimental_config: Optional[_ExperimentalConfig] = None,
        custom_trace_id_callback: Optional[Callable[[], str]] = None,
    ):
        self.metadata = {}
        self.preset_metadata = {}
        self.prof_if = _ProfInterface(
            activities=activities,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            with_stack=with_stack,
            with_flops=with_flops,
            with_modules=with_modules,
            experimental_config=experimental_config,
            metadata=self.metadata,
            preset_metadata=self.preset_metadata,
            metadata_json_adder=self.add_metadata_json,
            custom_trace_id_callback=custom_trace_id_callback,
        )
        self.max_meta_size = 50 * 1024
        self.max_str_len = 4096

    @no_exception_func()
    def __del__(self):
        ProfPathCreator().delete_export_only_prof()

    @no_exception_func()
    def start(self):
        ProfPathCreator().init(export_only_mode=True)
        self.prof_if.init_trace()
        self.prof_if.start_trace()

    @no_exception_func()
    def stop(self):
        self.prof_if.stop_trace()
        self.prof_if.finalize_trace()

    @no_exception_func()
    def export_chrome_trace(self, output_path: str):
        output_path = ProfilerPathManager.get_realpath(output_path)
        PathManager.check_input_file_path(output_path)
        if not self.prof_if.prof_path:
            print_warn_msg("Invalid profiling path.")
            return
        self.prof_if.analyse(Constant.EXPORT_CHROME_TRACE, output_path)

    @no_exception_func()
    def add_metadata(self, key: str, value: str):
        if not isinstance(key, str) or not isinstance(value, str):
            print_warn_msg(
                f"The key and value of metadata must be string. "
                f"Got key={key!r}, value={value!r}. Skip this metadata."
            )
            return
        if not self._check_str_valid(key) or not self._check_str_valid(value):
            print_warn_msg("Invalid input key or value. Skip this metadata.")
            return
        add_size = getsizeof(key) + getsizeof(value)
        if getsizeof(self.metadata) + add_size < self.max_meta_size:
            if key in self.metadata:
                print_warn_msg(f"{key!r} is already saved as metadata, override it.")
            self.metadata[key] = value
        else:
            print_warn_msg("Too many metadata added. Skip this metadata.")

    @no_exception_func()
    def add_metadata_json(self, key: str, value: str):
        if not isinstance(key, str) or not isinstance(value, str):
            print_warn_msg(
                f"The key and value of metadata must be string. "
                f"Got key={key!r}, value={value!r}. Skip this metadata."
            )
            return
        try:
            metadata_value = json.loads(value)
        except ValueError:
            print_warn_msg(
                f"The metadata value must be a valid JSON string. "
                f"Got key={key!r}, value={value!r}. Skip this metadata."
            )
            return
        if key in self.metadata:
            print_warn_msg(f"{key!r} is already saved as metadata, override it.")
        self.metadata[key] = metadata_value

    @no_exception_func()
    def preset_metadata_json(self, key: str, value: str):
        self.preset_metadata[key] = value

    @no_exception_func()
    def export_stacks(self, output_path: str, metric: str = Constant.METRIC_CPU_TIME):
        output_path = ProfilerPathManager.get_realpath(output_path)
        PathManager.check_input_file_path(output_path)
        if not self.prof_if.with_stack:
            print_warn_msg("Function export_stacks() requires with_stack=True.")
            return
        if metric not in self._support_export_stacks_metrics():
            print_warn_msg(
                "Metric should be self_cpu_time_total or self_npu_time_total."
                "Here it is presumed to be self_cpu_time_total."
            )
            metric = Constant.METRIC_CPU_TIME
        if not self.prof_if.prof_path:
            print_warn_msg("Invalid profiling path.")
            return
        self.prof_if.analyse(Constant.EXPORT_STACK, output_path, metric=metric)

    @no_exception_func()
    def export_memory_timeline(
        self, output_path: str, device: Optional[str] = None
    ) -> None:
        if device is None:
            device = "npu:0" if torch_npu.npu.is_available() else "cpu"
        missing = []
        if not self.prof_if.record_shapes:
            missing.append("record_shapes=True")
        if not self.prof_if.profile_memory:
            missing.append("profile_memory=True")
        if not (self.prof_if.with_stack or self.prof_if.with_modules):
            missing.append("with_stack=True or with_modules=True")
        if missing:
            print_warn_msg(f"{', '.join(missing)} required for memory profiling.")
            return

        if not self.prof_if.prof_path:
            print_warn_msg("Invalid profiling path.")
            return
        self.prof_if.analyse(
            Constant.EXPORT_MEMORY_TIMELINE, output_path, device=device
        )

    def _check_str_valid(self, input_str: str):
        if len(input_str) > self.max_str_len:
            return False
        return True

    def _support_export_stacks_metrics(self):
        return [Constant.METRIC_CPU_TIME, Constant.METRIC_NPU_TIME]


def _aclprof_schedule_config(schedule):
    # torch.profiler.schedule stores its parameters in a closure.
    keys = ("wait", "active", "warmup", "repeat", "skip_first", "skip_first_wait")
    try:
        params = getclosurevars(schedule).nonlocals if isfunction(schedule) else vars(schedule)
    except (TypeError, ValueError):
        return {}
    return {key: params[key] for key in keys if isinstance(params.get(key), int)}


@no_exception_func()
def tensorboard_trace_handler(
    dir_name: Optional[str] = None,
    worker_name: Optional[str] = None,
    analyse_flag: bool = True,
    async_mode: bool = False,
    use_gzip: bool = False,
    use_python_export: bool = False,
):
    ProfPathCreator().init(worker_name=worker_name, dir_name=dir_name)
    if not isinstance(analyse_flag, bool):
        print_warn_msg("analyse_flag is not bool, set by default.")
        analyse_flag = True
    if not isinstance(async_mode, bool):
        print_warn_msg("async_mode is not bool, set by default.")
        async_mode = False
    if not isinstance(use_gzip, bool):
        print_warn_msg("use_gzip is not bool, set by default.")
        use_gzip = False

    def archive_profile(prof_path: str, futures=None) -> None:
        if analyse_flag:
            analysis_failed = not futures
            for future in futures or []:
                # result() re-raises parsing exceptions and raises CancelledError for cancelled futures.
                try:
                    analysis_failed = future.result() is False
                except Exception:
                    analysis_failed = True
                if analysis_failed:
                    break
            if analysis_failed:
                print_warn_msg("Profiling data parsing failed; archiving is skipped.")
                return
        archive_path = f"{prof_path}.tar.gz"
        temporary_path = f"{archive_path}.tmp"
        try:
            FileManager.compress_to_tar_gz(prof_path, temporary_path)
            os.replace(temporary_path, archive_path)
            PathManager.remove_path_safety(prof_path)
        except (OSError, RuntimeError) as error:
            if os.path.exists(temporary_path):
                PathManager.remove_file_safety(temporary_path)
            print_warn_msg(str(error))

    @no_exception_func()
    def write_aclprof_metadata(path, prof_inst, trace_id):
        # PyTorch owns the encoded metadata across trace windows.
        metadata = {}
        for key, value in prof_inst._trace_metadata.items():
            try:
                metadata[key] = json.loads(value)
            except (TypeError, ValueError):
                print_warn_msg(f"Invalid metadata for key {key!r}. Skip this metadata.")
        if trace_id:
            metadata[_ProfInterface.TRACE_ID_KEY] = trace_id
        if metadata:
            FileManager.create_json_file_by_path(os.path.join(path, Constant.PROFILER_META_DATA), metadata)

    @no_exception_func()
    def handle_aclprof(prof_inst) -> Optional[tuple]:
        from torch_npu._C._profiler import _get_completed_aclprof_window

        trace_id = prof_inst.get_trace_id() or ""
        completed = _get_completed_aclprof_window(handler_fn.prof_path, trace_id)
        if completed is None:
            return
        path, start_info = completed
        # Keep the validated template unchanged across capture windows.
        config = handler_fn._aclprof_config.copy()
        config[Constant.COMMON_CONFIG] = {
            **config[Constant.COMMON_CONFIG],
            "schedule": _aclprof_schedule_config(prof_inst.schedule),
        }
        start_keys = (Constant.SyscntEable, Constant.SysCntFreq, Constant.StartCnt, Constant.StartMonotonic)
        _ProfInterface._write_profiler_info(path, config, dict(zip(start_keys, start_info)))
        write_aclprof_metadata(path, prof_inst, trace_id)
        futures = NpuProfiler.analyse(path, async_mode=async_mode) if analyse_flag else None
        return path, futures

    def handler_fn(prof_inst) -> None:
        futures = None
        if handler_fn._profile_ref is not None and handler_fn._profile_ref() is prof_inst:
            analysis_result = handle_aclprof(prof_inst)
            if analysis_result is None:
                return
            prof_path, futures = analysis_result
        else:
            if analyse_flag:
                futures = prof_inst.prof_if.analyse(async_mode=async_mode)
            prof_path = prof_inst.prof_if.prof_path
        if not use_gzip:
            return
        if async_mode and analyse_flag:
            if futures:
                archive_lock = Lock()
                archived = False

                def archive_when_ready(_future) -> None:
                    nonlocal archived
                    with archive_lock:
                        if archived or not all(future.done() for future in futures):
                            return
                        archived = True
                    archive_profile(prof_path, futures)

                for future in futures:
                    future.add_done_callback(archive_when_ready)
        else:
            archive_profile(prof_path, futures)

    handler_fn.prof_path = ProfPathCreator().get_prof_dir_path(unique=True)
    handler_fn._worker_name = ProfPathCreator().get_worker_name()
    handler_fn.analyse_flag = analyse_flag
    handler_fn._npu_handler = True
    handler_fn._profile_ref = None
    return handler_fn


class profile(_KinetoProfile):
    def __init__(
        self,
        *,
        activities: Optional[Iterable[ProfilerActivity]] = None,
        schedule: Optional[Callable[[int], ProfilerAction]] = None,
        on_trace_ready: Optional[Callable[..., Any]] = None,
        record_shapes: bool = False,
        profile_memory: bool = False,
        with_stack: bool = False,
        with_flops: bool = False,
        with_modules: bool = False,
        experimental_config: Optional[_ExperimentalConfig] = None,
        execution_trace_observer: _ITraceObserver | None = None,
        custom_trace_id_callback: Optional[Callable[[], str]] = None,
        # deprecated:
        use_cuda: Optional[bool] = None,
    ):
        super().__init__(
            activities=activities,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            with_stack=with_stack,
            with_flops=with_flops,
            with_modules=with_modules,
            experimental_config=experimental_config,
        )
        activities_set = set(activities) if activities else supported_activities()
        if schedule and isinstance(schedule, Callable):
            self.schedule = schedule
            # add step markers into the trace and table view
            self.record_steps = True
        else:
            if schedule:
                print_warn_msg("schedule is not Callable, set by default.")
            self.schedule = _default_schedule_fn
            self.record_steps = False
        if on_trace_ready and not isinstance(on_trace_ready, Callable):
            print_warn_msg("on_trace_ready is not Callable, set by default.")
            on_trace_ready = None
        self.prof_if = _ProfInterface(
            activities=activities_set,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            with_stack=with_stack,
            with_flops=with_flops,
            with_modules=with_modules,
            experimental_config=experimental_config,
            schedule=self.schedule,
            metadata=self.metadata,
            preset_metadata=self.preset_metadata,
            metadata_json_adder=self.add_metadata_json,
            custom_trace_id_callback=custom_trace_id_callback,
        )
        self.execution_trace_observer = execution_trace_observer
        self.on_trace_ready = on_trace_ready
        self.step_num = 0
        self.current_action = self.schedule(self.step_num)
        self._step_num_offset = 0
        self.step_rec_fn: Optional[prof.record_function] = None
        if use_cuda is not None:
            print_warn_msg("This is npu environment, use_cuda is invalid")
        self.stopped = False
        self.action_controller = ProfActionController(
            self, self.prof_if, self.on_trace_ready
        )

    @no_exception_func()
    def __enter__(self):
        self.start()
        return self

    @no_exception_func()
    def __exit__(self, exe_type, exe_val, exc_tb):
        self.stop()

    @no_exception_func()
    def __del__(self):
        if not self.stopped:
            self.stop()

    @no_exception_func()
    def _set_step_num_offset_for_dynamic_prof(self, step: int):
        self._step_num_offset = step

    @no_exception_func()
    def start(self):
        self.stopped = False
        if not self.on_trace_ready:
            ProfPathCreator().init(export_only_mode=True)
        self.action_controller.transit_action(ProfilerAction.NONE, self.current_action)
        if self.record_steps:
            step_name = "ProfilerStep#" + str(self.step_num + self._step_num_offset)
            self.step_rec_fn = prof.record_function(step_name)
            self.step_rec_fn.__enter__()
        if self.execution_trace_observer:
            self.execution_trace_observer.start()

    @no_exception_func()
    def stop(self):
        if self.record_steps and self.step_rec_fn:
            self.step_rec_fn.__exit__(None, None, None)
        self.action_controller.transit_action(self.current_action, None)
        self.stopped = True
        if self.execution_trace_observer:
            self.execution_trace_observer.stop()

    @no_exception_func()
    def step(self):
        if self.stopped:
            print_warn_msg("Profiler is stopped, step takes no effect!")
            return
        if self.record_steps and self.step_rec_fn:
            self.step_rec_fn.__exit__(None, None, None)
        prev_action = self.current_action
        self.step_num += 1
        self.current_action = self.schedule(self.step_num)
        self.action_controller.transit_action(prev_action, self.current_action)
        if self.record_steps:
            step_name = "ProfilerStep#" + str(self.step_num + self._step_num_offset)
            self.step_rec_fn = prof.record_function(step_name)
            self.step_rec_fn.__enter__()

    @no_exception_func()
    def set_custom_trace_id_callback(self, callback: Callable[[], str]) -> None:
        self.prof_if.custom_trace_id_callback = callback

    @no_exception_func()
    def get_trace_id(self) -> str:
        return self.prof_if.trace_id

    @classmethod
    @no_exception_func()
    def enable_profiler_in_child_thread(
        cls,
        record_shapes: bool = False,
        profile_memory: bool = False,
        with_stack: bool = False,
        with_flops: bool = False,
        with_modules: bool = False,
    ):
        params = {
            "record_shapes": record_shapes,
            "profile_memory": profile_memory,
            "with_stack": with_stack,
            "with_flops": with_flops,
            "with_modules": with_modules,
        }
        for param_name, param_value in params.items():
            if not isinstance(param_value, bool):
                print_warn_msg(
                    f"{param_name} in enable_profiler_in_child_thread is not bool, reset it to False."
                )
                params[param_name] = False
        npu_prof_config = NpuProfilerConfig(
            "",
            params["record_shapes"],
            params["profile_memory"],
            params["with_stack"],
            params["with_flops"],
            params["with_modules"],
            C_ExperimentalConfig(),
        )
        _enable_profiler_in_child_thread(npu_prof_config)

    @classmethod
    @no_exception_func()
    def disable_profiler_in_child_thread(cls):
        torch_npu.npu.synchronize()
        _disable_profiler_in_child_thread()


@no_exception_func()
def analyse(
    profiler_path: str,
    max_process_number: int = Constant.DEFAULT_PROCESS_NUMBER,
    export_type: Optional[Union[str, list]] = None,
):
    if not isinstance(max_process_number, int) or max_process_number <= 0:
        max_process_number = Constant.DEFAULT_PROCESS_NUMBER
        print_warn_msg("Invalid max_process_number, reset it to default!")
    if max_process_number > os.cpu_count():
        max_process_number = os.cpu_count()
        print_warn_msg(
            "max_process_number exceeds the number of cpu cores, reset it to the number of cpu cores!"
        )
    if export_type is not None:
        if isinstance(export_type, str):
            export_type = [export_type]
        elif isinstance(export_type, list):
            export_type = list(set(export_type))
        else:
            print_warn_msg(
                f"Invalid parameter export_type: {export_type}, reset it to None."
            )
            export_type = None
        if export_type is not None:
            if not export_type or not all(
                _type in [Constant.Text, Constant.Db] for _type in export_type
            ):
                print_warn_msg(
                    f"Invalid parameter export_type: {export_type}, reset it to None."
                )
                export_type = None
    NpuProfiler.analyse(
        profiler_path, max_process_number=max_process_number, export_type=export_type
    )
