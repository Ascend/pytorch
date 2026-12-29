# Copyright (c) 2026 Huawei Technologies Co., Ltd
# All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import uuid

from torch._C._profiler import _ExperimentalConfig as ExperimentalConfig

from .analysis.prof_common_func._constant import Constant, print_warn_msg
from .experimental_config import _ExperimentalConfig, AiCMetrics, ExportType, ProfilerLevel
from .profiler_interface import _validate_profiler_bool_param, _validate_with_flops


_ACLPROF_FRAMEWORK_FLAGS = ("record_shapes", "profile_memory", "with_stack", "with_flops")


def _custom_profiler_config_state(config):
    error = "Incompatible PyTorch ExperimentalConfig: cannot reliably read custom_profiler_config"
    marker = f"__torch_npu_custom_config_{uuid.uuid4().hex}__"
    try:
        reference = ExperimentalConfig(custom_profiler_config=marker).__getstate__()
    except TypeError as cause:
        raise RuntimeError(error) from cause
    state = config.__getstate__()
    if (
        type(reference) not in (tuple, list)
        or type(state) is not type(reference)
        or list(map(type, state)) != list(map(type, reference))
    ):
        raise RuntimeError(error)
    positions = [i for i, value in enumerate(reference) if isinstance(value, str) and value == marker]
    if len(positions) != 1:
        raise RuntimeError(error)
    return state, positions[0]


def _custom_profiler_config(config):
    try:
        raw = config.custom_profiler_config
    except AttributeError:
        state, index = _custom_profiler_config_state(config)
        raw = state[index]
    if not isinstance(raw, str):
        raise RuntimeError("Incompatible PyTorch ExperimentalConfig: cannot reliably read custom_profiler_config")
    return raw


class _NPUExperimentalConfig(ExperimentalConfig):
    """Ascend options for ``torch.profiler.profile``.

    An NPU trace handler selects ACLprof and supplies its output directory.
    Without that handler the backend selection and native options are preserved.
    Device settings reuse the legacy configuration validation. ACLprof produces
    native files per active window and the handler can analyze them as text or DB.
    ``op_type_include`` applies to ACLprof device capture on supported platforms.
    CPU/Python collection is separate.
    """

    _npu_config = True

    def __init__(self, *, backend: str = "mspti", profiler_level=ProfilerLevel.Level0, export_type=ExportType.Text,
                 aic_metrics=AiCMetrics.PipeUtilization, l2_cache=False, msprof_tx=False, mstx=False,
                 data_simplification=True, record_op_args=False, op_attr=False, host_sys=None,
                 gc_detect_threshold=None, mstx_domain_include=None, mstx_domain_exclude=None,
                 sys_io=False, sys_interconnection=False, ftrace=None, ftrace_period=0, ftrace_bufsize=0,
                 op_type_include=None, **kwargs):
        config = {"backend": backend}
        if kwargs.get("record_python_gc_info", False):
            config["record_python_gc_info"] = True
        self._device_options = dict(
            profiler_level=profiler_level, export_type=export_type,
            aic_metrics=aic_metrics, l2_cache=l2_cache, mstx=mstx,
            data_simplification=data_simplification, record_op_args=record_op_args, op_attr=op_attr, host_sys=host_sys,
            mstx_domain_include=mstx_domain_include, mstx_domain_exclude=mstx_domain_exclude,
            sys_io=sys_io, sys_interconnection=sys_interconnection,
            msprof_tx=msprof_tx, gc_detect_threshold=gc_detect_threshold,
            ftrace=ftrace, ftrace_period=ftrace_period, ftrace_bufsize=ftrace_bufsize,
            op_type_include=op_type_include,
        )
        # Snapshot caller-owned lists before deferred ACLprof validation.
        for key, value in self._device_options.items():
            if isinstance(value, list):
                self._device_options[key] = value.copy()
        super().__init__(
            custom_profiler_config=json.dumps(config, separators=(",", ":")),
            **kwargs,
        )

    def __reduce_ex__(self, protocol):
        return self._restore, (self.__getstate__(), {"_device_options": getattr(self, "_device_options", {})})

    @classmethod
    def _restore(cls, state, attributes):
        config = cls.__new__(cls)
        config.__setstate__(state)
        config._device_options = attributes.get("_device_options", {})
        return config

    @property
    def _backend(self):
        return json.loads(str(self)).get("backend")

    def _get_device_config(self, **overrides):
        options = self._device_options | overrides
        # Drop unsupported options before legacy validation can enable related features.
        for key, default in (("msprof_tx", False), ("gc_detect_threshold", None)):
            value = options.pop(key, default)
            if type(value) is not type(default) or value != default:
                print_warn_msg(f"ACLprof does not support {key}, ignoring this option.")
        return _ExperimentalConfig(**options)

    def to_custom_profiler_config(self, overrides=None):
        carrier, _ = self._build_aclprof_config(overrides)
        return carrier

    def _build_aclprof_config(self, overrides):
        config = json.loads(_custom_profiler_config(self))
        config.update(overrides or {})
        if _validate_profiler_bool_param("with_modules", config.pop("with_modules", False)):
            print_warn_msg("ACLprof does not support with_modules=True, ignoring this option.")
        for key in _ACLPROF_FRAMEWORK_FLAGS:
            config[key] = _validate_profiler_bool_param(key, config.get(key, False))
        if not config.get("cpu_trace", True):
            for key in ("with_stack", "record_python_gc_info"):
                if config.get(key):
                    print_warn_msg(f"{key} will not take effect while ProfilerActivity.CPU is not set.")
            config["with_stack"] = False
            config.pop("record_python_gc_info", None)

        device_overrides = {key: config.pop(key) for key in self._device_options if key in config}
        device = self._get_device_config(**device_overrides)
        config["with_flops"] = _validate_with_flops(
            config["with_flops"], device.tx_enabled
        )
        activities = []
        if config.get("cpu_trace", True):
            activities.append(Constant.CPU_ACTIVITIES)
        if config.get("npu_trace", True):
            activities.append(Constant.NPU_ACTIVITIES)
        common = {
            "activities": activities,
            "schedule": {},
            **{key: config[key] for key in _ACLPROF_FRAMEWORK_FLAGS},
        }
        # profiler_info.json follows the field order of torch_npu's _ExperimentalConfig.
        experimental = {
            "_profiler_level": device._profiler_level,
            "_aic_metrics": device._aic_metrics,
            "_l2_cache": device._l2_cache,
            "_mstx": device._mstx,
            "_data_simplification": device._data_simplification,
            "_record_op_args": device.record_op_args,
            "_export_type": device._export_type,
            "_host_sys": device._host_sys,
            "_op_attr": device._op_attr,
            "_mstx_domain_include": device._mstx_domain_include,
            "_mstx_domain_exclude": device._mstx_domain_exclude,
            "_sys_io": device._sys_io,
            "_sys_interconnection": device._sys_interconnection,
        }
        if config.get("record_python_gc_info"):
            experimental["_record_python_gc_info"] = True
        config = {
            **config,
            "profiler_level": device._profiler_level, "export_type": device._export_type,
            "aic_metrics": device._aic_metrics, "l2_cache": device._l2_cache,
            "mstx": device.tx_enabled, "record_op_args": device.record_op_args,
            "op_attr": device._op_attr, "host_sys": device._host_sys,
            "mstx_domain_include": device._mstx_domain_include,
            "mstx_domain_exclude": device._mstx_domain_exclude,
            "sys_io": device._sys_io, "sys_interconnection": device._sys_interconnection,
        }
        if device._ftrace:
            config["ftrace"] = experimental["_ftrace"] = device._ftrace
            config["ftrace_period"] = experimental["_ftrace_period"] = device._ftrace_period
            config["ftrace_bufsize"] = experimental["_ftrace_bufsize"] = device._ftrace_bufsize
        if device.op_type_include:
            config["op_type_include"] = ",".join(device.op_type_include)
            experimental["_op_type_include"] = config["op_type_include"]
        carrier = ExperimentalConfig.__new__(ExperimentalConfig)
        state, index = _custom_profiler_config_state(self)
        values = list(state)
        values[index] = json.dumps(config, separators=(",", ":"))
        carrier.__setstate__(type(state)(values))
        return carrier, {Constant.COMMON_CONFIG: common, Constant.EXPERIMENTAL_CONFIG: experimental}

    def __str__(self):
        return _custom_profiler_config(self)
