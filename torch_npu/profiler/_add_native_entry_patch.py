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

import functools
import os
import weakref

import torch

from .analysis.prof_common_func._constant import print_warn_msg
from ._kineto_config import _ACLPROF_FRAMEWORK_FLAGS


original_profile_init = torch.profiler.profile.__init__


def _aclprof_activities(activities):
    cpu = torch.profiler.ProfilerActivity.CPU
    npu = torch.profiler.ProfilerActivity.PrivateUse1
    if activities is None:
        return True, True
    requested = set()
    for item in activities:
        if isinstance(item, dict):
            requested.update(item)
        else:
            requested.add(item)
    if not requested.intersection((cpu, npu)):
        print_warn_msg("ACLprof requires CPU or PrivateUse1 activities, using both by default.")
        return True, True
    return cpu in requested, npu in requested


@functools.wraps(original_profile_init)
def _custom_profile_init(self, **kwargs):
    cfg = kwargs.get("experimental_config")
    handler = kwargs.get("on_trace_ready")
    npu_handler = getattr(handler, "_npu_handler", False)
    aclprof = getattr(cfg, "_npu_config", False) and (npu_handler or cfg._backend == "aclprof")
    if aclprof:
        if npu_handler and handler._profile_ref is not None:
            raise ValueError("An NPU trace handler belongs to one profiler session")
        # Leave native collection disabled for options managed by ACLprof.
        overrides = {key: kwargs.pop(key, False) for key in _ACLPROF_FRAMEWORK_FLAGS}
        overrides["with_modules"] = kwargs.pop("with_modules", False)
        overrides["backend"] = "aclprof"
        overrides["cpu_trace"], overrides["npu_trace"] = _aclprof_activities(kwargs.get("activities"))
        if npu_handler:
            overrides.update(
                output_path=os.path.dirname(handler.prof_path),
                handler_id=handler.prof_path,
                worker_name=handler._worker_name,
            )
        kwargs["experimental_config"], profiler_config = cfg._build_aclprof_config(overrides)
        # PrivateUse1 drives the plugin even for a framework-only window.
        kwargs["activities"] = [torch.profiler.ProfilerActivity.PrivateUse1]
    original_profile_init(self, **kwargs)
    if aclprof and npu_handler:
        handler._aclprof_config = profiler_config
        handler._profile_ref = weakref.ref(self)


def _apply_native_entry_patch():
    torch.profiler.profile.__init__ = _custom_profile_init
