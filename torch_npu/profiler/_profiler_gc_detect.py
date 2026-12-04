# Copyright (c) 2024, Huawei Technologies.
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

import gc
import os
import struct

from torch_npu._C._profiler import (
    _get_syscnt_enable,
    _get_syscnt,
    _get_monotonic
)
from ..utils._error_code import ErrCode, prof_error
from ._profiler_path_creator import ProfPathCreator
from .analysis.prof_common_func._constant import Constant, print_error_msg, print_warn_msg
from .analysis.prof_common_func._file_manager import FileManager
from .analysis.prof_common_func._path_manager import ProfilerPathManager

__all__ = []


class ProfGCDetector:

    SAVE_FILE = "torch.gc_record"
    START_PHASE = "start"
    STOP_PHASE = "stop"

    ACLPROF_BATCH_SIZE = 256

    def __init__(self, threshold: float, *, framework_dir=None) -> None:
        self.framework_dir = framework_dir
        self.owner_pid = os.getpid() if framework_dir else None
        self.threshold = threshold * Constant.NS_TO_MS
        self.time_info = {}
        self.save_info = []
        self.get_cur_ts = _get_syscnt if _get_syscnt_enable() else _get_monotonic

    def start(self):
        if self.gc_callback not in gc.callbacks:
            gc.callbacks.append(self.gc_callback)

    def stop(self):
        if self.gc_callback in gc.callbacks:
            gc.callbacks.remove(self.gc_callback)
        self.time_info.clear()
        self.save()
        self.save_info = []

    def save(self):
        if not self.save_info or (self.owner_pid is not None and os.getpid() != self.owner_pid):
            return
        records = self.save_info
        if self.framework_dir is not None:
            self.save_info = []
        byte_arr = bytearray()
        for item in records:
            byte_arr.extend(struct.pack(Constant.GC_RECORD_FORMAT, *item))
        framework_dir = self.framework_dir or ProfilerPathManager.get_fwk_path(ProfPathCreator().get_prof_dir())
        output_path = os.path.join(framework_dir, self.SAVE_FILE)
        try:
            FileManager.create_bin_file_by_path(output_path, bytes(byte_arr), append=self.framework_dir is not None)
        except Exception:
            print_error_msg(f"Can't create file: {output_path}" + prof_error(ErrCode.SYSCALL))

    def gc_callback(self, phase, info):
        pid = os.getpid()
        if self.owner_pid is not None and pid != self.owner_pid:
            return
        time_ns = _get_monotonic()
        if phase == self.START_PHASE:
            self.time_info[pid] = (time_ns, self.get_cur_ts())
        elif phase == self.STOP_PHASE:
            if pid not in self.time_info:
                print_warn_msg("Invalid pid in GC detect.")
            elif time_ns - self.time_info[pid][0] >= self.threshold:
                gc_info = (pid, self.time_info[pid][1], self.get_cur_ts())
                self.save_info.append(gc_info)
                if self.framework_dir is not None and len(self.save_info) >= self.ACLPROF_BATCH_SIZE:
                    self.save()
        else:
            print_warn_msg("Invalid GC detect phase.")


_aclprof_gc_detector = None


def _start_aclprof_gc(framework_dir):
    global _aclprof_gc_detector
    _aclprof_gc_detector = ProfGCDetector(0, framework_dir=framework_dir)
    _aclprof_gc_detector.start()


def _stop_aclprof_gc():
    global _aclprof_gc_detector
    detector, _aclprof_gc_detector = _aclprof_gc_detector, None
    if detector is not None:
        detector.stop()
