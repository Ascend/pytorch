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

"""
Add validation cases for torch.get_autocast_cpu_dtype on NPU:

1. PyTorch community lacks direct API validations for this API.
2. torch.get_autocast_cpu_dtype() / torch.set_autocast_cpu_dtype() are
   deprecated since PyTorch 2.4 in favor of torch.get_autocast_dtype("cpu") /
   torch.set_autocast_dtype("cpu", dtype). We keep validating the deprecated
   aliases for backward compatibility, suppressing their DeprecationWarning
   in a scoped way instead of a module-level global filter.
3. The default value is validated in a fresh subprocess (with backend
   auto-loading disabled) so global-state mutation from this or other test
   modules cannot pollute the result.
"""

import os
import subprocess
import sys
import textwrap
import warnings

import torch
from torch.testing._internal.common_utils import TestCase, run_tests


class TestGetAutocastCpuDtype(TestCase):

    @staticmethod
    def _get_autocast_cpu_dtype():
        """Read the deprecated alias with its DeprecationWarning suppressed."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return torch.get_autocast_cpu_dtype()

    @staticmethod
    def _set_autocast_cpu_dtype(dtype):
        """Set via the deprecated alias with its DeprecationWarning suppressed."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            torch.set_autocast_cpu_dtype(dtype)

    def setUp(self):
        super().setUp()
        # Save the global CPU autocast dtype via the non-deprecated API and
        # restore it unconditionally (addCleanup runs even when a test fails
        # midway), so every test is isolated and order-independent.
        self._orig_dtype = torch.get_autocast_dtype("cpu")
        self.addCleanup(torch.set_autocast_dtype, "cpu", self._orig_dtype)
        # Scope the DeprecationWarning suppression to this test only, instead
        # of a module-level global filter that would leak into other modules.
        self._warn_ctx = warnings.catch_warnings()
        self._warn_ctx.__enter__()
        self.addCleanup(self._warn_ctx.__exit__, None, None, None)
        warnings.simplefilter("ignore", DeprecationWarning)

    def test_get_autocast_cpu_dtype_default(self):
        # Verify the "true" default in a fresh subprocess, so prior global-state
        # mutation (from this module or other test modules) cannot affect it.
        env = os.environ.copy()
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        script = textwrap.dedent(
            """
            import torch

            dtype = torch.get_autocast_cpu_dtype()
            assert dtype == torch.bfloat16, f"expected bfloat16, got {dtype}"
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_get_autocast_cpu_dtype_after_set_bfloat16(self):
        # Verify dtype after explicitly setting bfloat16.
        self._set_autocast_cpu_dtype(torch.bfloat16)
        self.assertEqual(self._get_autocast_cpu_dtype(), torch.bfloat16)

    def test_get_autocast_cpu_dtype_after_set_float16(self):
        # Verify dtype after explicitly setting float16.
        self._set_autocast_cpu_dtype(torch.float16)
        self.assertEqual(self._get_autocast_cpu_dtype(), torch.float16)

    def test_get_autocast_cpu_dtype_in_autocast_context(self):
        # Verify dtype is correct inside an autocast context.
        self._set_autocast_cpu_dtype(torch.bfloat16)
        with torch.autocast(device_type="cpu"):
            self.assertEqual(self._get_autocast_cpu_dtype(), torch.bfloat16)

    def test_get_autocast_cpu_dtype_after_context_exit(self):
        # Verify dtype is restored after leaving an autocast context.
        self._set_autocast_cpu_dtype(torch.bfloat16)
        with torch.autocast(device_type="cpu", dtype=torch.float16):
            self.assertEqual(self._get_autocast_cpu_dtype(), torch.float16)
        self.assertEqual(self._get_autocast_cpu_dtype(), torch.bfloat16)


if __name__ == "__main__":
    run_tests()
