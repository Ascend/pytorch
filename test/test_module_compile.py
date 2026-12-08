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
# Owner(s): ["module: nn"]

import unittest

import torch
import torch.nn as nn
import torch_npu
import torch_npu.testing  # noqa: F401
from torch.testing._internal.common_utils import TestCase, run_tests

RUN_NPU = torch.npu.is_available()


class TestModuleCompile(TestCase):

    @unittest.skipIf(not RUN_NPU, "requires npu")
    def test_module_compile(self):
        # Module.compile on NPU with the eager backend
        import torch._dynamo
        self.addCleanup(torch._dynamo.reset)
        m = nn.Linear(10, 10).npu()
        x = torch.randn(3, 10, device="npu")
        expected = m(x)
        m.compile(backend="eager")
        self.assertIsNotNone(m._compiled_call_impl)
        out = m(x)
        self.assertEqual(out.device.type, "npu")
        self.assertEqual(out.shape, (3, 10))
        self.assertEqual(out, expected)


if __name__ == "__main__":
    run_tests()
