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
# Owner(s): ["module: generator"]
"""
Add validation cases for torch.Generator.graphsafe_get_state on NPU:
1. PyTorch community lacks direct test coverage for graphsafe_get_state.
2. This file validates graphsafe_get_state and graphsafe_set_state (extendable).
"""

import torch
from torch.testing._internal.common_utils import TestCase, run_tests

device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"
HAS_NPU = acc is not None and acc.type == "npu"


class TestGeneratorGraphsafeGetState(TestCase):

    def test_graphsafe_get_state_shares_state_on_npu(self):
        if not HAS_NPU:
            self.skipTest("NPU not available")
        g = torch.Generator(device=device_type)
        g.manual_seed(42)
        shared = g.graphsafe_get_state()
        self.assertIsInstance(shared, torch.Generator)
        self.assertIsNot(shared, g)
        self.assertEqual(shared.initial_seed(), 42)
        g.manual_seed(7)
        self.assertEqual(shared.initial_seed(), 7)

    def test_graphsafe_set_state_switches_state_on_npu(self):
        if not HAS_NPU:
            self.skipTest("NPU not available")
        ref = torch.Generator(device=device_type)
        ref.manual_seed(7)
        expected_a = torch.rand(3, generator=ref, device=device_type)
        expected_b = torch.rand(3, generator=ref, device=device_type)
        g1 = torch.Generator(device=device_type)
        g1.manual_seed(7)
        g2 = torch.Generator(device=device_type)
        g2.manual_seed(100)
        g2.graphsafe_set_state(g1.graphsafe_get_state())
        self.assertEqual(g2.initial_seed(), 7)
        self.assertEqual(torch.rand(3, generator=g1, device=device_type), expected_a)
        self.assertEqual(torch.rand(3, generator=g2, device=device_type), expected_b)


if __name__ == "__main__":
    run_tests()
