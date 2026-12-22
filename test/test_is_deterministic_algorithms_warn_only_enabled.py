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
Add validation cases for torch.is_deterministic_algorithms_warn_only_enabled on NPU:
1. PyTorch community lacks direct API validations for this API, so this file is added.
2. This file validates torch.is_deterministic_algorithms_warn_only_enabled API functionality (extendable).
"""

import torch
from torch.testing._internal.common_utils import TestCase, run_tests


class TestIsDeterministicAlgorithmsWarnOnlyEnabled(TestCase):

    def setUp(self):
        super().setUp()
        previous_enabled = torch.are_deterministic_algorithms_enabled()
        previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        self.addCleanup(
            torch.use_deterministic_algorithms,
            previous_enabled,
            warn_only=previous_warn_only,
        )

    def test_default_state(self):
        # Verify default state returns False
        result = torch.is_deterministic_algorithms_warn_only_enabled()
        self.assertFalse(result)

    def test_warn_only_true(self):
        # Verify returns True after use_deterministic_algorithms(True, warn_only=True)
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())

    def test_warn_only_false(self):
        # Verify returns False after use_deterministic_algorithms(True, warn_only=False)
        torch.use_deterministic_algorithms(True, warn_only=False)
        self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())

    def test_state_toggle(self):
        # Verify state toggles correctly
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())

        torch.use_deterministic_algorithms(True, warn_only=False)
        self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())

        torch.use_deterministic_algorithms(True, warn_only=True)
        self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())

    def test_after_disable(self):
        # Verify returns False after disabling deterministic algorithms
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())

        torch.use_deterministic_algorithms(False)
        self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())


if __name__ == "__main__":
    run_tests()
