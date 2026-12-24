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
Add validation cases for torch.nn APIs on NPU:
1. PyTorch community lacks sufficient and direct API validations for some APIs, so this file is added.
2. This file validates torch.nn.attention.SDPBackend (extendable).
"""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.testing._internal.common_utils import TestCase, run_tests


class TestSDPBackend(TestCase):
    """Validates torch.nn.attention.SDPBackend enum on NPU."""

    def test_all_enum_members_exist(self):
        members = ["ERROR", "MATH", "FLASH_ATTENTION",
                   "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "OVERRIDEABLE"]
        for name in members:
            member = getattr(SDPBackend, name)
            self.assertIsInstance(member, SDPBackend)

    def test_enum_name_property(self):
        expected = {
            SDPBackend.ERROR: "ERROR",
            SDPBackend.MATH: "MATH",
            SDPBackend.FLASH_ATTENTION: "FLASH_ATTENTION",
            SDPBackend.EFFICIENT_ATTENTION: "EFFICIENT_ATTENTION",
            SDPBackend.CUDNN_ATTENTION: "CUDNN_ATTENTION",
            SDPBackend.OVERRIDEABLE: "OVERRIDEABLE",
        }
        for member, name in expected.items():
            self.assertEqual(member.name, name)

    def test_enum_value_property(self):
        expected = {
            SDPBackend.ERROR: -1,
            SDPBackend.MATH: 0,
            SDPBackend.FLASH_ATTENTION: 1,
            SDPBackend.EFFICIENT_ATTENTION: 2,
            SDPBackend.CUDNN_ATTENTION: 3,
            SDPBackend.OVERRIDEABLE: 4,
        }
        for member, val in expected.items():
            self.assertEqual(member.value, val)

    def test_member_isinstance(self):
        self.assertIsInstance(SDPBackend.MATH, SDPBackend)
        self.assertIsInstance(SDPBackend.FLASH_ATTENTION, SDPBackend)

    def test_enum_identity(self):
        self.assertIs(SDPBackend.MATH, SDPBackend.MATH)

    def test_enum_equality(self):
        self.assertEqual(SDPBackend.MATH, SDPBackend.MATH)

    def test_sdpa_kernel_single_backend(self):
        device = "npu"
        q = torch.randn(2, 4, 8, 16, device=device)
        k = torch.randn(2, 4, 8, 16, device=device)
        v = torch.randn(2, 4, 8, 16, device=device)
        with sdpa_kernel(SDPBackend.MATH):
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        self.assertEqual(out.shape, (2, 4, 8, 16))

    def test_sdpa_kernel_list_backend(self):
        device = "npu"
        q = torch.randn(2, 4, 8, 16, device=device)
        k = torch.randn(2, 4, 8, 16, device=device)
        v = torch.randn(2, 4, 8, 16, device=device)
        with sdpa_kernel([SDPBackend.MATH]):
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        self.assertEqual(out.shape, (2, 4, 8, 16))

    def test_sdpa_kernel_set_priority(self):
        device = "npu"
        q = torch.randn(2, 4, 8, 16, device=device)
        k = torch.randn(2, 4, 8, 16, device=device)
        v = torch.randn(2, 4, 8, 16, device=device)
        with sdpa_kernel([SDPBackend.MATH], set_priority=True):
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        self.assertEqual(out.shape, (2, 4, 8, 16))

    def test_sdpa_kernel_raises_on_invalid(self):
        with self.assertRaises((TypeError, ValueError, AssertionError)):
            with sdpa_kernel("invalid"):
                pass

    def test_sdpbackend_exists(self):
        self.assertTrue(hasattr(SDPBackend, 'MATH'))


if __name__ == "__main__":
    run_tests()
