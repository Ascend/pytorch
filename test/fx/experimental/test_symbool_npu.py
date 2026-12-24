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
Add validation cases for torch symbolic types on NPU:
1. PyTorch community lacks sufficient and direct API validations for symbolic bool types, so this file is added.
2. This file validates torch.SymBool (extendable for torch.SymInt, torch.SymFloat).
"""

import torch
from torch._dynamo.source import ConstantSource
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
from torch.testing._internal.common_utils import run_tests, TestCase
import sympy


device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"


class TestSymBool(TestCase):

    def setUp(self):
        self.env = ShapeEnv()
        self.source = ConstantSource("test_symbool")

    def test_symbool_creation_from_equality(self):
        tensor = torch.ones(3, 4).to(device_type)
        symbol = self.env.create_symbol(
            tensor.size(0),
            source=self.source,
            dynamic_dim=DimDynamic.DUCK,
            constraint_dim=None,
        )
        symbool = self.env.create_symboolnode(sympy.Eq(symbol, tensor.size(0)))
        self.assertIsInstance(symbool, torch.SymBool)
        self.assertTrue(bool(symbool))

    def test_symbool_creation_from_inequality(self):
        tensor = torch.ones(3, 4).to(device_type)
        symbol = self.env.create_symbol(
            tensor.size(0),
            source=ConstantSource("inequality"),
            dynamic_dim=DimDynamic.DUCK,
            constraint_dim=None,
        )
        symbool = self.env.create_symboolnode(sympy.Gt(symbol, tensor.size(0)))
        self.assertIsInstance(symbool, torch.SymBool)
        self.assertFalse(bool(symbool))

    def test_symbool_not_operation(self):
        tensor = torch.ones(3, 4).to(device_type)
        symbol = self.env.create_symbol(
            tensor.size(0),
            source=ConstantSource("not_op"),
            dynamic_dim=DimDynamic.DUCK,
            constraint_dim=None,
        )
        symbool = self.env.create_symboolnode(sympy.Eq(symbol, tensor.size(0)))
        self.assertTrue(bool(symbool))
        not_symbool = symbool.__sym_not__()
        self.assertIsInstance(not_symbool, torch.SymBool)
        self.assertFalse(bool(not_symbool))

    def test_symbool_bitwise_and(self):
        tensor = torch.ones(3, 4).to(device_type)
        symbol = self.env.create_symbol(
            tensor.size(0),
            source=ConstantSource("and_op"),
            dynamic_dim=DimDynamic.DUCK,
            constraint_dim=None,
        )
        a = self.env.create_symboolnode(sympy.Eq(symbol, tensor.size(0)))
        b = self.env.create_symboolnode(sympy.Gt(symbol, 0))
        result = a & b
        self.assertIsInstance(result, torch.SymBool)
        self.assertTrue(bool(result))

    def test_symbool_bitwise_or(self):
        tensor = torch.ones(3, 4).to(device_type)
        symbol = self.env.create_symbol(
            tensor.size(0),
            source=ConstantSource("or_op"),
            dynamic_dim=DimDynamic.DUCK,
            constraint_dim=None,
        )
        a = self.env.create_symboolnode(sympy.Eq(symbol, tensor.size(0)))
        b = self.env.create_symboolnode(sympy.Gt(symbol, 100))
        result = a | b
        self.assertIsInstance(result, torch.SymBool)
        self.assertTrue(bool(result))

    def test_symbool_int_conversion(self):
        tensor = torch.ones(3, 4).to(device_type)
        symbol = self.env.create_symbol(
            tensor.size(0),
            source=ConstantSource("to_int"),
            dynamic_dim=DimDynamic.DUCK,
            constraint_dim=None,
        )
        symbool = self.env.create_symboolnode(sympy.Eq(symbol, tensor.size(0)))
        self.assertEqual(int(symbool), 1)
        symbool_false = self.env.create_symboolnode(sympy.Gt(symbol, tensor.size(0)))
        self.assertEqual(int(symbool_false), 0)

    def test_symbool_sym_ite(self):
        tensor = torch.ones(3, 4).to(device_type)
        symbol = self.env.create_symbol(
            tensor.size(0),
            source=ConstantSource("ite"),
            dynamic_dim=DimDynamic.DUCK,
            constraint_dim=None,
        )
        pred_true = self.env.create_symboolnode(sympy.Eq(symbol, tensor.size(0)))
        result_true = torch.SymBool.__sym_ite__(pred_true, 1, 0)
        self.assertEqual(int(result_true), 1)
        pred_false = self.env.create_symboolnode(sympy.Gt(symbol, tensor.size(0)))
        result_false = torch.SymBool.__sym_ite__(pred_false, 1, 0)
        self.assertEqual(int(result_false), 0)

    def test_symbool_with_npu_tensor_metadata(self):
        tensor = torch.ones(5, 6).to(device_type)
        self.assertEqual(tensor.device.type, device_type)
        symbol = self.env.create_symbol(
            tensor.size(1),
            source=ConstantSource("metadata"),
            dynamic_dim=DimDynamic.DUCK,
            constraint_dim=None,
        )
        symbool = self.env.create_symboolnode(sympy.Eq(symbol, 6))
        self.assertIsInstance(symbool, torch.SymBool)
        self.assertTrue(bool(symbool))


if __name__ == "__main__":
    run_tests()
