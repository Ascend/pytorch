# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.SymFloat.conjugate 接口功能正确性
API 名称：torch.SymFloat.conjugate
API 签名：conjugate(self) -> SymFloat
         （源码 torch/__init__.py L1060-L1062：实例方法，非 property；
          返回 self 本身——浮点数的复共轭是其自身）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义；操作对象为已构造的         | 不适用                             |
|              | SymFloat 节点                          |                                    |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无显式入参（self 即全部输入）          | 已覆盖（returns_self）             |
| 传参与不传参 | 仅无参形态；传入多余参数必须抛 TypeError | 已覆盖（takes_no_arguments）      |
| 等价类/边界  | 正数 / 负数两类符号值 hint             | 已覆盖（returns_self、             |
|              |                                        | value_unchanged、on_negative_value）|
| 正常传参     | 返回同一对象（assertIs）且具体化浮点   | 已覆盖（returns_self、             |
|              | 值不变                                 | value_unchanged）                  |
| 异常传参     | 无参方法传入多余位置参数必须 TypeError | 已覆盖（takes_no_arguments）       |
| 混合设备类型 | 纯符号标量，无设备语义                 | 不适用                             |

未覆盖项及原因：
- 未覆盖：非有限值（inf/nan）符号节点的 conjugate。ShapeEnv.create_symbol
  的 hint 必须为有限实数，无法在符号环境构造 inf/nan 节点，不做伪对照。

注意：torch.sym_float(3.0) 按源码（torch/__init__.py L1204-L1208）对普通
     float 直接回退 builtins.float，返回的并非 SymFloat，因此本文件按上游
     测试（test/dynamo/test_activation_checkpointing.py L3158-L3174）的
     ShapeEnv + SymNode 方式构造真实 SymFloat，并用独立用例固化
     torch.sym_float(3.0) 的回退契约。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 仅在补充测试真正运行（RUN_FLAG）时才探测设备：默认 CI 收集会被类级
# skipUnless 跳过，此时不做 torch_npu 导入与 NPU/CUDA 设备初始化，避免
# 不必要的探测开销；被跳过时 DEVICE_NAME 仅为占位值 'cpu'。
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase. This file does not compare floating point tensors, so the
    # fallback is safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


def _new_sym_float(value):
    """Build a real torch.SymFloat carrying a symbolic float node whose hint
    is `value`, following the upstream ShapeEnv + SymNode recipe."""
    from torch._dynamo.source import ConstantSource
    from torch.fx.experimental.sym_node import SymNode
    from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

    shape_env = ShapeEnv()
    symbol = shape_env.create_symbol(
        value,
        source=ConstantSource("supplement_symfloat"),
        dynamic_dim=DimDynamic.DUCK,
        constraint_dim=None,
        positive=value >= 0,
    )
    return torch.SymFloat(SymNode(symbol, shape_env, float, hint=value))


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestSymFloatConjugate(TestCase):
    """Test cases for torch.SymFloat.conjugate."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_conjugate_returns_self(self):
        """conjugate() returns the very same SymFloat object (not a copy)."""
        sf = _new_sym_float(0.5)
        result = sf.conjugate()
        self.assertIs(result, sf)
        self.assertIsInstance(result, torch.SymFloat)

    def test_conjugate_value_unchanged(self):
        """Concretizing the conjugate keeps the symbolic hint value."""
        sf = _new_sym_float(0.5)
        self.assertEqual(float(sf.conjugate()), 0.5)

    def test_conjugate_on_negative_value(self):
        """conjugate() is the identity for negative symbolic floats too."""
        sf = _new_sym_float(-2.5)
        self.assertIs(sf.conjugate(), sf)
        self.assertEqual(float(sf.conjugate()), -2.5)

    def test_conjugate_takes_no_arguments(self):
        """conjugate() is a zero-argument method: extra args raise TypeError."""
        sf = _new_sym_float(0.5)
        with self.assertRaises(TypeError):
            sf.conjugate(0)

    def test_sym_float_on_plain_float_returns_builtin_float(self):
        """torch.sym_float(3.0) falls back to builtins.float per the source."""
        result = torch.sym_float(3.0)
        self.assertNotIsInstance(result, torch.SymFloat)
        self.assertEqual(result, 3.0)
        self.assertEqual(result.conjugate(), 3.0)


if __name__ == "__main__":
    run_tests()
