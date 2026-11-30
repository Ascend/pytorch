# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.SymFloat.hex 接口功能正确性
API 名称：torch.SymFloat.hex
API 签名：hex(self) -> str
         （源码 torch/__init__.py L1064-L1066：实例方法，非 property；
          返回 self.node.guard_float("", 0).hex()，即具体化浮点值后调用
          builtins.float.hex 得到的十六进制字符串）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义；返回值为非空字符串         | 已覆盖（returns_str、              |
|              |                                        | round_trips_to_hint_value）        |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无显式入参；返回类型固定为 str         | 已覆盖（returns_str）              |
| 传参与不传参 | 仅无参形态；传入多余参数必须抛 TypeError | 已覆盖（takes_no_arguments）      |
| 等价类/边界  | 不同符号值（0.5 / 2.5）；与内置       | 已覆盖（round_trips_to_hint_value、|
|              | float.hex 的等价性                     | matches_builtin_float_hex、        |
|              |                                        | hex_on_another_value）             |
| 正常传参     | hex 结果可被 float.fromhex 精确还原    | 已覆盖（round_trips_to_hint_value）|
| 异常传参     | 无参方法传入多余位置参数必须 TypeError | 已覆盖（takes_no_arguments）       |
| 混合设备类型 | 纯符号标量，无设备语义                 | 不适用                             |

未覆盖项及原因：
- 未覆盖：非有限值（inf/nan）的 hex 形式（'inf'/'nan'）。ShapeEnv.
  create_symbol 的 hint 必须为有限实数，无法在符号环境构造 inf/nan 节点，
  不做伪对照。

注意：torch.sym_float(3.0) 对普通 float 直接回退 builtins.float（不产生
     SymFloat），本文件按上游测试的 ShapeEnv + SymNode 方式构造真实
     SymFloat（构造细节见 test_torch_SymFloat_conjugate.py）。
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
class TestSymFloatHex(TestCase):
    """Test cases for torch.SymFloat.hex."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_hex_returns_str(self):
        """hex() returns a Python str."""
        sf = _new_sym_float(0.5)
        self.assertIsInstance(sf.hex(), str)

    def test_hex_round_trips_to_hint_value(self):
        """float.fromhex(hex()) recovers the symbolic hint value exactly."""
        sf = _new_sym_float(0.5)
        self.assertEqual(float.fromhex(sf.hex()), 0.5)

    def test_hex_matches_builtin_float_hex(self):
        """hex() agrees with builtins float hex of the concretized value."""
        sf = _new_sym_float(0.5)
        self.assertEqual(sf.hex(), float(sf).hex())

    def test_hex_on_another_value(self):
        """hex() stays consistent for a different symbolic float value."""
        sf = _new_sym_float(2.5)
        self.assertEqual(float.fromhex(sf.hex()), 2.5)
        self.assertEqual(sf.hex(), float(sf).hex())

    def test_hex_takes_no_arguments(self):
        """hex() is a zero-argument method: extra args raise TypeError."""
        sf = _new_sym_float(0.5)
        with self.assertRaises(TypeError):
            sf.hex(16)


if __name__ == "__main__":
    run_tests()
