# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.merge_type_from_type_comment 接口功能正确性
API 名称：torch.merge_type_from_type_comment
API 签名：torch.merge_type_from_type_comment(decl, type_comment_decl, is_method) -> Decl

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 函数声明与类型注释声明均为非空 Decl | 已覆盖：test_merge_function_returns_decl |
| 枚举选项 | is_method 为 True/False 两种 | 已覆盖：test_merge_method_skips_self, test_is_method_false_treats_self_as_param |
|  |  | test_is_method_true_enforces_self_skip |
| 参数类型 | Decl/Decl/bool 三参数；非 Decl 报错 | 已覆盖：test_non_decl_first_argument_raises/test_non_decl_second_argument_raises |
| 传参与不传参 | 三个参数均为必填（缺 is_method 报错） | 已覆盖：test_is_method_flag_required |
| 等价类/边界值 | 注释数等于参数数时成功、零参数函数、含默认值参数 | 已覆盖：test_merge_zero_parameter_function/test_default_value_parameter_merges |
| 正常传参场景 | 合并后返回带类型标注的 Decl（含具体类型名） | 已覆盖：test_merged_decl_contains_annotation_types |
| 异常传参场景 | 注释数与参数数不一致（过少/过多/方法 self 计数错误）均抛 RuntimeError | 已覆盖：test_annotation_count_mismatch_raises |
|  |  | test_too_many_annotations_raises, test_is_method_true_enforces_self_skip |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

未覆盖项及原因：
- 本 API 只处理 JIT 源码树结构、不接收 Tensor，混合设备维度不适用。
- 合并结果的完整树形文本随版本可变，故只断言合并成功、参数计数、类型名出现及异常契约，
  不对整棵树的精确文本做硬编码断言。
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
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class Testmerge_type_from_type_comment(TestCase):
    """Test cases for torch.merge_type_from_type_comment (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    @staticmethod
    def _decl(source):
        return torch._C._parse_source_def(source).decl()

    @staticmethod
    def _type_comment(comment):
        return torch.parse_type_comment(comment)

    def test_merge_function_returns_decl(self):
        """A matching type comment merges into a typed Decl."""
        func_def = self._decl('def f(x, y):\n    pass\n')
        type_comment = self._type_comment('# type: (int, float) -> int')
        merged = torch.merge_type_from_type_comment(func_def, type_comment, False)
        self.assertEqual(type(merged).__name__, 'Decl')

    def test_merged_decl_contains_annotation_types(self):
        """Every annotation type name appears in the merged Decl tree."""
        func_def = self._decl('def f(x, y):\n    pass\n')
        type_comment = self._type_comment('# type: (int, float) -> bool')
        merged = torch.merge_type_from_type_comment(func_def, type_comment, False)
        text = str(merged)
        for name in ('int', 'float', 'bool'):
            self.assertIn(name, text)
        self.assertEqual(text.count('(param'), 2)

    def test_merge_method_skips_self(self):
        """With is_method=True one annotation covers the single non-self parameter."""
        method_def = self._decl('def m(self, x):\n    pass\n')
        type_comment = self._type_comment('# type: (int) -> int')
        merged = torch.merge_type_from_type_comment(method_def, type_comment, True)
        self.assertEqual(type(merged).__name__, 'Decl')
        self.assertEqual(str(merged).count('(param'), 2)

    def test_is_method_true_enforces_self_skip(self):
        """is_method=True removes self, so a 2-annotation comment for (self, x) overflows."""
        method_def = self._decl('def m(self, x):\n    pass\n')
        type_comment = self._type_comment('# type: (int, int) -> int')
        with self.assertRaises(RuntimeError):
            torch.merge_type_from_type_comment(method_def, type_comment, True)

    def test_is_method_false_treats_self_as_param(self):
        """is_method=False keeps self as a normal parameter needing its own annotation."""
        method_def = self._decl('def f(self, x):\n    pass\n')
        type_comment = self._type_comment('# type: (int, int) -> int')
        merged = torch.merge_type_from_type_comment(method_def, type_comment, False)
        self.assertEqual(str(merged).count('(param'), 2)

    def test_default_value_parameter_merges(self):
        """A parameter with a default value still participates in the merge."""
        func_def = self._decl('def f(x, y=3):\n    pass\n')
        type_comment = self._type_comment('# type: (int, int) -> int')
        merged = torch.merge_type_from_type_comment(func_def, type_comment, False)
        self.assertEqual(str(merged).count('(param'), 2)

    def test_annotation_count_mismatch_raises(self):
        """Too few annotations for the parameters raises RuntimeError."""
        func_def = self._decl('def f(x, y):\n    pass\n')
        type_comment = self._type_comment('# type: (int) -> int')
        with self.assertRaises(RuntimeError):
            torch.merge_type_from_type_comment(func_def, type_comment, False)

    def test_too_many_annotations_raises(self):
        """More annotations than parameters also raises RuntimeError."""
        func_def = self._decl('def f(x, y):\n    pass\n')
        type_comment = self._type_comment('# type: (int, float, str) -> int')
        with self.assertRaises(RuntimeError):
            torch.merge_type_from_type_comment(func_def, type_comment, False)

    def test_merge_zero_parameter_function(self):
        """A zero-parameter function merges with an empty-arg type comment."""
        func_def = self._decl('def g():\n    pass\n')
        type_comment = self._type_comment('# type: () -> int')
        merged = torch.merge_type_from_type_comment(func_def, type_comment, False)
        self.assertEqual(type(merged).__name__, 'Decl')
        self.assertEqual(str(merged).count('(param'), 0)

    def test_non_decl_first_argument_raises(self):
        """A non-Decl first argument is rejected with TypeError."""
        type_comment = self._type_comment('# type: (int) -> int')
        with self.assertRaises(TypeError):
            torch.merge_type_from_type_comment('not-a-decl', type_comment, False)

    def test_non_decl_second_argument_raises(self):
        """A non-Decl type comment argument is rejected with TypeError."""
        func_def = self._decl('def f(x):\n    pass\n')
        with self.assertRaises(TypeError):
            torch.merge_type_from_type_comment(func_def, 'not-a-decl', False)

    def test_is_method_flag_required(self):
        """is_method is required; omitting it raises TypeError."""
        func_def = self._decl('def f(x):\n    pass\n')
        type_comment = self._type_comment('# type: (int) -> int')
        with self.assertRaises(TypeError):
            torch.merge_type_from_type_comment(func_def, type_comment)


if __name__ == "__main__":
    run_tests()
