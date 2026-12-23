# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.get_gencode_flags 接口功能正确性
API 名称：torch.cuda.get_gencode_flags
API 签名：get_gencode_flags() -> str

覆盖维度表：
| 覆盖维度     | 说明                                                  | 覆盖情况                          |
|--------------|--------------------------------------------------------|-----------------------------------|
| 空/非空      | 有编译目标时非空串；arch 列表为空时必须返回空串        | 已覆盖（matches_arch_list）       |
| 枚举选项     | 输出形如 -gencode compute=compute_XX,code=kind_XX      | 已覆盖（matches_arch_list）       |
| 参数类型     | 返回类型契约 str                                       | 已覆盖（matches_arch_list）       |
| 传参与不传参 | 无参形态，仅默认调用                                   | 已覆盖（matches_arch_list）       |
| 等价类 | 空 arch 列表→空串（无加速器构建）；非空列表→拼接串；arch 表非空⇔cuda.is_available() 一致（跨 API 一致性）；重复调用可复现 | 已覆盖 |
| 正常传参     | 与源码拼接规则逐字一致（由 get_arch_list 重建）        | 已覆盖（matches_arch_list）       |
| 异常传参     | 无入参校验路径                                         | 不适用                            |
| 混合设备类型 | 返回编译期常量字符串，不涉及 Tensor 设备输入           | 不适用                            |

未覆盖项及原因：
- 未覆盖：无。空与非空两个等价类均按源码拼接规则做逐字重建对照。

注意：get_gencode_flags 为 torch/cuda/__init__.py 的 get_gencode_flags()
      实现（arch 列表为空返回 ""，否则按 "-gencode compute=compute_{a},code=
      {kind}_{a}" 以空格拼接）；本用例以相同规则重建期望串做精确对照。
      NPU 构建无 CUDA 编译目标（arch 列表为空），走「空列表 -> 空串」
      这一文档化契约分支；非空拼接分支需 CUDA 机实测。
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


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestGetGencodeFlags(TestCase):
    """Test cases for torch.cuda.get_gencode_flags flag-string contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_gencode_flags(self):
        """Guard: backend must provide both entry points."""
        if not hasattr(torch.cuda, 'get_gencode_flags'):
            self.skipTest("torch.cuda.get_gencode_flags is not provided by this backend")
        if not hasattr(torch.cuda, 'get_arch_list'):
            self.skipTest("torch.cuda.get_arch_list is not provided by this backend")

    def test_matches_arch_list(self):
        """Flags must equal the source拼接规则 rebuilt from get_arch_list.

        Source contract (__init__.py:1343-1352): "" for an empty arch list,
        else space-joined "-gencode compute=compute_{arch},code={kind}_{arch}".
        Any deviation (extra flags, wrong order, wrong separator) fails the
        exact string comparison.
        """
        self._require_gencode_flags()
        flags = torch.cuda.get_gencode_flags()
        self.assertIsInstance(flags, str)
        arch_list = torch.cuda.get_arch_list()
        if len(arch_list) == 0:
            self.assertEqual(flags, "")
        else:
            expected_parts = []
            for arch in arch_list:
                kind, arch_ver = arch.split("_")
                expected_parts.append(
                    f"-gencode compute=compute_{arch_ver},code={kind}_{arch_ver}"
                )
            self.assertEqual(flags, " ".join(expected_parts))
            self.assertNotEqual(flags, "")

    def test_returns_str(self):
        """get_gencode_flags() returns a plain str."""
        self._require_gencode_flags()
        self.assertIs(type(torch.cuda.get_gencode_flags()), str)

    def test_flags_reproducible_across_calls(self):
        """Repeated calls return the identical flags string."""
        self._require_gencode_flags()
        self.assertEqual(
            torch.cuda.get_gencode_flags(), torch.cuda.get_gencode_flags())

    def test_arch_list_presence_consistent_with_cuda_availability(self):
        """Per-backend arch-list contract: on NPU (non-CUDA) the arch list
        must be empty (arch targets are CUDA-specific, independent of
        is_available which transfer_to_npu reports True); on CUDA builds
        the list is non-empty iff torch.cuda.is_available(). This checks a
        different invariant than test_matches_arch_list (which reconstructs
        the flag string), so it is not redundant."""
        self._require_gencode_flags()
        arch_list = torch.cuda.get_arch_list()
        if self.device_name == 'npu':
            self.assertEqual(arch_list, [])
        else:
            self.assertEqual(torch.cuda.is_available(), len(arch_list) > 0,
                             "on CUDA, availability and non-empty arch list "
                             "must agree")

    def test_arch_list_entries_parse_into_kind_and_version(self):
        """Every arch entry splits into (kind, version) for the flag builder."""
        self._require_gencode_flags()
        for arch in torch.cuda.get_arch_list():
            parts = arch.split("_")
            self.assertEqual(len(parts), 2, f"unexpected arch entry: {arch!r}")
            self.assertIn(parts[0], ("sm", "compute"))


if __name__ == "__main__":
    run_tests()
