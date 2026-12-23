# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.hub.help 接口功能正确性
API 名称：torch.hub.help
API 签名：help(github, model, force_reload=False, skip_validation=False,
         trust_repo="check") -> str | None（源码 torch/hub.py:526-573：
         下载/定位仓库后从 hubconf.py 取 entrypoint 并返回其 __doc__）。

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                        |
|--------------|---------------------------------------------|-------------------------------------------------|
| 空/非空      | 合法调用返回非空 docstring（需网络，跳过）  | 未覆盖及原因：真实仓库 docstring 返回值依赖     |
|              |                                             | github.com 下载，离线环境无法构造稳定断言       |
| 枚举选项     | trust_repo 取 "check"/True/False 三种选项   | 已覆盖（signature_contract 断言默认值）         |
| 参数类型     | github/model 为 str（无默认值，inspect 以 | 已覆盖（signature_contract）                    |
|              | Parameter.empty 表示）；布尔与选项参数类型 |                                                 |
| 传参与不传参 | github/model 必传；缺参触发 TypeError       | 已覆盖（missing_arguments_raise_type_error）    |
| 等价类/边界  | github 串：无"/"、多"/"、空串三类非法边界   | 已覆盖（malformed_github_...）                  |
| 正常传参     | 触网前的参数解析与签名契约                  | 已覆盖（signature_contract）                    |
| 异常传参     | 非法 github 串在触网前抛 ValueError         | 已覆盖（malformed_github_missing_slash、        |
|              |                                             | too_many_slashes、empty_string）                |
| 混合设备类型 | 仓库文档获取与设备类型无关                  | 不适用                                          |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.hub.help 是纯 Python 实现（实测为 torch.hub 模块内的函数），不在
  torch_npu.npu.__all__ 内、未换绑，与加速器后端无关。
- 依赖网络的用例按环境原因 SKIP，属合法环境 SKIP。

未覆盖项及原因：
- 未覆盖：合法 github 串 + 真实仓库的端到端 docstring 返回。该路径必须
  下载 github 仓库（_get_cache_or_reload -> download_url_to_file），
  离线环境不可执行；相关用例在未设置 RUN_TORCH_HUB_NETWORK_TESTS=1 时
  以 skipTest("requires network access to github.com") 显式跳过，
  不会静默吞掉。
- 未覆盖：model 名不存在（_load_entry_from_hubconf 的 ValueError 路径）。
  该校验发生在仓库下载与 hubconf 导入之后，同样依赖网络。

注意：非法 github 串在 _parse_repo_info 的 repo_info.split("/") 处
     （torch/hub.py:199）即抛 ValueError，发生在任何 urlopen/下载之前，
     属于可离线真实执行的校验路径。
     github/model 形参无默认值，inspect 在 2.15 下以 inspect.Parameter.empty
     （即 <class 'inspect._empty'>）表示，而非 None；断言据此取空表示。
"""
import inspect
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Probe the device only when the supplement tests really run (RUN_FLAG): the
# default CI collection is skipped by the class-level skipUnless, so no
# torch_npu import and no NPU/CUDA device init happen; when the suite is
# skipped DEVICE_NAME is only the placeholder 'cpu'.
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
class TestHubHelp(TestCase):
    """Test cases for torch.hub.help (offline-verifiable paths only)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_signature_contract(self):
        """The published signature matches hub.py:526 exactly."""
        signature = inspect.signature(torch.hub.help)
        self.assertEqual(
            list(signature.parameters.keys()),
            ["github", "model", "force_reload", "skip_validation", "trust_repo"],
        )
        # github/model are positional-required: inspect reports the empty
        # marker (inspect.Parameter.empty), not None, for missing defaults.
        self.assertIs(
            signature.parameters["github"].default, inspect.Parameter.empty
        )
        self.assertIs(
            signature.parameters["model"].default, inspect.Parameter.empty
        )
        self.assertIs(signature.parameters["force_reload"].default, False)
        self.assertIs(signature.parameters["skip_validation"].default, False)
        self.assertEqual(signature.parameters["trust_repo"].default, "check")

    def test_malformed_github_missing_slash(self):
        """github without '/' fails at split('/') before any network access."""
        with self.assertRaises(ValueError):
            torch.hub.help("pytorchvision", "resnet18")

    def test_malformed_github_too_many_slashes(self):
        """github with more than one '/' cannot unpack owner/name."""
        with self.assertRaises(ValueError):
            torch.hub.help("owner/repo/extra", "resnet18")

    def test_malformed_github_empty_string(self):
        """An empty github string is rejected before touching the network."""
        with self.assertRaises(ValueError):
            torch.hub.help("", "resnet18")

    def test_missing_arguments_raise_type_error(self):
        """github and model are required positional arguments."""
        with self.assertRaises(TypeError):
            torch.hub.help()
        with self.assertRaises(TypeError):
            torch.hub.help("pytorch/vision")

    def test_real_repo_docstring_requires_network(self):
        """End-to-end path: only run when explicitly opted in via env var."""
        if os.environ.get("RUN_TORCH_HUB_NETWORK_TESTS") != "1":
            self.skipTest("requires network access to github.com")
        doc = torch.hub.help(
            "pytorch/vision:0.10",
            "resnet18",
            trust_repo=True,
            force_reload=False,
        )
        self.assertIsInstance(doc, str)
        self.assertTrue(doc)


if __name__ == "__main__":
    run_tests()
