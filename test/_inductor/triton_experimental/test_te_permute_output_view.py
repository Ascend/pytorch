# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.

import torch
import torch_npu  # noqa: F401
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TestCase, run_tests


class TestPermuteOutputView(TestCase):
    def _compile(self, fn):
        return torch.compile(
            fn,
            fullgraph=True,
            options={"npu_backend": "triton_experimental"},
        )

    def test_output_only_permute_keeps_view(self):
        # (x.sum(1)).t():permute 只被图输出消费,直接返回零拷贝视图:
        # 数值/stride 与 eager 一致,且不再生成 t 的恒等自拷贝 kernel
        # (不带补丁时会多一个 triton_unk_fused_t_1)。
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")
        fn = lambda x: (x.sum(1)).t()  # noqa: E731
        x = torch.randn(16, 32, 64, device="npu", dtype=torch.float16)
        expected = fn(x)
        actual, (code,) = run_and_get_code(self._compile(fn), x)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)
        self.assertEqual(actual.stride(), expected.stride())
        self.assertNotIn("fused_t_", code)


if __name__ == "__main__":
    run_tests()
