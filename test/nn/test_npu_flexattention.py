# Copyright (c) 2026, Huawei Technologies Co., Ltd
"""Verify flex_attention actually runs in eager and inductor modes on NPU."""

from __future__ import annotations

import inspect

import torch
from torch.nn.attention.flex_attention import flex_attention
from torch.testing._internal.common_utils import run_tests, TestCase

from version_mark import runIfVersion


def _noop_score_mod(score, b, h, m, n):
    return score


class TestNpuFlexAttention(TestCase):
    def test_eager_flex_attention(self):
        import torch_npu  # noqa: F401

        torch.nn.attention.flex_attention._FLEX_ATTENTION_DISABLE_COMPILE_DEBUG = True

        B, H, S, D = 2, 4, 128, 64
        q = torch.randn(B, H, S, D, device="npu", dtype=torch.float32)
        k = torch.randn(B, H, S, D, device="npu", dtype=torch.float32)
        v = torch.randn(B, H, S, D, device="npu", dtype=torch.float32)

        output = flex_attention(q, k, v, score_mod=_noop_score_mod)
        self.assertEqual(
            output.shape, (B, H, S, D), msg=f"eager: unexpected shape {output.shape}"
        )
        print("  eager flex_attention OK")

    def test_npu_flex_attention_autocast(self):
        import torch_npu  # noqa: F401

        torch.nn.attention.flex_attention._FLEX_ATTENTION_DISABLE_COMPILE_DEBUG = True
        torch.manual_seed(0)

        batch_size = 2
        num_heads = 4
        sequence_length = 16
        head_dim = 32

        shape = (batch_size, num_heads, sequence_length, head_dim)
        query = torch.randn(shape, device="npu", dtype=torch.float32)
        key = torch.randn(shape, device="npu", dtype=torch.float32)
        value = torch.randn(shape, device="npu", dtype=torch.float32)

        # Keep an FP32 result as a numerical reference.
        expected = flex_attention(query, key, value)
        self.assertEqual(expected.device.type, "npu")
        self.assertEqual(expected.dtype, torch.float32)

        with torch.autocast(device_type="npu", dtype=torch.bfloat16):
            self.assertTrue(torch.is_autocast_enabled("npu"))
            actual = flex_attention(query, key, value)

        self.assertEqual(actual.device.type, "npu")
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(
            actual.float(),
            expected,
            rtol=2e-2,
            atol=2e-2,
        )
        print("  autocast flex_attention OK")

    @runIfVersion(min="2.17")
    def test_compiled_flex_attention_out_dtype(self):
        import torch_npu

        generator = torch.Generator(device="npu").manual_seed(6885)
        inputs = [
            torch.randn(
                1, 2, 128, 64, device="npu", dtype=torch.float32, generator=generator
            )
            for _ in range(3)
        ]
        query, key, value = [tensor.cpu() for tensor in inputs]
        scores = (query @ key.transpose(-1, -2)) / query.size(-1) ** 0.5
        expected = torch.softmax(scores, dim=-1) @ value
        cases = [{}]
        if "out_dtype" in inspect.signature(flex_attention).parameters:
            cases.extend([{"out_dtype": None}, {"out_dtype": torch.float32}])

        compiled = torch.compile(flex_attention, backend="inductor", fullgraph=True)
        for options in cases:
            output = compiled(*inputs, _noop_score_mod, **options)
            torch_npu.npu.synchronize()
            self.assertEqual(output.device, inputs[0].device)
            torch.testing.assert_close(
                output.cpu(), expected, rtol=1e-3, atol=1e-3
            )


if __name__ == "__main__":
    run_tests()
