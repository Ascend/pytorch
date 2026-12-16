# Copyright (c) 2026, Huawei Technologies Co., Ltd
"""Verify flex_attention actually runs in eager and inductor modes on NPU."""

from __future__ import annotations

import os
import subprocess
import sys

import torch
from torch.nn.attention.flex_attention import flex_attention


def _noop_score_mod(score, b, h, m, n):
    return score


def _run_score_mod_regression():
    # Keep this import order: the function reference must exist before NPU
    # installs its FlexAttention wrapper.
    from torch.nn.attention.flex_attention import (
        create_block_mask,
        flex_attention,
        noop_mask,
    )

    import torch_npu  # noqa: F401
    import torch_npu._inductor  # noqa: F401

    torch.manual_seed(0)
    batch, heads, sequence, head_dim = 1, 1, 128, 64

    def score_mod(score, _batch, _head, _q_idx, _kv_idx):
        return score * 2

    block_mask = create_block_mask(
        noop_mask, batch, heads, sequence, sequence, device="npu"
    )
    q = torch.randn(batch, heads, sequence, head_dim, device="npu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    grad_out = torch.randn_like(q)

    def run(fn):
        q_ = q.detach().clone().requires_grad_(True)
        k_ = k.detach().clone().requires_grad_(True)
        v_ = v.detach().clone().requires_grad_(True)
        output = fn(q_, k_, v_, score_mod=score_mod, block_mask=block_mask)
        output.backward(grad_out)
        return q_.grad, k_.grad, v_.grad

    eager_grads = run(flex_attention)
    compiled_grads = run(torch.compile(flex_attention, fullgraph=True))
    for name, eager, compiled in zip(("dQ", "dK", "dV"), eager_grads, compiled_grads):
        torch.testing.assert_close(
            eager, compiled, atol=2e-5, rtol=2e-5, msg=lambda msg: f"{name}: {msg}"
        )


# ── test 1: eager mode ──────────────────────────────────────────────────


def test_eager_flex_attention():
    import torch_npu  # noqa: F401
    torch.nn.attention.flex_attention._FLEX_ATTENTION_DISABLE_COMPILE_DEBUG = True

    B, H, S, D = 2, 4, 128, 64
    q = torch.randn(B, H, S, D, device="npu", dtype=torch.float32)
    k = torch.randn(B, H, S, D, device="npu", dtype=torch.float32)
    v = torch.randn(B, H, S, D, device="npu", dtype=torch.float32)

    output = flex_attention(q, k, v, score_mod=_noop_score_mod)
    assert output.shape == (B, H, S, D), f"eager: unexpected shape {output.shape}"
    print("  eager flex_attention OK")


# ── test 2: autocast ────────────────────────────────────────────────────


def test_npu_flex_attention_autocast():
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
    assert expected.device.type == "npu"
    assert expected.dtype == torch.float32

    with torch.autocast(device_type="npu", dtype=torch.bfloat16):
        assert torch.is_autocast_enabled("npu")
        actual = flex_attention(query, key, value)

    assert actual.device.type == "npu"
    assert actual.dtype == torch.bfloat16
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual.float(),
        expected,
        rtol=2e-2,
        atol=2e-2,
    )
    print("  autocast flex_attention OK")


def test_npu_flex_attention_score_mod_without_wrapper_metadata():
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        return

    subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--run-score-mod-regression"],
        check=True,
    )


if __name__ == "__main__":
    if "--run-score-mod-regression" in sys.argv:
        _run_score_mod_regression()
        raise SystemExit
    test_eager_flex_attention()
    test_npu_flex_attention_autocast()
    test_npu_flex_attention_score_mod_without_wrapper_metadata()
    print("PASS: NPU FlexAttention eager + inductor execution.")
