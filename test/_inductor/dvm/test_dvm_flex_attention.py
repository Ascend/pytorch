import os
import subprocess
import sys
import tempfile
import textwrap
import unittest


class TestDVMFlexAttention(unittest.TestCase):
    @unittest.skip(
        "DVM FlexAttention has no compilable choices in the current DVM backend"
    )
    def test_composed_mask_pointwise_lowerings(self):
        script = textwrap.dedent(
            r"""
            import math
            import sys

            import torch
            import torch_npu
            import torch_npu._inductor  # noqa: F401
            from torch.nn.attention.flex_attention import (
                and_masks,
                create_block_mask,
                flex_attention,
                or_masks,
            )

            try:
                __import__("torch_npu._C.dvm")
            except ImportError as exc:
                print(f"__SKIP__: dvm is not available: {exc}")
                sys.exit(0)

            torch.npu.set_device(0)
            torch.manual_seed(2026)
            B, H, S, D = 2, 4, 128, 64
            positions = torch.tensor(
                [[0, 0, 0, 0, 1, 1, 1, 1] * 16] * B,
                device="npu",
                dtype=torch.int32,
            )

            def causal(b, h, q, kv):
                return q >= kv

            def document(b, h, q, kv):
                return positions[b, q] == positions[b, kv]

            def not_document(b, h, q, kv):
                return ~document(b, h, q, kv)

            def remainder_score(score, b, h, q, kv):
                return score + ((q - kv) % 3) * 0.125

            indices = torch.arange(S, device="npu")
            causal_dense = indices[:, None] >= indices[None, :]
            document_dense = positions[:, :, None] == positions[:, None, :]
            cases = [
                ("remainder", or_masks(causal, document),
                 causal_dense | document_dense, remainder_score),
                ("and", and_masks(causal, document),
                 causal_dense & document_dense, None),
                ("or_not", or_masks(causal, not_document),
                 causal_dense | ~document_dense, None),
            ]
            for name, mask, dense_mask, score_mod in cases:
                torch._dynamo.reset()
                inputs = [
                    torch.randn(B, H, S, D, device="npu", dtype=torch.float16,
                                requires_grad=True)
                    for _ in range(3)
                ]
                block_mask = create_block_mask(
                    mask, B=B, H=H, Q_LEN=S, KV_LEN=S, device="npu"
                )

                def forward(q, k, v, block_mask):
                    return flex_attention(
                        q, k, v, block_mask=block_mask, score_mod=score_mod
                    )

                actual = torch.compile(forward, fullgraph=True)(*inputs, block_mask)
                grad_out = torch.randn_like(actual)
                actual_grads = torch.autograd.grad(actual, inputs, grad_out)

                reference_inputs = [
                    x.detach().float().requires_grad_(True) for x in inputs
                ]
                q, k, v = reference_inputs
                scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)
                if score_mod is not None:
                    scores = scores + (
                        (indices[:, None] - indices[None, :]) % 3
                    ) * 0.125
                expected = scores.masked_fill(
                    ~dense_mask[:, None], float("-inf")
                ).softmax(dim=-1) @ v
                expected_grads = torch.autograd.grad(
                    expected, reference_inputs, grad_out.float()
                )
                torch.testing.assert_close(
                    actual.float(), expected, atol=0.01, rtol=0.01
                )
                for actual_grad, expected_grad in zip(actual_grads, expected_grads):
                    torch.testing.assert_close(
                        actual_grad.float(), expected_grad, atol=0.03, rtol=0.03
                    )
                torch.npu.synchronize()
                print(f"COMPOSED_MASK_OK: {name}", flush=True)
            """
        )

        with tempfile.TemporaryDirectory(prefix="dvm_flex_composed_") as tmp_dir:
            env = os.environ.copy()
            env["TORCHINDUCTOR_NPU_BACKEND"] = "dvm"
            env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
            env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
            env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(tmp_dir, "cache")
            env["TRITON_CACHE_DIR"] = os.path.join(tmp_dir, "triton")
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

        if "__SKIP__:" in proc.stdout:
            self.skipTest(proc.stdout.strip())
        self.assertEqual(proc.returncode, 0, proc.stdout)
        for name in ("and", "or_not", "remainder"):
            self.assertIn(f"COMPOSED_MASK_OK: {name}", proc.stdout)

    @unittest.skip(
        "DVM FlexAttention has no compilable choices in the current DVM backend"
    )
    def test_uses_npu_triton_templates(self):
        script = textwrap.dedent(
            r"""
            import math
            import os
            import sys

            import torch
            import torch_npu
            import torch_npu._inductor  # noqa: F401
            from torch._inductor.utils import run_and_get_code
            from torch.nn.attention.flex_attention import (
                create_block_mask,
                flex_attention,
            )

            try:
                __import__("torch_npu._C.dvm")
            except ImportError as exc:
                print(f"__SKIP__: dvm is not available: {exc}")
                sys.exit(0)


            def causal_mask(_batch, _head, q_idx, kv_idx):
                return q_idx >= kv_idx


            def dense_reference(query, key, value):
                scores = torch.matmul(
                    query.float(), key.float().transpose(-2, -1)
                ) / math.sqrt(query.shape[-1])
                q_idx = torch.arange(
                    query.shape[-2], device=query.device
                )[:, None]
                kv_idx = torch.arange(
                    key.shape[-2], device=query.device
                )[None, :]
                probabilities = torch.softmax(
                    scores.masked_fill(q_idx < kv_idx, float("-inf")), dim=-1
                )
                return torch.matmul(probabilities, value.float()).to(query.dtype)


            torch.npu.set_device(0)
            torch.manual_seed(2026)
            shape = (1, 2, 128, 64)
            inputs = [
                torch.randn(
                    shape,
                    device="npu",
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                for _ in range(3)
            ]
            block_mask = create_block_mask(
                causal_mask,
                B=shape[0],
                H=shape[1],
                Q_LEN=shape[2],
                KV_LEN=shape[2],
                device="npu",
            )

            FORWARD_KERNEL_OPTIONS = {"BLOCK_M": 64, "BLOCK_N": 64}


            def attention_loss(query, key, value):
                output = flex_attention(
                    query,
                    key,
                    value,
                    block_mask=block_mask,
                    kernel_options=FORWARD_KERNEL_OPTIONS,
                )
                return output.float().square().mean(), output


            compiled = torch.compile(
                attention_loss,
                backend="inductor",
                fullgraph=True,
            )


            def run_compiled(query, key, value):
                loss, output = compiled(query, key, value)
                gradients = torch.autograd.grad(loss, (query, key, value))
                return output, gradients


            (actual, actual_gradients), codes = run_and_get_code(
                run_compiled, *inputs
            )
            reference_inputs = [
                tensor.detach().clone().requires_grad_(True) for tensor in inputs
            ]
            expected = dense_reference(*reference_inputs)
            expected_loss = expected.float().square().mean()
            expected_gradients = torch.autograd.grad(
                expected_loss, reference_inputs
            )

            torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)
            for actual_gradient, expected_gradient in zip(
                actual_gradients, expected_gradients
            ):
                torch.testing.assert_close(
                    actual_gradient,
                    expected_gradient,
                    atol=0.08,
                    rtol=0.08,
                )

            code = "\n".join(codes)
            # Kernel names are generated by Inductor and changed between the
            # PyTorch/Triton versions.  Check the generated graph semantics
            # instead of pinning the old template symbol names.
            assert "Original ATen: [flex_attention]" in code, code
            assert "flex_attention_backward" in code, code
            assert "async_compile.triton(" in code, code
            assert "@triton.jit" in code, code
            assert "dvm_fused" in code, code
            assert torch._inductor.config.compile_threads == 1
            print("DVM_TRITON_FLEX_ATTENTION_OK")
            """
        )

        with tempfile.TemporaryDirectory(prefix="dvm_triton_flex_") as tmp_dir:
            env = os.environ.copy()
            env["TORCHINDUCTOR_NPU_BACKEND"] = "dvm"
            env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
            env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
            env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(tmp_dir, "cache")
            env["TRITON_CACHE_DIR"] = os.path.join(tmp_dir, "triton")
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

        if "__SKIP__:" in proc.stdout:
            self.skipTest(proc.stdout.strip())
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("DVM_TRITON_FLEX_ATTENTION_OK", proc.stdout)

    def test_compile_time_autotune_excludes_dvm_and_fx_fallback(self):
        script = textwrap.dedent(
            r"""
            import math
            import os
            import sys
            from unittest import mock

            import torch
            import torch_npu
            import torch_npu._inductor  # noqa: F401
            from torch._inductor.utils import run_and_get_code
            from torch.nn.attention.flex_attention import (
                create_block_mask,
                flex_attention,
            )

            torch._inductor.config.triton.autotune_at_compile_time = True

            try:
                __import__("torch_npu._C.dvm")
            except ImportError as exc:
                print(f"__SKIP__: dvm is not available: {exc}")
                sys.exit(0)


            def causal_mask(_batch, _head, q_idx, kv_idx):
                return q_idx >= kv_idx


            def dense_reference(query, key, value):
                query = query * 0.5 + 0.25
                key = key * 0.75
                scores = torch.matmul(
                    query.float(), key.float().transpose(-2, -1)
                ) / math.sqrt(query.shape[-1])
                q_idx = torch.arange(
                    query.shape[-2], device=query.device
                )[:, None]
                kv_idx = torch.arange(
                    key.shape[-2], device=query.device
                )[None, :]
                probabilities = torch.softmax(
                    scores.masked_fill(q_idx < kv_idx, float("-inf")), dim=-1
                )
                return torch.matmul(probabilities, value.float()).to(query.dtype)


            torch.npu.set_device(0)
            torch.manual_seed(2026)
            # Match the compile-time autotune repro's shape and default tiling.
            shape = (1, 2, 512, 64)
            inputs = [
                torch.randn(
                    shape,
                    device="npu",
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                for _ in range(3)
            ]
            block_mask = create_block_mask(
                causal_mask,
                B=shape[0],
                H=shape[1],
                Q_LEN=shape[2],
                KV_LEN=shape[2],
                device="npu",
            )

            def attention_loss(query, key, value):
                query = query * 0.5 + 0.25
                key = key * 0.75
                output = flex_attention(
                    query,
                    key,
                    value,
                    block_mask=block_mask,
                )
                return output.float().square().mean(), output


            compiled = torch.compile(
                attention_loss,
                backend="inductor",
                fullgraph=True,
            )


            def run_compiled(query, key, value):
                loss, output = compiled(query, key, value)
                gradients = torch.autograd.grad(loss, (query, key, value))
                return output, gradients


            with mock.patch("torch._inductor.codegen.wrapper.trace_structured") as trace:
                (actual, actual_gradients), codes = run_and_get_code(
                    run_compiled, *inputs
                )
            reference_inputs = [
                tensor.detach().clone().requires_grad_(True) for tensor in inputs
            ]
            expected = dense_reference(*reference_inputs)
            expected_loss = expected.float().square().mean()
            expected_gradients = torch.autograd.grad(
                expected_loss, reference_inputs
            )

            torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)
            for actual_gradient, expected_gradient in zip(
                actual_gradients, expected_gradients
            ):
                torch.testing.assert_close(
                    actual_gradient,
                    expected_gradient,
                    atol=0.08,
                    rtol=0.08,
                )

            code = "\n".join(codes)
            # Kernel names are generated by Inductor and changed between the
            # PyTorch/Triton versions.  Check the generated graph semantics
            # instead of pinning the old template symbol names.
            assert "torch.ops.higher_order.flex_attention" in code, code
            assert "flex_attention_backward" in code, code
            assert "async_compile.triton(" in code, code
            assert "@triton.jit" in code, code
            assert "dvm_fused" in code, code
            tuning_blocks = [
                call.kwargs["payload_fn"]()
                for call in trace.call_args_list
                if call.args == ("artifact",)
                and call.kwargs["metadata_fn"]()["name"] == "inductor_autotune_at_compile_time_code"
            ]
            assert tuning_blocks
            for tuning_code in tuning_blocks:
                assert "@dvm.kernel" not in tuning_code
                assert "async_compile.import_fx(" not in tuning_code
                assert "async_compile.triton(" in tuning_code
                assert ".run(" in tuning_code
            assert torch._inductor.config.compile_threads == 1
            print("DVM_COMPILE_TIME_AUTOTUNE_OK")
            """
        )

        with tempfile.TemporaryDirectory(prefix="dvm_flex_autotune_") as tmp_dir:
            env = os.environ.copy()
            env["TORCHINDUCTOR_NPU_BACKEND"] = "dvm"
            env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
            env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
            env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(tmp_dir, "cache")
            env["TRITON_CACHE_DIR"] = os.path.join(tmp_dir, "triton")
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

        if "__SKIP__:" in proc.stdout:
            self.skipTest(proc.stdout.strip())
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("DVM_COMPILE_TIME_AUTOTUNE_OK", proc.stdout)

    @unittest.skip(
        "DVM FlexAttention has no compilable choices in the current DVM backend"
    )
    def test_dvm_backend_from_environment(self):
        script = textwrap.dedent(
            r"""
            import math
            import sys

            import torch
            import torch_npu
            import torch_npu._inductor  # noqa: F401

            from torch_npu._inductor.kernel.flex_attention import (
                _get_flex_attention_additional_lowerings,
            )

            index_op = torch.ops.aten.index.Tensor
            assert index_op in _get_flex_attention_additional_lowerings()

            from torch.nn.attention.flex_attention import (
                create_block_mask,
                flex_attention,
            )

            try:
                __import__("torch_npu._C.dvm")
            except ImportError as exc:
                print(f"__SKIP__: dvm is not available: {exc}")
                sys.exit(0)


            def causal_mask(_batch, _head, q_idx, kv_idx):
                return q_idx >= kv_idx


            def dense_reference(query, key, value):
                scores = torch.matmul(
                    query.float(), key.float().transpose(-2, -1)
                ) / math.sqrt(query.shape[-1])
                q_idx = torch.arange(
                    query.shape[-2], device=query.device
                )[:, None]
                kv_idx = torch.arange(
                    key.shape[-2], device=query.device
                )[None, :]
                probabilities = torch.softmax(
                    scores.masked_fill(q_idx < kv_idx, float("-inf")), dim=-1
                )
                return torch.matmul(probabilities, value.float()).to(query.dtype)


            torch.npu.set_device(0)
            torch.manual_seed(2026)
            shape = (1, 2, 128, 64)
            inputs = [
                torch.randn(
                    shape,
                    device="npu",
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                for _ in range(3)
            ]
            block_mask = create_block_mask(
                causal_mask,
                B=shape[0],
                H=shape[1],
                Q_LEN=shape[2],
                KV_LEN=shape[2],
                device="npu",
            )


            def attention_loss(query, key, value):
                return flex_attention(
                    query, key, value, block_mask=block_mask
                )


            compiled = torch.compile(
                attention_loss,
                backend="inductor",
                fullgraph=True,
            )
            actual = compiled(*inputs)

            assert index_op in _get_flex_attention_additional_lowerings()

            reference_inputs = [tensor.detach().clone() for tensor in inputs]
            expected = dense_reference(*reference_inputs)

            torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)
            print("DVM_FLEX_ATTENTION_ENV_BACKEND_OK")
            """
        )

        with tempfile.TemporaryDirectory(prefix="dvm_flex_env_") as tmp_dir:
            env = os.environ.copy()
            env["TORCHINDUCTOR_NPU_BACKEND"] = "dvm"
            env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
            env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
            env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(tmp_dir, "cache")
            env["TRITON_CACHE_DIR"] = os.path.join(tmp_dir, "triton")
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

        if "__SKIP__:" in proc.stdout:
            self.skipTest(proc.stdout.strip())
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("DVM_FLEX_ATTENTION_ENV_BACKEND_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
