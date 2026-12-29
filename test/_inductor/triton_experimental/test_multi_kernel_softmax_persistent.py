# Copyright (c) 2026, Huawei Technologies Co., Ltd
"""Regression tests for explicit multi-kernel softmax routing and the
structured flat-reduction proof guarding persistent reduction candidates.

Pins the narrow Round-3 boundaries:
* softmax routing (single-row / empty / symbolic outer / A5 / width edges /
  default MK=0 preserved / forced MK=2,3 picks with fused epilogue dataflow);
* A2 (Ascend910B4) single-axis online-softmax explicit-MK qualification
  (capability/dtype/read-buffer proof, actual pairs, strict parity);
* persistent candidates only for proven flat-equivalent reductions (flat
  two-sum, BN training, materialized crossed output), while crossed and
  true multi-axis layouts stay on the non-persistent route;
* dynamic shapes, static UB/max-r budgets and the default MK=0 path keep their
  existing behavior.

All compile tests use the real ``torch.compile`` native TE entry via
``options={"npu_backend": "triton_experimental"}``; no environment variable is
set or registry mutated at module import time.
"""

import contextlib
import copy
import io
import os
import re
import subprocess
import sys
import tokenize
import unittest
from unittest import mock

import torch
import torch_npu  # noqa: F401


def _reset_dynamo():
    from torch._dynamo import reset

    reset()
    try:
        from torch._inductor import codecache

        codecache.PyCodeCache.cache_clear()
    except Exception:
        pass


@contextlib.contextmanager
def _compile_config_context(mk=0, extra_patch=None):
    import torch._dynamo.config as dynamo_config
    from torch._inductor import config as inductor_config

    with contextlib.ExitStack() as ctx:
        if hasattr(dynamo_config, "implicit_fallbacks"):
            ctx.enter_context(dynamo_config.patch(implicit_fallbacks=False))
        if hasattr(inductor_config, "implicit_fallbacks"):
            ctx.enter_context(inductor_config.patch(implicit_fallbacks=False))
        patches = {"force_disable_caches": True, "triton.multi_kernel": mk}
        if mk:
            patches.update(
                {
                    "benchmark_kernel": True,
                    "multi_kernel_hints": [64, 256, 4096],
                }
            )
        if extra_patch:
            patches.update(extra_patch)
        ctx.enter_context(inductor_config.patch(patches))
        yield


def _compile_and_run(
    fn,
    args,
    *,
    mk=0,
    fullgraph=True,
    dynamic=None,
    mark_dims=None,
    extra_patch=None,
):
    from torch._dynamo import mark_dynamic
    from torch._inductor.utils import run_and_get_code

    _reset_dynamo()
    if mark_dims:
        for dim in mark_dims:
            mark_dynamic(args[0], dim)
    with _compile_config_context(mk=mk, extra_patch=extra_patch):
        kwargs = {
            "fullgraph": fullgraph,
            "options": {"npu_backend": "triton_experimental"},
        }
        if dynamic is not None:
            kwargs["dynamic"] = dynamic
        compiled = torch.compile(fn, **kwargs)
        out, codes = run_and_get_code(compiled, *args)
    if isinstance(codes, str):
        codes = [codes]
    return out, "\n".join(codes), compiled


def _compile_with_spy(fn, args, **kwargs):
    from torch._inductor.codegen.multi_kernel import MultiKernelCall

    records = []
    orig_run = MultiKernelCall.run

    def spy_run(self, *a, **k):
        out = orig_run(self, *a, **k)
        try:
            kernels = list(getattr(self, "_kernels", []) or [])
            names = []
            for ker in kernels:
                meta = getattr(ker, "inductor_meta", None) or {}
                names.append(
                    meta.get("kernel_name")
                    or getattr(ker, "kernel_name", None)
                )
            records.append(
                {
                    "name": getattr(self, "multi_kernel_name", None),
                    "picked": getattr(self, "picked_kernel", None),
                    "kernel_names": names,
                    "n_kernels": len(kernels),
                }
            )
        except Exception as exc:  # pragma: no cover - diagnostic only
            records.append({"spy_error": repr(exc)})
        return out

    with mock.patch.object(MultiKernelCall, "run", spy_run):
        out, code, compiled = _compile_and_run(fn, args, **kwargs)
    return out, code, compiled, records


def _strip_comment_lines(code):
    return "\n".join(
        ln for ln in code.splitlines() if not ln.lstrip().startswith("#")
    )


def _parse_decorated_kernels(code):
    """Parse top-level ``@npu_triton_heuristics.X`` kernel definitions."""
    lines = code.splitlines()
    kernels = {}
    pending = None
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = re.match(r"^@npu_triton_heuristics\.(\w+)\(", ln)
        if m:
            pending = m.group(1)
            i += 1
            continue
        if ln.startswith("@triton.jit"):
            i += 1
            continue
        m = re.match(r"^def (triton_\w+)\(", ln)
        if m:
            name = m.group(1)
            decorator = pending
            pending = None
            body = [ln]
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if nxt.strip() == "" or nxt[:1] in (" ", "\t"):
                    body.append(nxt)
                    i += 1
                else:
                    break
            kernels[name] = {
                "decorator": decorator,
                "body": "\n".join(body),
            }
            continue
        i += 1
    return kernels


def _parse_multi_kernels(code):
    """Parse ``async_compile.multi_kernel(...)`` candidate definitions."""
    res = []
    pat = re.compile(
        r"^(\w+)\s*=\s*async_compile\.(?:multi_kernel|size_hint_multi_kernel)"
        r"\(\s*'([^']+)'\s*,\s*\[(.*?)\]\s*(?:,\s*[^)]*)?\)",
        re.S | re.M,
    )
    for m in pat.finditer(code):
        names = re.findall(r"\b(triton_\w+)\b", m.group(3))
        res.append({"var": m.group(1), "name": m.group(2), "kernels": names})
    return res


def _mask_python_strings_and_comments(code):
    """Blank string/comment token text while keeping line structure.

    Torch 2.13 embeds generated per-kernel modules (including their standalone
    benchmark ``def call(args):`` helpers) inside triple-quoted strings in the
    graph wrapper source. Masking non-code tokens prevents those embedded
    helpers from being mistaken for the executable graph wrapper.
    """
    lines = code.splitlines()
    chars = [list(line) for line in lines]
    string_types = {tokenize.STRING, tokenize.COMMENT}
    for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"):
        tok_type = getattr(tokenize, name, None)
        if tok_type is not None:
            string_types.add(tok_type)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type not in string_types:
                continue
            (start_row, start_col), (end_row, end_col) = tok.start, tok.end
            for row in range(start_row, end_row + 1):
                if not (1 <= row <= len(chars)):
                    continue
                line_chars = chars[row - 1]
                lo = start_col if row == start_row else 0
                hi = end_col if row == end_row else len(line_chars)
                for col in range(max(0, lo), min(hi, len(line_chars))):
                    line_chars[col] = " "
    except (tokenize.TokenError, SyntaxError):
        pass
    return ["".join(line) for line in chars]


def _parse_wrapper_call_bodies(code):
    """Return the bodies of all actual generated graph wrapper call methods.

    The executable entry generated by both Torch 2.13 and 2.16 is
    ``class Runner: def call(self, args):``. Each generated graph module has
    its own Runner class, so concatenated forward/backward module code is
    handled as separate wrapper bodies. Embedded kernel benchmark helpers and
    standalone kernel-module ``def call(args):`` helpers are never matched.
    """
    lines = code.splitlines()
    masked = _mask_python_strings_and_comments(code)
    bodies = []
    for idx, masked_line in enumerate(masked):
        match = re.match(
            r"^(\s*)class\s+Runner\s*(?:\([^)]*\))?\s*:\s*$", masked_line
        )
        if not match:
            continue
        class_indent = len(match.group(1))
        body_indent = None
        j = idx + 1
        while j < len(masked):
            inner = masked[j]
            if inner.strip():
                indent = len(inner) - len(inner.lstrip())
                if indent <= class_indent:
                    break
                if body_indent is None:
                    body_indent = indent
                if indent == body_indent and re.match(
                    r"^\s*def\s+call\s*\(\s*self\s*,\s*args\s*\)\s*:\s*$",
                    inner,
                ):
                    k = j + 1
                    body_lines = []
                    while k < len(lines):
                        body_line = masked[k]
                        if body_line.strip():
                            body_indent_k = len(body_line) - len(
                                body_line.lstrip()
                            )
                            if body_indent_k <= indent:
                                break
                        body_lines.append(lines[k])
                        k += 1
                    bodies.append("\n".join(body_lines))
            j += 1
    return bodies


def _run_call_details_in_body(body):
    details = []
    for ln in body.splitlines():
        m = re.match(r"^\s*([\w.]+)\.run\((.*)\)\s*$", ln)
        if m:
            details.append((m.group(1), m.group(2)))
    return details


def _run_call_details(code):
    details = []
    for body in _parse_wrapper_call_bodies(code):
        details.extend(_run_call_details_in_body(body))
    return details


def _run_calls(code):
    return [name for name, _ in _run_call_details(code)]


def _split_top_level(expr, sep):
    parts = []
    depth = 0
    start = 0
    for idx, ch in enumerate(expr):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(expr[start:idx])
            start = idx + 1
    parts.append(expr[start:])
    return parts


def _strip_outer_parens(expr):
    expr = expr.strip()
    while expr.startswith("(") and expr.endswith(")"):
        inner = expr[1:-1]
        if "(" in inner or ")" in inner:
            break
        expr = inner.strip()
    return expr


def _extract_call_args(line, marker):
    idx = line.find(marker)
    if idx < 0:
        return None
    start = idx + len(marker)
    depth = 0
    for pos in range(start, len(line)):
        ch = line[pos]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                inner = line[start:pos]
                return [p.strip() for p in _split_top_level(inner, ",")]
            depth -= 1
    return None


def _store_args(body):
    stores = []
    for ln in body.splitlines():
        if "tl.store(" in ln:
            args = _extract_call_args(ln, "tl.store(")
            if args is not None:
                stores.append(args)
    return stores


def _simple_assignments(body):
    assigns = {}
    for raw in body.splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith(("if ", "for ", "while ", "def ", "return ")):
            continue
        m = re.match(r"^(\w+)\s*=\s*(.+)$", ln)
        if m:
            assigns[m.group(1)] = m.group(2).strip()
    return assigns


def _contains_exp(expr):
    return bool(
        re.search(
            r"\b(?:libdevice\.exp|tl\.exp|tl_math\.exp|math\.exp)\(|\bexp\(",
            expr,
        )
    )


def _traces_to(assigns, operand, predicate, seen=None, depth=0):
    if depth > 16:
        return False
    operand = operand.strip()
    if predicate(operand):
        return True
    if operand not in assigns:
        return False
    seen = set() if seen is None else seen
    if operand in seen:
        return False
    seen.add(operand)
    expr = assigns[operand]
    if predicate(expr):
        return True
    for ident in re.findall(r"\b([A-Za-z_]\w*)\b", expr):
        if ident in assigns and _traces_to(assigns, ident, predicate, seen, depth + 1):
            return True
    return False


def _is_const_one(assigns, operand):
    cur = operand.strip()
    for _ in range(8):
        if re.fullmatch(r"\(?\s*1\.0\s*\)?", cur):
            return True
        if re.search(r"tl\.full\([^)]*,\s*1\.0\s*,", cur):
            return True
        if cur in assigns:
            cur = assigns[cur].strip()
        else:
            break
    return False


def _assert_softmax_store_dataflow(testcase, body, *, expect_epilogue):
    stores = _store_args(body)
    testcase.assertEqual(
        len(stores), 1, f"expected one fused store, got {stores}"
    )
    testcase.assertGreaterEqual(len(stores[0]), 2)
    value = stores[0][1].strip()
    assigns = _simple_assignments(body)
    if expect_epilogue:
        add_expr = _strip_outer_parens(assigns.get(value, value))
        parts = [p.strip() for p in _split_top_level(add_expr, "+")]
        testcase.assertEqual(
            len(parts), 2, f"expected stored value to be an add: {add_expr}"
        )
        soft_operand = None
        for idx, operand in enumerate(parts):
            other = parts[1 - idx]
            if _is_const_one(assigns, other):
                soft_operand = operand
                break
        testcase.assertIsNotNone(
            soft_operand,
            f"expected one add operand to be constant 1.0: {add_expr}",
        )
        soft_expr = assigns.get(soft_operand, soft_operand)
    else:
        soft_expr = assigns.get(value, value)
    soft_expr = _strip_outer_parens(soft_expr)
    div_parts = [p.strip() for p in _split_top_level(soft_expr, "/")]
    testcase.assertEqual(
        len(div_parts), 2, f"expected softmax division dataflow: {soft_expr}"
    )
    numerator, denominator = div_parts
    testcase.assertTrue(
        _contains_exp(assigns.get(numerator, numerator))
        or _traces_to(assigns, numerator, _contains_exp),
        f"softmax numerator does not trace to exp: {numerator}",
    )
    den_id = denominator.strip()

    def _is_sum_expr(expr):
        low = expr.lower()
        return (
            "sum(" in low
            or "online_softmax_reduce" in low
            or "reduce" in low
        )

    den_ok = _traces_to(assigns, den_id, _is_sum_expr) or any(
        re.search(rf"\b{re.escape(den_id)}\b", ln) and _is_sum_expr(ln)
        for ln in body.splitlines()
    )
    testcase.assertTrue(
        den_ok, f"softmax denominator does not trace to a reduction: {denominator}"
    )


def _assert_raw_softmax_route(testcase, code, dim=-1):
    clean = _strip_comment_lines(code)
    testcase.assertEqual(_parse_decorated_kernels(code), {})
    testcase.assertEqual(_parse_multi_kernels(code), [])
    testcase.assertNotIn("def triton_", code)
    testcase.assertEqual(_run_calls(code), [])
    unpack = re.search(
        r"(?m)^\s*(arg\w+(?:\s*,\s*arg\w+)*)\s*,?\s*=\s*args\s*$", clean
    )
    testcase.assertIsNotNone(
        unpack, "expected the compiled graph inputs to be unpacked from args"
    )
    arg_vars = set(re.findall(r"arg\w+", unpack.group(1)))
    call = re.search(
        rf"(\w+)\s*=\s*torch\.ops\.aten\._softmax\.default\((\w+),\s*{dim},\s*False\)",
        clean,
    )
    testcase.assertIsNotNone(
        call, "raw softmax route must call aten._softmax.default on the input"
    )
    testcase.assertIn(
        call.group(2),
        arg_vars,
        "raw softmax must consume a bound graph input variable",
    )
    testcase.assertRegex(
        clean,
        rf"\b{re.escape(call.group(2))}\s*=\s*copy_if_misaligned\("
        rf"{re.escape(call.group(2))}\)",
        "raw softmax input must be the tensor argument aligned at entry",
    )


def _parse_wrapper_call_body(code):
    return "\n".join(_parse_wrapper_call_bodies(code))


def _assert_looped_reduction_route(
    testcase,
    code,
    records,
    *,
    outputs,
    expected_aten,
):
    """Assert the target sum runs as a real non-persistent looped reduction."""
    clean = _strip_comment_lines(code)
    testcase.assertEqual(records, [], "unexpected MultiKernelCall launch")
    testcase.assertEqual(_parse_multi_kernels(code), [])
    testcase.assertNotIn("persistent_reduction(", code)
    kernels = _parse_decorated_kernels(code)
    testcase.assertEqual(
        len(kernels),
        1,
        f"expected one non-persistent reduction kernel, got {kernels}",
    )
    name, kernel = next(iter(kernels.items()))
    testcase.assertEqual(kernel["decorator"], "reduction")
    testcase.assertRegex(
        kernel["body"],
        r"(?m)^\s*for\s+\w+\s+in\s+",
        "non-persistent reduction kernel must contain a loop",
    )
    testcase.assertIn("tl.sum(", kernel["body"])
    wrapper = _parse_wrapper_call_body(code)
    details = _run_call_details_in_body(wrapper)
    testcase.assertEqual(
        [call_name for call_name, _ in details],
        [name],
        f"wrapper must invoke only the reduction kernel, got {details}",
    )
    run_args = [
        arg.strip()
        for arg in _split_top_level(details[0][1], ",")
        if arg.strip() and "=" not in arg
    ]
    sig = re.match(r"def (triton_\w+)\(([^)]*)\)", kernel["body"])
    testcase.assertIsNotNone(sig)
    params = []
    for raw in _split_top_level(sig.group(2), ","):
        raw = raw.strip()
        if raw and "tl.constexpr" not in raw:
            params.append(raw.split(":", 1)[0].strip())
    testcase.assertEqual(
        len(run_args),
        len(params),
        f"unexpected kernel argument layout: {run_args} vs {params}",
    )
    bindings = dict(zip(params, run_args))
    unpack = re.search(
        r"(?m)^\s*(arg\w+(?:\s*,\s*arg\w+)*)\s*,?\s*=\s*args\s*$", wrapper
    )
    testcase.assertIsNotNone(unpack, "expected wrapper inputs unpacked from args")
    arg_vars = set(re.findall(r"arg\w+", unpack.group(1)))
    in_arg = bindings["in_ptr0"]
    testcase.assertIn(in_arg, arg_vars)
    testcase.assertRegex(
        wrapper,
        rf"\b{re.escape(in_arg)}\s*=\s*copy_if_misaligned\("
        rf"{re.escape(in_arg)}\)",
        "reduction input must be the aligned graph input tensor",
    )
    out_params = [param for param in params if param.startswith("out_ptr")]
    testcase.assertEqual(
        len(out_params), outputs, f"unexpected reduction outputs: {out_params}"
    )
    out_bufs = [bindings[param] for param in out_params]
    for out_param, out_buf in zip(out_params, out_bufs):
        testcase.assertRegex(out_buf, r"^buf\d+$")
        testcase.assertRegex(
            kernel["body"],
            rf"\btl\.store\({re.escape(out_param)}\b",
            f"kernel must store {out_param}",
        )
    ret = re.search(r"(?m)^\s*return\s*\(([^)]*)\)\s*$", wrapper)
    testcase.assertIsNotNone(ret, "wrapper must return the reduction result tuple")
    returned = [part.strip() for part in ret.group(1).split(",") if part.strip()]
    testcase.assertEqual(
        returned, out_bufs, "wrapper must return the reduction output buffer(s)"
    )
    testcase.assertNotIn(
        "torch.ops.aten.", clean, "unexpected aten fallback in wrapper"
    )
    for aten, count in expected_aten.items():
        testcase.assertEqual(
            code.count(aten),
            count,
            f"expected {count} {aten} node(s) in the generated graph",
        )


def _assert_multi_kernel_pair(
    testcase, code, expected_decorators=("reduction", "persistent_reduction")
):
    kernels = _parse_decorated_kernels(code)
    mks = _parse_multi_kernels(code)
    testcase.assertEqual(len(mks), 1, f"expected one multi_kernel: {mks}")
    names = mks[0]["kernels"]
    testcase.assertEqual(len(names), 2, f"expected candidate pair: {names}")
    testcase.assertEqual(set(kernels), set(names))
    testcase.assertEqual(
        {kernels[n]["decorator"] for n in names},
        set(expected_decorators),
    )
    testcase.assertEqual(_run_calls(code), [mks[0]["var"]])
    testcase.assertNotIn(
        "torch.ops.aten._softmax.default(", _strip_comment_lines(code)
    )
    return kernels, mks[0]


class _A5NPUGuard:
    def setUp(self):
        from torch_npu._inductor.triton_experimental import device_props

        if not device_props.is_a5():
            self.skipTest("requires Ascend950 (A5) persistent-reduction capability")
        self.addCleanup(_reset_dynamo)


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
class TestMultiKernelSoftmaxRouting(_A5NPUGuard, unittest.TestCase):
    def test_helper_rejects_single_row_empty_noncontig_and_non_a5(self):
        from torch_npu._inductor import decomposition as decomp_mod
        from torch_npu._inductor.triton_experimental import config as te_cfg
        from torch_npu._inductor.triton_experimental import device_props

        self.assertTrue(te_cfg.enable_persistent_reduction)
        self.assertTrue(device_props.is_a5())
        for shape, expected in (
            ((1024,), False),
            ((1, 1024), False),
            ((0, 1024), False),
            ((2, 1024), True),
            ((2, 3, 1024), True),
        ):
            with self.subTest(shape=shape):
                x = torch.empty(shape, device="npu", dtype=torch.float32)
                self.assertIs(
                    bool(
                        decomp_mod._npu_multi_kernel_softmax_triton_eligible(
                            x, -1, 1024, te_cfg
                        )
                    ),
                    expected,
                )
        x2 = torch.rand(2, 1024, device="npu")
        noncontig = torch.rand(2, 2048, device="npu")[:, ::2]
        self.assertFalse(noncontig.is_contiguous())
        self.assertFalse(
            decomp_mod._npu_multi_kernel_softmax_triton_eligible(
                noncontig, -1, 1024, te_cfg
            )
        )
        non_last = torch.rand(1024, 2, device="npu")
        self.assertFalse(
            decomp_mod._npu_multi_kernel_softmax_triton_eligible(
                non_last, 0, 1024, te_cfg
            )
        )
        with mock.patch.object(device_props, "is_a5", return_value=False):
            self.assertFalse(
                decomp_mod._npu_multi_kernel_softmax_triton_eligible(
                    x2, -1, 1024, te_cfg
                )
            )

    def test_raw_softmax_route_single_row_one_row_and_empty_mk1(self):
        for shape in ((1024,), (1, 1024), (0, 1024)):
            x = (
                torch.empty(shape, device="npu", dtype=torch.float32)
                if 0 in shape
                else torch.rand(shape, device="npu", dtype=torch.float32)
            )
            ref = torch.softmax(x, -1)
            with self.subTest(shape=shape):
                out, code, _ = _compile_and_run(
                    lambda t: torch.softmax(t, -1), (x,), mk=1
                )
                _assert_raw_softmax_route(self, code)
                self.assertEqual(out.shape, ref.shape)
                torch.testing.assert_close(out, ref)

    def test_default_width_boundaries(self):
        for width in (256, 257, 1024, 1025):
            x = torch.rand(2, width, device="npu")
            ref = torch.softmax(x, -1)
            with self.subTest(width=width):
                out, code, _ = _compile_and_run(
                    lambda t: torch.softmax(t, -1), (x,), mk=0
                )
                if width <= 256:
                    self.assertEqual(_parse_multi_kernels(code), [])
                    kernels = _parse_decorated_kernels(code)
                    self.assertEqual(len(kernels), 1)
                    self.assertIn(
                        next(iter(kernels.values()))["decorator"],
                        ("reduction", "persistent_reduction"),
                    )
                    self.assertNotIn(
                        "torch.ops.aten._softmax.default(",
                        _strip_comment_lines(code),
                    )
                else:
                    _assert_raw_softmax_route(self, code)
                torch.testing.assert_close(out, ref)

    def test_explicit_mk1_width_boundaries_and_multi_row_shapes(self):
        for width in (256, 257, 1024):
            x = torch.rand(2, width, device="npu")
            ref = torch.softmax(x, -1)
            with self.subTest(width=width):
                out, code, _ = _compile_and_run(
                    lambda t: torch.softmax(t, -1), (x,), mk=1
                )
                kernels, mkdef = _assert_multi_kernel_pair(self, code)
                for name in mkdef["kernels"]:
                    _assert_softmax_store_dataflow(
                        self, kernels[name]["body"], expect_epilogue=False
                    )
                torch.testing.assert_close(out, ref)
        x = torch.rand(2, 1025, device="npu")
        ref = torch.softmax(x, -1)
        with self.subTest(width=1025):
            out, code, _ = _compile_and_run(
                lambda t: torch.softmax(t, -1), (x,), mk=1
            )
            _assert_raw_softmax_route(self, code)
            torch.testing.assert_close(out, ref)
        x3 = torch.rand(2, 3, 1024, device="npu")
        ref3 = torch.softmax(x3, -1)
        with self.subTest(shape=(2, 3, 1024)):
            out3, code3, _ = _compile_and_run(
                lambda t: torch.softmax(t, -1), (x3,), mk=1
            )
            _assert_multi_kernel_pair(self, code3)
            torch.testing.assert_close(out3, ref3)

    def test_symbolic_outer_dimension_keeps_raw_route(self):
        from torch._dynamo.utils import counters
        from torch._inductor import config as inductor_config
        from torch._inductor.graph import GraphLowering

        x = torch.rand(2, 1024, device="npu")
        ref = torch.softmax(x, -1)
        out, code, compiled = _compile_and_run(
            lambda t: torch.softmax(t, -1), (x,), mk=1, mark_dims=[0]
        )
        _assert_raw_softmax_route(self, code)
        torch.testing.assert_close(out, ref)
        x3 = torch.rand(3, 1024, device="npu")
        ref3 = torch.softmax(x3, -1)
        captured = []
        counters_before = copy.deepcopy(dict(counters))
        with _compile_config_context(mk=1), mock.patch.object(
            GraphLowering,
            "save_output_code",
            lambda wrapper_code: captured.append(wrapper_code),
        ):
            self.assertEqual(inductor_config.triton.multi_kernel, 1)
            out3 = compiled(x3)
            counters_after = copy.deepcopy(dict(counters))
        if captured:
            for new_code in captured:
                _assert_raw_softmax_route(self, new_code)
        else:
            self.assertEqual(
                counters_after,
                counters_before,
                "symbolic second input recompiled without a captured wrapper",
            )
        torch.testing.assert_close(out3, ref3)

    def test_epilogue_dataflow_and_forced_picks_mk2_mk3(self):
        for mk, expected_pick in ((2, 0), (3, 1)):
            x = torch.rand(2, 1024, device="npu")
            ref = torch.softmax(x, -1) + 1.0
            with self.subTest(mk=mk):
                out, code, _, records = _compile_with_spy(
                    lambda t: torch.softmax(t, -1) + 1.0, (x,), mk=mk
                )
                kernels, mkdef = _assert_multi_kernel_pair(self, code)
                for name in mkdef["kernels"]:
                    _assert_softmax_store_dataflow(
                        self, kernels[name]["body"], expect_epilogue=True
                    )
                clean = _strip_comment_lines(code)
                self.assertNotIn("torch.ops.aten.add", clean)
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["n_kernels"], 2)
                self.assertEqual(records[0]["picked"], expected_pick)
                self.assertEqual(
                    set(records[0]["kernel_names"]), set(mkdef["kernels"])
                )
                torch.testing.assert_close(out, ref)


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
class TestMultiKernelPersistentEligibility(_A5NPUGuard, unittest.TestCase):
    def test_flat_equivalent_two_sum_gets_persistent_pair(self):
        def two_sum_same(t):
            return t.sum((0, 2, 3)), t.square().sum((0, 2, 3))

        def two_sum_transposed_view(t):
            return t.sum((0, 2, 3)), t.transpose(-1, -2).sum((0, 2, 3))

        for label, fn in (
            ("same", two_sum_same),
            ("transposed_view", two_sum_transposed_view),
        ):
            x = torch.rand(2, 3, 8, 8, device="npu")
            ref = fn(x)
            with self.subTest(label=label):
                out, code, _, records = _compile_with_spy(
                    fn, (x,), mk=1
                )
                kernels, mkdef = _assert_multi_kernel_pair(self, code)
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["n_kernels"], 2)
                self.assertIn(records[0]["picked"], (0, 1))
                self.assertEqual(
                    set(records[0]["kernel_names"]), set(mkdef["kernels"])
                )
                persistent_names = [
                    n
                    for n in mkdef["kernels"]
                    if kernels[n]["decorator"] == "persistent_reduction"
                ]
                self.assertEqual(len(persistent_names), 1)
                body = kernels[persistent_names[0]]["body"]
                self.assertIn("r0_1 = (r0_index % 64)", body)
                self.assertIn("r0_2 = r0_index // 64", body)
                self.assertIn(
                    "tl.load(in_ptr0 + (r0_1 + 64*x0 + 192*r0_2)", body
                )
                for got, want in zip(out, ref):
                    torch.testing.assert_close(got, want)

    def test_crossed_and_multi_axis_orders_have_no_persistent_candidate(self):
        def two_sum_crossed(t):
            y = t * t.transpose(-1, -2)
            return y.sum((0, 2, 3)), y.square().sum((0, 2, 3))

        def single_sum_crossed(t):
            return (t * t.transpose(-1, -2)).sum((0, 2, 3))

        def single_multi_axis_sum(t):
            return t.sum((0, 2, 3))

        for label, fn, shape in (
            ("two_sum_crossed", two_sum_crossed, (2, 3, 8, 8)),
            ("single_sum_crossed", single_sum_crossed, (2, 3, 8, 8)),
            ("single_multi_axis_sum", single_multi_axis_sum, (2, 3, 8, 8)),
            ("single_inner_multi_axis_sum", lambda t: t.sum(dim=(1, 2)), (4, 8, 8)),
            (
                "single_expand_multi_axis_sum",
                lambda t: t.view(1, 3, 1, 1).expand(2, 3, 8, 8).sum((0, 2, 3)),
                (3,),
            ),
        ):
            x = torch.rand(*shape, device="npu")
            ref = fn(x)
            with self.subTest(label=label):
                out, code, _, records = _compile_with_spy(
                    fn, (x,), mk=1
                )
                self.assertEqual(records, [])
                self.assertEqual(_parse_multi_kernels(code), [])
                kernels = _parse_decorated_kernels(code)
                self.assertEqual(len(kernels), 1)
                kernel = next(iter(kernels.values()))
                self.assertEqual(kernel["decorator"], "reduction")
                self.assertNotIn("persistent_reduction(", code)
                self.assertEqual(_run_calls(code), [next(iter(kernels))])
                if isinstance(ref, tuple):
                    for got, want in zip(out, ref):
                        torch.testing.assert_close(got, want)
                else:
                    torch.testing.assert_close(out, ref)

    def test_materialized_crossed_intermediate_stays_eligible(self):
        def fn(t):
            y = t * t.transpose(-1, -2)
            return y.sum((0, 2, 3)), y.square().sum((0, 2, 3)), y

        x = torch.rand(2, 3, 8, 8, device="npu")
        ref = fn(x)
        out, code, _, records = _compile_with_spy(fn, (x,), mk=1)
        kernels = _parse_decorated_kernels(code)
        mks = _parse_multi_kernels(code)
        self.assertEqual(len(mks), 1)
        pair_names = mks[0]["kernels"]
        self.assertEqual(
            {kernels[n]["decorator"] for n in pair_names},
            {"reduction", "persistent_reduction"},
        )
        pointwise = [
            n for n, k in kernels.items() if k["decorator"] == "pointwise"
        ]
        self.assertEqual(len(pointwise), 1)
        details = _run_call_details(code)
        self.assertEqual(
            [name for name, _ in details], [pointwise[0], mks[0]["var"]]
        )
        pw_args = [a.strip() for a in details[0][1].split(",")]
        mk_args = [a.strip() for a in details[1][1].split(",")]
        self.assertEqual(pw_args[0], "arg0_1")
        materialized = pw_args[1]
        self.assertRegex(materialized, r"^buf\d+$")
        self.assertEqual(mk_args[0], materialized)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["n_kernels"], 2)
        self.assertEqual(
            set(records[0]["kernel_names"]), set(pair_names)
        )
        for got, want in zip(out, ref):
            torch.testing.assert_close(got, want)

    def test_batch_norm_training_persistent_pair_and_scalar_rank(self):
        from torch import nn
        from torch._inductor.runtime.hints import ReductionHint

        torch.manual_seed(9)
        base = nn.BatchNorm2d(3).to("npu")
        x = torch.randn(2, 3, 8, 8, device="npu")
        ref_bn = copy.deepcopy(base)
        ref_x = x.clone()
        ref_bn(ref_x).sum().backward()
        bn = copy.deepcopy(base)
        run_x = x.clone()

        def f(t, m):
            m(t).sum().backward()

        from torch_npu._inductor.triton_experimental.codegen.triton import (
            NPUTritonKernel,
        )

        scalar_kernels = set()
        scalar_ranks = []
        original_load = NPUTritonKernel.load
        original_codegen = NPUTritonKernel.codegen_kernel

        def load(kernel, name, index):
            value = original_load(kernel, name, index)
            if kernel.inside_reduction and index == 0 and not value.mask_vars:
                self.assertEqual(value.shape, ())
                scalar_kernels.add(kernel)
            return value

        def codegen(kernel, *args, **kwargs):
            if kernel in scalar_kernels:
                scalar_ranks.append(
                    (
                        bool(kernel.persistent_reduction),
                        kernel.triton_tensor_ndim(),
                        bool(kernel._npu_rtree_promoted),
                    )
                )
            return original_codegen(kernel, *args, **kwargs)

        bn_candidates = {"forward": [], "weight": [], "bias": []}
        weight_hints = set()

        def bn_codegen(kernel, *args, **kwargs):
            features = kernel.features
            rnodes = list(features.reduction_nodes())
            if rnodes and features.numel == 3 and features.reduction_numel == 128:
                # Mean and variance share a kernel. Of the two backward sums,
                # only weight grad is fused with a pointwise node.
                if len(rnodes) == 2:
                    role = "forward"
                elif len(list(features.scheduler_nodes())) > 1:
                    role = "weight"
                    weight_hints.add(features.get_reduction_hint())
                else:
                    role = "bias"
                bn_candidates[role].append(bool(kernel.persistent_reduction))
            return codegen(kernel, *args, **kwargs)

        with (
            mock.patch.object(NPUTritonKernel, "load", load),
            mock.patch.object(NPUTritonKernel, "codegen_kernel", bn_codegen),
        ):
            _, code, _, records = _compile_with_spy(
                f, (run_x, bn), mk=1, fullgraph=False
            )
        kernels = _parse_decorated_kernels(code)
        mks = _parse_multi_kernels(code)
        self.assertCountEqual(bn_candidates["forward"], [True, False])
        self.assertEqual(bn_candidates["bias"], [False])
        self.assertEqual(len(weight_hints), 1)
        weight_hint = weight_hints.pop()
        self.assertIn(weight_hint, (ReductionHint.INNER, ReductionHint.DEFAULT))
        weight_persistent = weight_hint == ReductionHint.INNER
        self.assertCountEqual(
            bn_candidates["weight"], [True, False] if weight_persistent else [False]
        )
        expected_pairs = 2 if weight_persistent else 1
        self.assertEqual(len(mks), expected_pairs)
        self.assertEqual(_run_calls(code).count("multi_kernel_0"), expected_pairs)
        self.assertFalse(any(mkdef["var"] == "multi_kernel_1" for mkdef in mks))
        for mkdef in mks:
            pair_names = mkdef["kernels"]
            self.assertEqual(len(pair_names), 2)
            self.assertEqual(
                {kernels[n]["decorator"] for n in pair_names},
                {"reduction", "persistent_reduction"},
            )
        self.assertEqual(len(records), len(mks))
        for rec in records:
            self.assertEqual(rec["n_kernels"], 2)
            self.assertIn(rec["picked"], (0, 1))
        self.assertIn((False, 3, True), scalar_ranks)
        # Verify a genuine multi-output multi-axis reduction with a 0-D scalar
        # input always exercises both the two-axis persistent candidate and the
        # three-axis promoted non-persistent sibling under the same pair.
        scalar = torch.tensor(1.5, device="npu")
        s_x = torch.randn(2, 3, 8, 8, device="npu")

        def two_sum_scalar(t, s):
            y = t + s
            return y.sum((0, 2, 3)), y.square().sum((0, 2, 3))

        s_ref = two_sum_scalar(s_x, scalar)
        scalar_kernels.clear()
        scalar_ranks.clear()
        with (
            mock.patch.object(NPUTritonKernel, "load", load),
            mock.patch.object(NPUTritonKernel, "codegen_kernel", codegen),
        ):
            s_out, s_code, _, s_records = _compile_with_spy(
                two_sum_scalar, (s_x, scalar), mk=1, fullgraph=True
            )
        self.assertIn((True, 2, False), scalar_ranks)
        self.assertIn((False, 3, True), scalar_ranks)
        s_kernels, _ = _assert_multi_kernel_pair(self, s_code)
        self.assertEqual(len(s_records), 1)
        self.assertEqual(s_records[0]["n_kernels"], 2)
        self.assertIn(s_records[0]["picked"], (0, 1))
        # Scalar loads remain rank zero; the consumers broadcast to the
        # actual two-axis persistent or three-axis promoted block layout.
        persistent_bodies = [
            k["body"]
            for k in s_kernels.values()
            if k["decorator"] == "persistent_reduction"
        ]
        self.assertTrue(
            any(
                re.search(
                    r"tl\.broadcast_to\(\w+, \[real_block_x0, R0_BLOCK\]\)", b
                )
                for b in persistent_bodies
            ),
            "persistent candidate scalar broadcast rank mismatch",
        )
        promoted_bodies = [
            k["body"]
            for k in s_kernels.values()
            if k["decorator"] == "reduction"
        ]
        self.assertTrue(
            any(
                re.search(
                    r"tl\.broadcast_to\(\w+, \[real_block_x0, r0_2_blk, r0_1_blk\]\)",
                    b,
                )
                for b in promoted_bodies
            ),
            "promoted non-persistent scalar broadcast rank mismatch",
        )
        for got, want in zip(s_out, s_ref):
            torch.testing.assert_close(got, want)
        for got, want in (
            (bn.weight.grad, ref_bn.weight.grad),
            (bn.bias.grad, ref_bn.bias.grad),
            (bn.running_mean, ref_bn.running_mean),
            (bn.running_var, ref_bn.running_var),
        ):
            self.assertIsNotNone(got)
            torch.testing.assert_close(got, want)

    def test_dynamic_shapes_do_not_admit_persistent_candidates(self):
        def two_sum(t):
            return t.sum((0, 2, 3)), t.square().sum((0, 2, 3))

        cases = (
            ("dynamic_outer_sum_last", lambda t: t.sum(-1), (2, 1024), [0], 1),
            ("dynamic_inner_sum_last", lambda t: t.sum(-1), (2, 1024), [1], 1),
            ("dynamic_outer_multi_axis_two_sum", two_sum, (2, 3, 8, 8), [0], 2),
        )
        for label, fn, shape, mark_dims, n_outputs in cases:
            x = torch.rand(*shape, device="npu")
            ref = fn(x)
            with self.subTest(label=label):
                out, code, _, records = _compile_with_spy(
                    fn, (x,), mk=1, mark_dims=mark_dims
                )
                _assert_looped_reduction_route(
                    self,
                    code,
                    records,
                    outputs=n_outputs,
                    expected_aten={
                        "torch.ops.aten.sum.dim_IntList": n_outputs
                    },
                )
                if isinstance(ref, tuple):
                    for got, want in zip(out, ref):
                        torch.testing.assert_close(got, want)
                else:
                    torch.testing.assert_close(out, ref)

    def test_static_ub_and_max_r_limits_gate_persistent_candidate(self):
        from torch_npu._inductor.triton_experimental import config as te_cfg
        from torch_npu._inductor.triton_experimental.codegen import triton as te_triton

        x = torch.rand(2, 1024, device="npu")
        ref = x.sum(-1)
        for ub, expect_pair in ((16383, False), (16384, True)):
            with self.subTest(ub=ub), mock.patch.object(
                te_triton.device_props, "get_npu_ub_size_bytes", return_value=ub
            ):
                out, code, _, records = _compile_with_spy(
                    lambda t: t.sum(-1), (x,), mk=1
                )
                if expect_pair:
                    _assert_multi_kernel_pair(self, code)
                    self.assertEqual(len(records), 1)
                    self.assertIn(records[0]["picked"], (0, 1))
                else:
                    _assert_looped_reduction_route(
                        self,
                        code,
                        records,
                        outputs=1,
                        expected_aten={
                            "torch.ops.aten.sum.dim_IntList": 1
                        },
                    )
                torch.testing.assert_close(out, ref)
        with self.subTest(max_r=512), mock.patch.object(
            te_cfg, "persistent_reduction_max_rnumel", 512
        ):
            out, code, _, records = _compile_with_spy(
                lambda t: t.sum(-1), (x,), mk=1
            )
            _assert_looped_reduction_route(
                self,
                code,
                records,
                outputs=1,
                expected_aten={"torch.ops.aten.sum.dim_IntList": 1},
            )
            torch.testing.assert_close(out, ref)

    def test_default_mk0_path_unchanged(self):
        x = torch.rand(2, 64, device="npu")
        scalar = torch.tensor(1.5, device="npu")
        scalar_fn = lambda t, s: t.sum(-1) + s  # noqa: E731
        ref = scalar_fn(x, scalar)
        out, code, _ = _compile_and_run(scalar_fn, (x, scalar), mk=0)
        kernels = _parse_decorated_kernels(code)
        self.assertEqual(_parse_multi_kernels(code), [])
        self.assertEqual(
            [k["decorator"] for k in kernels.values()],
            ["persistent_reduction"],
        )
        torch.testing.assert_close(out, ref)

        x4 = torch.rand(2, 3, 8, 8, device="npu")

        def two_sum(t):
            return t.sum((0, 2, 3)), t.square().sum((0, 2, 3))

        ref4 = two_sum(x4)
        out4, code4, _ = _compile_and_run(two_sum, (x4,), mk=0)
        kernels4 = _parse_decorated_kernels(code4)
        self.assertEqual(_parse_multi_kernels(code4), [])
        self.assertFalse(
            any(
                k["decorator"] == "persistent_reduction"
                for k in kernels4.values()
            )
        )
        for got, want in zip(out4, ref4):
            torch.testing.assert_close(got, want)


# Wrapper excerpts reproduced from generated Torch 2.13 and 2.16 modules
# (2026-12-19 samples; kernel decorator metadata trimmed, wrapper structure
# and embedded benchmark helpers preserved). Torch 2.13 embeds each candidate
# kernel module, including its standalone ``def call(args)`` benchmark helper,
# inside a triple-quoted string; the executable graph entry remains
# ``Runner.call(self, args)`` in both versions.
_WRAPPER_213_GENERATED_SAMPLE = """triton_sample_kernel_0 = async_compile.triton('triton_sample_kernel_0', '''
import triton
import triton.language as tl

from torch_npu._inductor.triton_experimental import npu_triton_heuristics


@npu_triton_heuristics.reduction(
    reduction_hint=ReductionHint.INNER,
)
@triton.jit
def triton_sample_kernel_0(in_ptr0, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    r0_index = tl.arange(0, XBLOCK)[None, :]
    tl.store(out_ptr2 + r0_index, tl.load(in_ptr0 + r0_index))


def get_args():
    arg_0 = rand_strided((2, 257), (257, 1), device='npu:0', dtype=torch.float32)
    return arg_0, 2, 257,


def call(args):
    with torch.npu.utils.device(0):
        torch.npu.set_device(0)
        raw_stream0 = get_raw_stream(0)
        triton_sample_kernel_0.run(*args, stream=raw_stream0)


if __name__ == '__main__':
    args = get_args()
    call(args)
''', device_str='npu')
triton_sample_kernel_1 = async_compile.triton('triton_sample_kernel_1', '''
import triton
import triton.language as tl

from torch_npu._inductor.triton_experimental import npu_triton_heuristics


@npu_triton_heuristics.persistent_reduction(
    reduction_hint=ReductionHint.INNER,
)
@triton.jit
def triton_sample_kernel_1(in_ptr0, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    r0_index = tl.arange(0, XBLOCK)[None, :]
    tl.store(out_ptr2 + r0_index, tl.load(in_ptr0 + r0_index))


def get_args():
    arg_0 = rand_strided((2, 257), (257, 1), device='npu:0', dtype=torch.float32)
    return arg_0, 2, 257,


def call(args):
    with torch.npu.utils.device(0):
        torch.npu.set_device(0)
        raw_stream0 = get_raw_stream(0)
        triton_sample_kernel_1.run(*args, stream=raw_stream0)


if __name__ == '__main__':
    args = get_args()
    call(args)
''', device_str='npu')

arg_index = {
    0: [slice(0, 4, None)],
    1: [slice(0, 4, None)],
}
multi_kernel_0 = async_compile.multi_kernel('multi_kernel_0', [
    triton_sample_kernel_0,
    triton_sample_kernel_1,
], arg_index=arg_index)


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def call(self, args):
        arg0_1, = args
        args.clear()
        with torch.npu.utils.device(0):
            torch.npu.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf2 = empty_strided_npu((2, 257), (257, 1), torch.float32)
            raw_stream0 = get_raw_stream(0)
            multi_kernel_0.run(arg0_1, buf2, 2, 257, stream=raw_stream0)
            del arg0_1
        return (buf2, )
"""

_WRAPPER_216_GENERATED_SAMPLE = """import triton
import triton.language as tl

from torch_npu._inductor.triton_experimental import npu_triton_heuristics


@npu_triton_heuristics.reduction(
)
@triton.jit
def triton_sample_kernel_0(in_ptr0, out_ptr2):
    tl.store(out_ptr2, in_ptr0)


@npu_triton_heuristics.persistent_reduction(
)
@triton.jit
def triton_sample_kernel_1(in_ptr0, out_ptr2):
    tl.store(out_ptr2, in_ptr0)


multi_kernel_0 = async_compile.multi_kernel('multi_kernel_0', [
    triton_sample_kernel_0,
    triton_sample_kernel_1,
], arg_index=arg_index)


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def call(self, args):
        arg0_1, = args
        args.clear()
        with torch.npu.utils.device(0):
            torch.npu.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf2 = empty_strided_npu((2, 257), (257, 1), torch.float32)
            raw_stream0 = get_raw_stream(0)
            multi_kernel_0.run(arg0_1, buf2, 2, 257, stream=raw_stream0)
            del arg0_1
        return (buf2, )


def call(args):
    triton_sample_kernel_0.run(*args, stream=None)
"""


class TestWrapperCallScope(unittest.TestCase):
    def test_generated_213_wrapper_ignores_embedded_benchmark_helpers(self):
        code = _WRAPPER_213_GENERATED_SAMPLE
        self.assertEqual(len(_parse_wrapper_call_bodies(code)), 1)
        self.assertEqual(_run_calls(code), ["multi_kernel_0"])
        details = _run_call_details(code)
        self.assertEqual(len(details), 1)
        self.assertTrue(details[0][1].startswith("arg0_1, buf2, 2, 257,"))
        _assert_multi_kernel_pair(self, code)

    def test_generated_216_wrapper_ignores_standalone_call_helper(self):
        code = _WRAPPER_216_GENERATED_SAMPLE
        self.assertEqual(len(_parse_wrapper_call_bodies(code)), 1)
        self.assertEqual(_run_calls(code), ["multi_kernel_0"])
        _assert_multi_kernel_pair(self, code)

    def test_multiple_graph_wrappers_are_scoped_separately(self):
        code = (
            _WRAPPER_213_GENERATED_SAMPLE
            + "\n"
            + _WRAPPER_216_GENERATED_SAMPLE
        )
        self.assertEqual(len(_parse_wrapper_call_bodies(code)), 2)
        self.assertEqual(
            _run_calls(code), ["multi_kernel_0", "multi_kernel_0"]
        )

    def test_actual_duplicate_run_and_raw_fallback_are_rejected(self):
        run_line = (
            "            multi_kernel_0.run("
            "arg0_1, buf2, 2, 257, stream=raw_stream0)"
        )
        fallback_line = (
            "            torch.ops.aten._softmax.default("
            "arg0_1, -1, False)"
        )
        for label, code in (
            ("torch213", _WRAPPER_213_GENERATED_SAMPLE),
            ("torch216", _WRAPPER_216_GENERATED_SAMPLE),
        ):
            self.assertIn(run_line, code)
            duplicate = code.replace(run_line, run_line + "\n" + run_line)
            with self.subTest(label=label, case="duplicate"):
                self.assertEqual(
                    _run_calls(duplicate), ["multi_kernel_0", "multi_kernel_0"]
                )
                with self.assertRaises(AssertionError):
                    _assert_multi_kernel_pair(self, duplicate)
            fallback = code.replace(run_line, fallback_line)
            with self.subTest(label=label, case="fallback"):
                self.assertEqual(_run_calls(fallback), [])
                with self.assertRaises(AssertionError):
                    _assert_multi_kernel_pair(self, fallback)


# --- A2 qualified single-axis online-softmax MultiKernel coverage ---


def _a2_body_maps(body):
    assigns = _simple_assignments(body)
    tuples = {}
    for raw in body.splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        m = re.match(r"^\(?(\w+),\s*(\w+)\)?\s*=\s*(.+)$", ln)
        if m:
            tuples[m.group(1)] = m.group(3).strip()
            tuples[m.group(2)] = m.group(3).strip()
    return assigns, tuples


def _a2_strip_outer_parens(expr):
    s = expr.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        ok = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if depth == 0 and i != len(s) - 1:
                ok = False
                break
        if not ok:
            break
        s = s[1:-1].strip()
    return s


def _a2_uncast(expr):
    s = expr.strip()
    for _ in range(12):
        s = _a2_strip_outer_parens(s)
        m = re.match(r"^(.*)\.to\([^()]*\)$", s)
        if m:
            s = m.group(1).strip()
            continue
        break
    return s


def _a2_reachable_exprs(assigns, tuples, operand):
    seen = set()
    exprs = []

    def visit(x):
        x = x.strip()
        if not x or x in seen:
            return
        seen.add(x)
        found = False
        for source in (assigns, tuples):
            if x in source:
                found = True
                rhs = source[x]
                exprs.append(rhs)
                for ident in re.findall(r"\b[A-Za-z_]\w*\b", rhs):
                    if ident in assigns or ident in tuples:
                        visit(ident)
        if not found:
            exprs.append(x)
            for ident in re.findall(r"\b[A-Za-z_]\w*\b", x):
                if ident in assigns or ident in tuples:
                    visit(ident)

    visit(operand)
    return exprs, seen


def _a2_traces_regex(assigns, tuples, operand, pattern, seen=None, depth=0):
    if depth > 16:
        return False
    operand = operand.strip()
    if not operand:
        return False
    seen = set() if seen is None else seen
    if operand in seen:
        return False
    seen.add(operand)
    for source in (assigns, tuples):
        if operand in source:
            rhs = _a2_uncast(source[operand])
            if pattern.search(rhs):
                return True
            for ident in re.findall(r"\b[A-Za-z_]\w*\b", rhs):
                if ident in assigns or ident in tuples:
                    if _a2_traces_regex(
                        assigns, tuples, ident, pattern, seen, depth + 1
                    ):
                        return True
    if pattern.search(operand):
        return True
    for ident in re.findall(r"\b[A-Za-z_]\w*\b", operand):
        if ident in assigns or ident in tuples:
            if _a2_traces_regex(assigns, tuples, ident, pattern, seen, depth + 1):
                return True
    return False


_A2_EXP_RE = re.compile(r"\b(?:libdevice\.exp|tl\.exp|tl_math\.exp|math\.exp)\(")
_A2_RED_RE = re.compile(
    r"\b(?:tl\.sum|tl\.reduce|online_softmax_reduce|online_softmax_combine"
    r"|triton_helpers\.online_softmax_reduce)\b"
)


def _assert_softmax_store_dataflow_v2(testcase, body, *, epilogue_kind=None):
    stores = _store_args(body)
    testcase.assertEqual(len(stores), 1, f"expected one fused store, got {stores}")
    testcase.assertGreaterEqual(len(stores[0]), 2)
    value = stores[0][1].strip()
    assigns, tuples = _a2_body_maps(body)
    exprs, visited = _a2_reachable_exprs(assigns, tuples, value)
    joined = "\n".join(exprs)
    div = None
    for expr in exprs:
        cand = _a2_uncast(expr)
        parts = _split_top_level(cand, "/")
        if len(parts) == 2:
            num, den = parts[0].strip(), parts[1].strip()
            if _a2_traces_regex(assigns, tuples, num, _A2_EXP_RE) and _a2_traces_regex(
                assigns, tuples, den, _A2_RED_RE
            ):
                div = (num, den)
                break
    testcase.assertIsNotNone(
        div,
        f"store value {value} does not trace to softmax exp/sum division:\n{joined}",
    )
    if epilogue_kind:
        testcase.assertIn("+", joined, f"epilogue add missing:\n{joined}")
    if epilogue_kind == "weighted":
        testcase.assertTrue(
            any("*" in e for e in exprs),
            f"weighted epilogue multiply missing:\n{joined}",
        )
        load_vars = [
            name for name, rhs in assigns.items() if rhs.startswith("tl.load(")
        ]
        used_loads = sorted(v for v in load_vars if v in visited)
        testcase.assertGreaterEqual(
            len(used_loads), 2,
            f"weighted epilogue loads not fused: {used_loads}\n{joined}",
        )


class TestA2SoftmaxEligibilityContract(unittest.TestCase):
    def test_helper_capability_and_routes(self):
        completed = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--a2-eligibility-child",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
        )
        self.assertEqual(
            completed.returncode,
            0,
            "isolated eligibility child failed:\n" + completed.stdout,
        )

    def _check_helper_capability_and_routes(self):
        import sympy
        from types import SimpleNamespace

        from torch._inductor import config as inductor_config
        from torch_npu._inductor import decomposition as decomp_mod
        from torch_npu._inductor.triton_experimental import config as te_cfg
        from torch_npu._inductor.triton_experimental import device_props
        from torch_npu._inductor.triton_experimental.device_props import (
            PersistentReductionCapability,
        )

        def fake(shape, dtype, contiguous=True):
            return SimpleNamespace(
                device=SimpleNamespace(type="npu"),
                dtype=dtype,
                size=lambda: tuple(shape),
                dim=lambda: len(shape),
                is_contiguous=lambda: contiguous,
            )

        def call(x, dim=-1, online_softmax=True):
            width = x.size()[dim]
            with inductor_config.patch("online_softmax", online_softmax):
                return bool(
                    decomp_mod._npu_multi_kernel_softmax_triton_eligible(
                        x, dim, width, te_cfg
                    )
                )

        positives = (
            ((2, 1024), torch.float32),
            ((2, 1024), torch.float16),
            ((2, 1024), torch.bfloat16),
            ((2, 1023), torch.float32),
            ((2, 256), torch.float32),
            ((2, 3, 1024), torch.float32),
        )
        with (
            mock.patch.object(device_props, "is_a5", return_value=False),
            mock.patch.object(
                device_props,
                "get_known_persistent_reduction_capability",
                return_value=PersistentReductionCapability(True, 192 * 1024),
            ),
            mock.patch.object(
                device_props,
                "get_npu_ub_size_bytes",
                side_effect=AssertionError("A2 must use capability UB"),
            ),
        ):
            for shape, dtype in positives:
                with self.subTest(a2_positive=shape, dtype=dtype):
                    self.assertTrue(call(fake(shape, dtype)))
            self.assertFalse(call(fake((2, 1024), torch.float32), online_softmax=False))
            negatives = (
                ((2, 1025), torch.float32, -1),
                ((1, 1024), torch.float32, -1),
                ((1024,), torch.float32, -1),
                ((0, 1024), torch.float32, -1),
                ((2, 1024), torch.float64, -1),
                ((1024, 2), torch.float32, 0),
                ((sympy.Symbol("s0"), 1024), torch.float32, -1),
            )
            for shape, dtype, dim in negatives:
                with self.subTest(a2_negative=shape, dtype=dtype, dim=dim):
                    self.assertFalse(call(fake(shape, dtype), dim))
            self.assertFalse(call(fake((2, 1024), torch.float32, contiguous=False)))
        with mock.patch.object(device_props, "is_a5", return_value=False):
            for cap in (
                PersistentReductionCapability(False),
                PersistentReductionCapability(True, None),
                PersistentReductionCapability(True, 0),
                PersistentReductionCapability(True, 20479),
            ):
                with self.subTest(capability=cap), mock.patch.object(
                    device_props,
                    "get_known_persistent_reduction_capability",
                    return_value=cap,
                ), mock.patch.object(
                    device_props,
                    "get_npu_ub_size_bytes",
                    side_effect=AssertionError("A2 must use capability UB"),
                ):
                    self.assertFalse(call(fake((2, 1024), torch.float32)))
            with mock.patch.object(
                device_props,
                "get_known_persistent_reduction_capability",
                return_value=PersistentReductionCapability(True, 20480),
            ), mock.patch.object(
                device_props,
                "get_npu_ub_size_bytes",
                side_effect=AssertionError("A2 must use capability UB"),
            ):
                self.assertTrue(call(fake((2, 1024), torch.float32)))
            with mock.patch.object(
                device_props,
                "get_known_persistent_reduction_capability",
                return_value=PersistentReductionCapability(True, 192 * 1024),
            ), mock.patch.object(
                device_props,
                "get_npu_ub_size_bytes",
                side_effect=AssertionError("A2 must use capability UB"),
            ), mock.patch.object(te_cfg, "enable_persistent_reduction", False):
                self.assertFalse(call(fake((2, 1024), torch.float32)))
            with mock.patch.object(
                device_props,
                "get_known_persistent_reduction_capability",
                return_value=PersistentReductionCapability(True, 192 * 1024),
            ), mock.patch.object(
                device_props,
                "get_npu_ub_size_bytes",
                side_effect=AssertionError("A2 must use capability UB"),
            ), mock.patch.object(te_cfg, "persistent_reduction_max_rnumel", 512):
                self.assertFalse(call(fake((2, 1024), torch.float32)))
        # A5 keeps using the generic UB getter and never the A2 capability.
        with (
            mock.patch.object(device_props, "is_a5", return_value=True),
            mock.patch.object(
                device_props,
                "get_npu_ub_size_bytes",
                return_value=256 * 1024,
            ),
            mock.patch.object(
                device_props,
                "get_known_persistent_reduction_capability",
                side_effect=AssertionError("A5 must not call A2 capability"),
            ),
        ):
            for shape, dtype in positives:
                with self.subTest(a5_positive=shape, dtype=dtype):
                    self.assertTrue(call(fake(shape, dtype)))
            self.assertFalse(call(fake((2, 1025), torch.float32)))
            self.assertFalse(call(fake((1, 1024), torch.float32)))
            self.assertFalse(call(fake((2, 1024), torch.float64)))
            self.assertFalse(call(fake((2, 1024), torch.float32, contiguous=False)))


class _A2NPUGuard:
    def setUp(self):
        if torch_npu._C._npu_get_soc_version() != 224:
            self.skipTest("requires Ascend910B4")
        self.addCleanup(_reset_dynamo)


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
class TestA2MultiKernelSoftmaxRouting(_A2NPUGuard, unittest.TestCase):
    def _compile_pair(self, fn, args, mk, expected_pick, epilogue_kind=None):
        out, code, _, records = _compile_with_spy(
            fn, args, mk=mk, fullgraph=True
        )
        kernels, mkdef = _assert_multi_kernel_pair(self, code)
        for name in mkdef["kernels"]:
            _assert_softmax_store_dataflow_v2(
                self, kernels[name]["body"], epilogue_kind=epilogue_kind
            )
        wrapper = "\n".join(_parse_wrapper_call_bodies(code))
        self.assertNotIn("torch.ops.aten.", wrapper)
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["n_kernels"], 2)
        self.assertEqual(set(rec["kernel_names"]), set(mkdef["kernels"]))
        if expected_pick is None:
            self.assertIn(rec["picked"], (0, 1))
        else:
            self.assertEqual(rec["picked"], expected_pick)
        return out, code, records, kernels, mkdef

    def test_a2_softmax_pair_matrix(self):
        cases = (
            ("1024_f32_mk1", (2, 1024), torch.float32, 1, None),
            ("1024_f32_mk2", (2, 1024), torch.float32, 2, 0),
            ("1024_f32_mk3", (2, 1024), torch.float32, 3, 1),
            ("1024_f16_mk1", (2, 1024), torch.float16, 1, None),
            ("1024_bf16_mk1", (2, 1024), torch.bfloat16, 1, None),
            ("1023_f32_mk1", (2, 1023), torch.float32, 1, None),
            ("256_f32_mk1", (2, 256), torch.float32, 1, None),
            ("2x3x1024_f32_mk1", (2, 3, 1024), torch.float32, 1, None),
        )
        for label, shape, dtype, mk, pick in cases:
            with self.subTest(label=label):
                torch.manual_seed(101)
                x = torch.randn(*shape, device="npu", dtype=dtype)
                ref = torch.softmax(x, -1)
                out, code, _records, _kernels, _mkdef = self._compile_pair(
                    lambda t: torch.softmax(t, -1), (x,), mk, pick
                )
                torch.testing.assert_close(out, ref)
                row_sums = out.detach().float().sum(-1)
                row_err = float((row_sums - 1.0).abs().max().item())
                self.assertLessEqual(
                    row_err, torch.finfo(dtype).eps * 4,
                    f"{label}: row sum error {row_err}",
                )

    def test_a2_softmax_weighted_epilogue(self):
        torch.manual_seed(103)
        for label, dtype, mk, pick in (
            ("weighted_f32_mk1", torch.float32, 1, None),
            ("weighted_f32_mk3", torch.float32, 3, 1),
            ("weighted_f16_mk1", torch.float16, 1, None),
        ):
            with self.subTest(label=label):
                x = torch.randn(2, 1024, device="npu", dtype=dtype)
                w = torch.randn(2, 1024, device="npu", dtype=dtype).abs() + 0.5
                b = torch.randn(2, 1024, device="npu", dtype=dtype)
                fn = lambda t, ww, bb: torch.softmax(t, -1) * ww + bb  # noqa: E731
                ref = torch.softmax(x, -1) * w + b
                out, *_ = self._compile_pair(
                    fn, (x, w, b), mk, pick, epilogue_kind="weighted"
                )
                torch.testing.assert_close(out, ref)
        with self.subTest(label="plus1_f32_mk1"):
            torch.manual_seed(104)
            x = torch.randn(2, 1024, device="npu", dtype=torch.float32)
            out, *_ = self._compile_pair(
                lambda t: torch.softmax(t, -1) + 1.0,
                (x,),
                1,
                None,
                epilogue_kind="plus1",
            )
            torch.testing.assert_close(out, torch.softmax(x, -1) + 1.0)

    def test_a2_softmax_default_mk0_and_negatives(self):
        torch.manual_seed(105)
        x = torch.randn(2, 1024, device="npu")
        out, code, _ = _compile_and_run(
            lambda t: torch.softmax(t, -1), (x,), mk=0
        )
        _assert_raw_softmax_route(self, code)
        torch.testing.assert_close(out, torch.softmax(x, -1))

        x256 = torch.randn(2, 256, device="npu")
        out, code, _ = _compile_and_run(
            lambda t: torch.softmax(t, -1), (x256,), mk=0
        )
        kernels = _parse_decorated_kernels(code)
        self.assertEqual(_parse_multi_kernels(code), [])
        self.assertEqual({v["decorator"] for v in kernels.values()}, {"reduction"})
        self.assertNotIn("persistent_reduction(", _strip_comment_lines(code))
        self.assertNotIn(
            "torch.ops.aten._softmax.default(", _strip_comment_lines(code)
        )
        torch.testing.assert_close(out, torch.softmax(x256, -1))

        x_disabled = torch.randn(2, 1024, device="npu")
        out, code, _, records = _compile_with_spy(
            lambda t: torch.softmax(t, -1), (x_disabled,), mk=1,
            fullgraph=True, extra_patch={"online_softmax": False},
        )
        _assert_raw_softmax_route(self, code)
        self.assertEqual(records, [])
        torch.testing.assert_close(out, torch.softmax(x_disabled, -1))

        for shape in ((2, 1025), (1, 1024), (1024,), (0, 1024)):
            with self.subTest(raw_shape=shape):
                torch.manual_seed(106)
                x = (
                    torch.empty(shape, device="npu")
                    if 0 in shape
                    else torch.randn(*shape, device="npu")
                )
                ref = torch.softmax(x, -1)
                out, code, _, records = _compile_with_spy(
                    lambda t: torch.softmax(t, -1), (x,), mk=1, fullgraph=True
                )
                _assert_raw_softmax_route(self, code)
                self.assertEqual(records, [])
                torch.testing.assert_close(out, ref)

        x_sym = torch.randn(2, 1024, device="npu")
        ref_sym = torch.softmax(x_sym, -1)
        out, code, _, records = _compile_with_spy(
            lambda t: torch.softmax(t, -1),
            (x_sym,),
            mk=1,
            fullgraph=True,
            mark_dims=[0],
        )
        _assert_raw_softmax_route(self, code)
        self.assertEqual(records, [])
        torch.testing.assert_close(out, ref_sym)

        base_nc = torch.randn(2, 2048, device="npu")
        x_nc = base_nc[:, ::2]
        self.assertEqual(tuple(x_nc.shape), (2, 1024))
        self.assertEqual(tuple(x_nc.stride()), (2048, 2))
        self.assertFalse(x_nc.is_contiguous())
        ref_nc = torch.softmax(x_nc, -1)
        out, code, _, records = _compile_with_spy(
            lambda t: torch.softmax(t, -1), (x_nc,), mk=1, fullgraph=True
        )
        _assert_raw_softmax_route(self, code)
        self.assertEqual(records, [])
        torch.testing.assert_close(out, ref_nc)

        x_nl = torch.randn(1024, 2, device="npu")
        ref_nl = torch.softmax(x_nl, 0)
        out, code, _, records = _compile_with_spy(
            lambda t: torch.softmax(t, 0), (x_nl,), mk=1, fullgraph=True
        )
        _assert_raw_softmax_route(self, code, dim=0)
        self.assertEqual(records, [])
        torch.testing.assert_close(out, ref_nl)

        torch.manual_seed(107)
        x_one = torch.randn(1, 256, device="npu")
        out, code, _, records = _compile_with_spy(
            lambda t: torch.softmax(t, -1), (x_one,), mk=1, fullgraph=True
        )
        kernels = _parse_decorated_kernels(code)
        self.assertEqual(_parse_multi_kernels(code), [])
        self.assertEqual(records, [])
        self.assertEqual({v["decorator"] for v in kernels.values()}, {"reduction"})
        self.assertNotIn(
            "torch.ops.aten._softmax.default(", _strip_comment_lines(code)
        )
        torch.testing.assert_close(out, torch.softmax(x_one, -1))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--a2-eligibility-child":
        TestA2SoftmaxEligibilityContract()._check_helper_capability_and_routes()
        raise SystemExit(0)
    import unittest as _unittest

    _unittest.main()
