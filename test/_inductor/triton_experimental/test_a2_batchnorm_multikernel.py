# Copyright (c) 2026, Huawei Technologies Co., Ltd
"""Focused tests for narrow A2 MultiKernel reduction admission.

The verified A2 capability is restricted to exact Ascend910B4 (raw SoC 224)
under explicit ``config.triton.multi_kernel`` for static multi-axis FP32
sum/Welford reductions with the qualified baseline gate, bounded single-axis
FP32 inner sums (1 < r <= 256, proven FP32 IR buffer dtypes), and the shared
flat reduction layout proof. Default MK0 behavior, A5 admission and the
default MK0 A2 softmax route stay unchanged (explicit-MK A2 softmax is
qualified separately); unknown/unverified SoCs, wrong/missing dtypes,
crossed/dynamic layouts, singleton x and over-budget reductions fail closed.

Importing production codegen/Inductor modules mutates process-global backend
registry state, so every test runs its production imports and assertions in a
fresh isolated subprocess with a finite timeout.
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
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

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


def _compile_and_run(fn, args, *, mk, fullgraph=False, mark_dims=None, extra_patch=None):
    from torch._dynamo import mark_dynamic
    from torch._inductor.utils import run_and_get_code

    _reset_dynamo()
    if mark_dims:
        for dim in mark_dims:
            mark_dynamic(args[0], dim)
    with _compile_config_context(mk=mk, extra_patch=extra_patch):
        compiled = torch.compile(
            fn,
            fullgraph=fullgraph,
            options={"npu_backend": "triton_experimental"},
        )
        out, codes = run_and_get_code(compiled, *args)
    if isinstance(codes, str):
        codes = [codes]
    return out, "\n".join(codes)


def _compile_with_spies(fn, args, **kwargs):
    from torch._inductor.codegen.multi_kernel import MultiKernelCall
    from torch_npu._inductor.triton_experimental.codegen.triton import (
        NPUTritonScheduling,
    )

    created = []
    picked = []
    orig_choices = NPUTritonScheduling.create_kernel_choices
    orig_run = MultiKernelCall.run

    def spy_choices(self, *a, **k):
        res = orig_choices(self, *a, **k)
        created.append(
            {
                "n": len(res),
                "members": [
                    (
                        bool(getattr(c, "persistent_reduction", False)),
                        bool(getattr(c, "_in_multi_kernel", False)),
                        isinstance(
                            getattr(c, "_npu_flat_reduction_layout", None), dict
                        ),
                    )
                    for c in res
                ],
            }
        )
        return res

    def spy_run(self, *a, **k):
        out = orig_run(self, *a, **k)
        picked.append(
            (
                int(getattr(self, "picked_kernel", -1)),
                len(getattr(self, "_kernels", []) or []),
            )
        )
        return out

    with mock.patch.object(
        NPUTritonScheduling, "create_kernel_choices", spy_choices
    ), mock.patch.object(MultiKernelCall, "run", spy_run):
        out, code = _compile_and_run(fn, args, **kwargs)
    return out, code, created, picked


def _strip_comment_lines(code):
    return "\n".join(
        ln for ln in code.splitlines() if not ln.lstrip().startswith("#")
    )


def _parse_decorated_kernels(code):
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


def _split_kernel_bodies(code):
    starts = [
        (m.start(), m.group(1))
        for m in re.finditer(r"^def (triton_\w+)\(", code, re.M)
    ]
    out = []
    for idx, (pos, name) in enumerate(starts):
        end = starts[idx + 1][0] if idx + 1 < len(starts) else len(code)
        out.append((name, code[pos:end]))
    return out


def _simple_assignments(body):
    assigns = {}
    for raw in body.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("if ", "for ", "while ", "def ", "return ")):
            continue
        m = re.match(r"^(\w+)\s*=\s*(.+)$", line)
        if m:
            assigns[m.group(1)] = m.group(2).strip()
    return assigns


def _traces_to_scalar_load(assigns, scalar_loads, operand, seen=None, depth=0):
    operand = operand.strip()
    if operand in scalar_loads:
        return True
    if depth > 12 or operand not in assigns:
        return False
    seen = set() if seen is None else seen
    if operand in seen:
        return False
    seen.add(operand)
    for ident in re.findall(r"\b([A-Za-z_]\w*)\b", assigns[operand]):
        if ident in scalar_loads or (
            ident in assigns
            and _traces_to_scalar_load(
                assigns, scalar_loads, ident, seen, depth + 1
            )
        ):
            return True
    return False


def _assert_scalar_broadcast_rank_matches_dense(testcase, code, *, require_any=True):
    checked = 0
    for kname, body in _split_kernel_bodies(code):
        assigns = _simple_assignments(body)
        scalar_loads = set()
        broadcasts = []
        for raw in body.splitlines():
            line = raw.strip()
            m_load = re.match(r"^(\w+)\s*=\s*tl\.load\(.+\)$", line)
            if m_load and re.search(r"load\([^)]*\+\s*\(0\)\)", line):
                scalar_loads.add(m_load.group(1))
            m_bcast = re.match(
                r"^(\w+)\s*=\s*tl\.broadcast_to\((\w+),\s*\[([^\]]*)\]\)$",
                line,
            )
            if m_bcast:
                dims = [
                    part.strip()
                    for part in m_bcast.group(3).split(",")
                    if part.strip()
                ]
                broadcasts.append((m_bcast.group(1), m_bcast.group(2), dims))
        dense_ranks = {
            len(dims)
            for _dst, _src, dims in broadcasts
            if len(dims) > 1
            and any(dim not in ("1", "True", "False") for dim in dims)
        }
        scalar_bcasts = [
            (dst, src, dims)
            for dst, src, dims in broadcasts
            if _traces_to_scalar_load(assigns, scalar_loads, src)
        ]
        if dense_ranks and scalar_bcasts:
            for dst, _src, dims in scalar_bcasts:
                testcase.assertIn(
                    len(dims),
                    dense_ranks,
                    f"{kname}: scalar broadcast {dst} rank {len(dims)} "
                    f"(dims={dims}) does not match dense tile ranks "
                    f"{sorted(dense_ranks)}:\n{body}",
                )
            checked += len(scalar_bcasts)
    if require_any:
        testcase.assertGreater(
            checked,
            0,
            "expected at least one scalar-load broadcast in a dense tile",
        )
    return checked


def _pers_stub(
    *,
    hint=None,
    xnumel=3,
    rnumel=128,
    rtypes=("welford_reduce",),
    num_sched=2,
    r_sizes=(2, 8, 8),
    dtype=torch.float32,
    src_dtype=torch.float32,
    cooperative=False,
    mix_order=False,
    r_numels=None,
    include_numel=True,
    include_rnumel=True,
    read_dtype=None,
    write_dtype=torch.float32,
    read_dep_type="memory",
    write_dep_type="memory",
    missing_buffers=(),
    fused_read_dtype=None,
    fused_write_dtype=None,
    fused_read_dep_type="memory",
    fused_mutations=(),
    fused_weak_mutating_buf=None,
):
    import sympy
    if hint is None:
        from torch._inductor.runtime.hints import ReductionHint

        hint = ReductionHint.DEFAULT
    from torch_npu._inductor.triton_experimental.codegen.triton import (
        NPUTritonKernel,
    )

    r_dims = list(r_sizes) if r_sizes is not None else [rnumel]
    rnodes = [
        SimpleNamespace(
            node=SimpleNamespace(
                data=SimpleNamespace(
                    reduction_type=rt,
                    dtype=dtype,
                    src_dtype=src_dtype,
                    get_reduction_size=lambda _d=r_dims: _d,
                )
            ),
            get_ranges=lambda _d=r_dims: ([xnumel], _d),
        )
        for rt in rtypes
    ]
    from torch._inductor.dependencies import MemoryDep, StarDep, WeakDep

    def _dep(kind, dep_dtype, name):
        if dep_dtype is None:
            return ()
        if kind == "star":
            return (StarDep(name),)
        if kind == "weak":
            return (WeakDep(name, fused_weak_mutating_buf or "fused_output"),)
        return (MemoryDep(name, sympy.Integer(0), (), ()),)

    rw = None
    if read_dtype is not None or write_dtype is not None:
        rw = SimpleNamespace(
            reads=_dep(read_dep_type, read_dtype, "input"),
            writes=_dep(write_dep_type, write_dtype, "output"),
        )
        for rn in rnodes:
            rn.read_writes = rw
    sched_nodes = []
    for _ in range(num_sched):
        sn = SimpleNamespace()
        if rw is not None:
            sn.read_writes = rw
        sched_nodes.append(sn)
    if fused_read_dtype is not None or fused_write_dtype is not None:
        fused_rw = SimpleNamespace(
            reads=_dep(fused_read_dep_type, fused_read_dtype, "fused_input"),
            writes=_dep("memory", fused_write_dtype, "fused_output"),
        )
        fused_out = SimpleNamespace(
            get_name=lambda: "fused_output",
            get_mutations=lambda _m=tuple(fused_mutations): _m,
        )
        sched_nodes.append(
            SimpleNamespace(
                read_writes=fused_rw,
                get_outputs=lambda _o=(fused_out,): _o,
            )
        )
    features_kwargs = dict(
        reduction_nodes_numels=(
            r_numels if r_numels is not None else (rnumel,)
        ),
        get_reduction_hint=lambda: hint,
        reduction_nodes=lambda: rnodes,
        scheduler_nodes=lambda: sched_nodes,
    )
    if include_numel:
        features_kwargs["numel"] = (
            sympy.Integer(xnumel)
            if isinstance(xnumel, int) and not isinstance(xnumel, bool)
            else xnumel
        )
    if include_rnumel:
        features_kwargs["reduction_numel"] = (
            sympy.Integer(rnumel)
            if isinstance(rnumel, int) and not isinstance(rnumel, bool)
            else rnumel
        )
    features = SimpleNamespace(**features_kwargs)
    return SimpleNamespace(
        inside_reduction=True,
        cooperative_reduction=cooperative,
        mix_order_reduction=mix_order,
        features=features,
        _get_persistent_RBLOCK=NPUTritonKernel._get_persistent_RBLOCK,
        _NPU_ARGREDUCE_TYPES=NPUTritonKernel._NPU_ARGREDUCE_TYPES,
    )


def _call_persistent_gate(
    stub_kwargs,
    *,
    mk,
    is_a5,
    soc=224,
    soc_error=False,
    layout_fact="default",
    max_r=2048,
    batch_invariant=False,
    ub_side_effect=None,
):
    from torch._inductor import config
    from torch_npu._inductor.triton_experimental import config as ncfg, device_props
    from torch_npu._inductor.triton_experimental.codegen import (
        npu_header,
        triton as te_triton,
    )
    from torch_npu._inductor.triton_experimental.codegen.triton import (
        NPUTritonKernel,
    )

    def _try_get_buffer(name):
        if name in stub_kwargs.get("missing_buffers", ()):
            return None
        if name == "input":
            dtype = stub_kwargs.get("read_dtype")
        elif name == "output":
            dtype = stub_kwargs.get("write_dtype", torch.float32)
        elif name == "fused_input":
            dtype = stub_kwargs.get("fused_read_dtype")
        elif name == "fused_output":
            dtype = stub_kwargs.get("fused_write_dtype")
        else:
            return None
        if dtype is None:
            return None
        return SimpleNamespace(get_dtype=lambda _d=dtype: _d)

    def _get_buffer(name):
        buf = _try_get_buffer(name)
        if buf is None:
            raise RuntimeError(f"Failed to find buffer matching name {name}")
        return buf

    fake_v = SimpleNamespace(
        graph=SimpleNamespace(
            sizevars=SimpleNamespace(simplify=lambda x: x),
            try_get_buffer=_try_get_buffer,
            get_buffer=_get_buffer,
        )
    )
    kernel = _pers_stub(**stub_kwargs)
    fact = {"rnumel": 128} if layout_fact == "default" else layout_fact
    kernel._npu_flat_reduction_layout_proven = lambda *a, **k: fact
    patches = [
        mock.patch.object(te_triton, "V", fake_v),
        mock.patch.object(device_props, "is_a5", return_value=is_a5),
        mock.patch.object(ncfg, "enable_persistent_reduction", True),
        mock.patch.object(ncfg, "persistent_reduction_max_rnumel", max_r),
        mock.patch.object(
            npu_header, "_is_batch_invariant", return_value=batch_invariant
        ),
        mock.patch.object(
            NPUTritonKernel,
            "_npu_flat_reduction_layout_proven",
            new=staticmethod(lambda *a, **k: fact),
        ),
    ]
    if not is_a5:
        if soc_error:
            patches.append(
                mock.patch.object(
                    device_props,
                    "_soc_version_no_init",
                    side_effect=RuntimeError("probe failed"),
                )
            )
        else:
            patches.append(
                mock.patch.object(
                    device_props,
                    "_soc_version_no_init",
                    return_value=soc,
                )
            )
        patches.append(
            mock.patch.object(
                device_props,
                "get_npu_ub_size_bytes",
                side_effect=ub_side_effect
                or AssertionError("A2 must not use the generic UB fallback"),
            )
        )
    else:
        patches.append(
            mock.patch.object(
                device_props,
                "get_npu_ub_size_bytes",
                return_value=256 * 1024,
            )
        )
        patches.append(
            mock.patch.object(
                device_props,
                "get_known_persistent_reduction_capability",
                side_effect=AssertionError("A5 must not call the A2 capability"),
            )
        )
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        stack.enter_context(config.patch({"triton.multi_kernel": mk}))
        return NPUTritonKernel.should_use_persistent_reduction(kernel)


def _isolated_cases():
    class _IsolatedCases(unittest.TestCase):
        def test_persistent_layout_consumer_and_choices_signature(self):
            from torch_npu._inductor.triton_experimental.codegen.triton import (
                NPUTritonKernel,
                NPUTritonScheduling,
            )

            fact = {"rnumel": 128}
            for member in (False, True):
                for persistent, layout in ((True, fact), (False, fact), (True, None)):
                    with self.subTest(member=member, persistent=persistent, layout=layout):
                        kernel = SimpleNamespace(
                            persistent_reduction=persistent,
                            _in_multi_kernel=member,
                            _npu_flat_reduction_layout=layout,
                        )
                        self.assertIs(
                            NPUTritonKernel._npu_flat_persistent_layout(kernel),
                            layout if persistent else None,
                        )
            scheduler = SimpleNamespace(kernel_type=mock.Mock())
            with _compile_config_context(mk=0):
                choices = NPUTritonScheduling.create_kernel_choices(
                    scheduler, None, [], {}, allow_tma_variants=True
                )
            self.assertEqual(choices, [scheduler.kernel_type.return_value])
            scheduler.kernel_type.assert_called_once_with()

        def test_capability_contract(self):
            from torch_npu._inductor.triton_experimental import device_props

            def clear():
                device_props._soc_version_no_init.cache_clear()

            self.addCleanup(clear)
            with mock.patch.object(
                torch_npu.npu,
                "_lazy_init",
                side_effect=AssertionError("capability must not lazy-init NPU"),
            ):
                with mock.patch.object(
                    torch_npu._C, "_npu_get_soc_version", return_value=224
                ):
                    clear()
                    cap = device_props.get_known_persistent_reduction_capability()
                    self.assertTrue(cap.supported)
                    self.assertEqual(cap.ub_bytes, 192 * 1024)

                with mock.patch.object(
                    torch_npu._C, "_npu_get_soc_version", return_value=260
                ):
                    clear()
                    cap = device_props.get_known_persistent_reduction_capability()
                    self.assertFalse(cap.supported)
                    self.assertIsNone(cap.ub_bytes)

                for bad_soc in (
                    None,
                    True,
                    False,
                    -1,
                    100,
                    200,
                    220,
                    221,
                    222,
                    223,
                    224.0,
                    "224",
                    225,
                    240,
                    250,
                    260,
                ):
                    with self.subTest(bad_soc=bad_soc), mock.patch.object(
                        torch_npu._C,
                        "_npu_get_soc_version",
                        return_value=bad_soc,
                    ):
                        clear()
                        cap = (
                            device_props.get_known_persistent_reduction_capability()
                        )
                        self.assertFalse(cap.supported, f"unexpected {bad_soc!r}")
                        self.assertIsNone(cap.ub_bytes)

                with mock.patch.object(
                    torch_npu._C,
                    "_npu_get_soc_version",
                    side_effect=RuntimeError("probe failed"),
                ):
                    clear()
                    cap = device_props.get_known_persistent_reduction_capability()
                    self.assertFalse(cap.supported)
                    self.assertIsNone(cap.ub_bytes)

                # get_npu_ub_size_bytes default/A5 semantics stay unchanged.
                for soc, expected in (
                    (224, 192 * 1024),
                    (260, 256 * 1024),
                ):
                    with self.subTest(ub_soc=soc), mock.patch.object(
                        torch_npu._C,
                        "_npu_get_soc_version",
                        return_value=soc,
                    ):
                        clear()
                        self.assertEqual(
                            device_props.get_npu_ub_size_bytes(), expected
                        )
                with mock.patch.object(
                    torch_npu._C,
                    "_npu_get_soc_version",
                    side_effect=RuntimeError("probe failed"),
                ):
                    clear()
                    self.assertEqual(
                        device_props.get_npu_ub_size_bytes(), 192 * 1024
                    )

        def test_a2_gate_contract(self):
            from torch._inductor.runtime.hints import ReductionHint

            for width, expected in ((768, True), (1024, True), (1025, False), (2048, False)):
                with self.subTest(softmax_reduction_width=width):
                    self.assertEqual(
                        _call_persistent_gate(
                            dict(
                                hint=ReductionHint.INNER,
                                rnumel=width,
                                r_sizes=(width,),
                                rtypes=("online_softmax_reduce",),
                                read_dtype=torch.float32,
                            ),
                            mk=1,
                            is_a5=False,
                            layout_fact={"rnumel": width},
                        ),
                        expected,
                    )

            # The reduction buffers remain qualified in every case. Only a
            # separate fused pointwise node changes its read/write contract.
            qualified = dict(
                hint=ReductionHint.INNER, rnumel=128, r_sizes=(128,),
                rtypes=("online_softmax_reduce",), read_dtype=torch.float32,
                num_sched=1,
            )
            for read_dtype, write_dtype, kind, expected in (
                (torch.float32, torch.float32, "memory", True),
                (torch.float16, torch.bfloat16, "memory", True),
                (torch.float64, torch.float32, "memory", False),
                (torch.float32, torch.bool, "memory", False),
                (torch.float32, torch.float32, "star", False),
            ):
                with self.subTest(fused_read=read_dtype, fused_write=write_dtype, kind=kind):
                    args = dict(qualified, fused_read_dtype=read_dtype,
                                fused_write_dtype=write_dtype, fused_read_dep_type=kind)
                    self.assertEqual(_call_persistent_gate(args, mk=1, is_a5=False), expected)

            positive = {
                "welford_multi_axis_default": dict(
                    hint=ReductionHint.DEFAULT,
                    rtypes=("welford_reduce",),
                    num_sched=2,
                    r_sizes=(2, 8, 8),
                    read_dtype=torch.float32,
                ),
                "two_sum_multi_axis_default": dict(
                    hint=ReductionHint.DEFAULT,
                    rtypes=("sum", "sum"),
                    num_sched=8,
                    r_sizes=(2, 8, 8),
                    read_dtype=torch.float32,
                ),
                "single_sum_multi_axis_inner_fused": dict(
                    hint=ReductionHint.INNER,
                    rtypes=("sum",),
                    num_sched=3,
                    r_sizes=(2, 8, 8),
                    read_dtype=torch.float32,
                ),
                "single_sum_multi_axis_default_fused": dict(
                    hint=ReductionHint.DEFAULT,
                    rtypes=("sum",),
                    num_sched=2,
                    r_sizes=(2, 8, 8),
                    read_dtype=torch.float32,
                ),
                "generic_shape_sum": dict(
                    hint=ReductionHint.DEFAULT,
                    xnumel=16,
                    rnumel=64,
                    rtypes=("sum",),
                    num_sched=2,
                    r_sizes=(4, 4, 4),
                    read_dtype=torch.float32,
                ),
            }
            for label, kw in positive.items():
                with self.subTest(positive=label):
                    self.assertTrue(
                        _call_persistent_gate(kw, mk=1, is_a5=False),
                        f"expected A2 admission for {label}",
                    )
            for label, kw in positive.items():
                with self.subTest(mk0=label):
                    self.assertFalse(
                        _call_persistent_gate(kw, mk=0, is_a5=False),
                        f"MK0 must stay closed for {label}",
                    )

            # Multi-axis FP32 sum/Welford fused buffer dtype & mutation contract:
            # mirrors BatchNorm running_mean/running_var in-place updates
            # (declared mutation StarDep and ordering WeakDep) while rejecting
            # non-FP32 fused prologues/epilogues and undeclared opaque deps.
            bn_qualified = dict(
                hint=ReductionHint.DEFAULT,
                rnumel=128,
                r_sizes=(2, 8, 8),
                rtypes=("sum",),
                read_dtype=torch.float32,
                num_sched=1,
            )
            for label, extra, expected in (
                (
                    "fused_fp32_memory",
                    dict(
                        fused_read_dtype=torch.float32,
                        fused_write_dtype=torch.float32,
                        fused_read_dep_type="memory",
                    ),
                    True,
                ),
                (
                    "fused_declared_fp32_mutation_stardep",
                    dict(
                        fused_read_dtype=torch.float32,
                        fused_write_dtype=torch.float32,
                        fused_read_dep_type="star",
                        fused_mutations=("fused_input",),
                    ),
                    True,
                ),
                (
                    "fused_self_output_weakdep",
                    dict(
                        fused_read_dtype=torch.float32,
                        fused_write_dtype=torch.float32,
                        fused_read_dep_type="weak",
                        fused_weak_mutating_buf="fused_output",
                    ),
                    True,
                ),
                (
                    "fused_bool_epilogue",
                    dict(
                        fused_read_dtype=torch.float32,
                        fused_write_dtype=torch.bool,
                        fused_read_dep_type="memory",
                    ),
                    False,
                ),
                (
                    "fused_fp16_prologue",
                    dict(
                        fused_read_dtype=torch.float16,
                        fused_write_dtype=torch.float32,
                        fused_read_dep_type="memory",
                    ),
                    False,
                ),
                (
                    "fused_fp64_prologue",
                    dict(
                        fused_read_dtype=torch.float64,
                        fused_write_dtype=torch.float32,
                        fused_read_dep_type="memory",
                    ),
                    False,
                ),
                (
                    "fused_undeclared_stardep",
                    dict(
                        fused_read_dtype=torch.float32,
                        fused_write_dtype=torch.float32,
                        fused_read_dep_type="star",
                    ),
                    False,
                ),
                (
                    "fused_declared_fp16_mutation_stardep",
                    dict(
                        fused_read_dtype=torch.float16,
                        fused_write_dtype=torch.float32,
                        fused_read_dep_type="star",
                        fused_mutations=("fused_input",),
                    ),
                    False,
                ),
                (
                    "fused_foreign_weakdep",
                    dict(
                        fused_read_dtype=torch.float32,
                        fused_write_dtype=torch.float32,
                        fused_read_dep_type="weak",
                        fused_weak_mutating_buf="other_output",
                    ),
                    False,
                ),
                (
                    "missing_read_dtype",
                    dict(num_sched=2, read_dtype=None),
                    False,
                ),
                (
                    "missing_write_dtype",
                    dict(num_sched=2, write_dtype=None),
                    False,
                ),
                (
                    "missing_read_buffer",
                    dict(num_sched=2, missing_buffers=("input",)),
                    False,
                ),
            ):
                with self.subTest(a2_bn_fused=label):
                    args = dict(bn_qualified, **extra)
                    self.assertEqual(
                        _call_persistent_gate(args, mk=1, is_a5=False),
                        expected,
                    )

            for width in (2, 128, 192, 255, 256):
                for mk in (0, 1):
                    with self.subTest(single_axis_sum_width=width, mk=mk):
                        self.assertEqual(
                            _call_persistent_gate(
                                dict(
                                    hint=ReductionHint.INNER,
                                    rnumel=width,
                                    r_sizes=(width,),
                                    rtypes=("sum",),
                                    num_sched=1,
                                    read_dtype=torch.float32,
                                ),
                                mk=mk,
                                is_a5=False,
                                layout_fact={"rnumel": width},
                            ),
                            bool(mk),
                        )

            for mk in (0, 1):
                with self.subTest(single_axis_two_sum_mk=mk):
                    self.assertEqual(
                        _call_persistent_gate(
                            dict(
                                hint=ReductionHint.INNER,
                                rnumel=128,
                                r_sizes=(128,),
                                rtypes=("sum", "sum"),
                                num_sched=2,
                                read_dtype=torch.float32,
                            ),
                            mk=mk,
                            is_a5=False,
                            layout_fact={"rnumel": 128},
                        ),
                        bool(mk),
                    )

            negatives = {
                "single_axis_sum_width_1": dict(
                    hint=ReductionHint.INNER,
                    rnumel=1,
                    r_sizes=(1,),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=torch.float32,
                ),
                "single_axis_sum_default": dict(
                    hint=ReductionHint.DEFAULT,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=2,
                    read_dtype=torch.float32,
                ),
                "single_axis_sum_too_wide": dict(
                    hint=ReductionHint.INNER,
                    rnumel=257,
                    r_sizes=(257,),
                    rtypes=("sum",),
                    read_dtype=torch.float32,
                ),
                "single_axis_sum_fp16": dict(
                    hint=ReductionHint.INNER,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    dtype=torch.float16,
                    src_dtype=torch.float16,
                    read_dtype=torch.float16,
                ),
                "single_axis_sum_missing_read_dtype": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=1,
                ),
                "single_axis_sum_missing_read_writes": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=None,
                    write_dtype=None,
                ),
                "single_axis_sum_missing_write_dtype": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=torch.float32,
                    write_dtype=None,
                ),
                "single_axis_sum_fp16_write_dtype": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=torch.float32,
                    write_dtype=torch.float16,
                ),
                "single_axis_sum_star_read_dep": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=torch.float32,
                    read_dep_type="star",
                ),
                "single_axis_sum_star_write_dep": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=torch.float32,
                    write_dep_type="star",
                ),
                "single_axis_sum_missing_read_buffer": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=torch.float32,
                    missing_buffers=("input",),
                ),
                "single_axis_sum_missing_write_buffer": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=torch.float32,
                    missing_buffers=("output",),
                ),
                "online_softmax_star_read_dep": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("online_softmax_reduce",),
                    num_sched=2,
                    read_dtype=torch.float32,
                    read_dep_type="star",
                ),
                "online_softmax_missing_read_buffer": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("online_softmax_reduce",),
                    num_sched=2,
                    read_dtype=torch.float32,
                    missing_buffers=("input",),
                ),
                "single_axis_sum_fp16_read_dtype": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=torch.float16,
                ),
                "single_axis_sum_bf16_read_dtype": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=torch.bfloat16,
                ),
                "single_axis_sum_fp64_read_dtype": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=torch.float64,
                ),
                "single_axis_sum_i64_read_dtype": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=torch.int64,
                ),
                "single_axis_sum_mixed_welford": dict(
                    hint=ReductionHint.INNER,
                    rnumel=128,
                    r_sizes=(128,),
                    rtypes=("sum", "welford_reduce"),
                    num_sched=2,
                    read_dtype=torch.float32,
                ),
                "single_axis_welford": dict(
                    hint=ReductionHint.INNER,
                    r_sizes=(128,),
                    rtypes=("welford_reduce",),
                    num_sched=2,
                    read_dtype=torch.float32,
                ),
                "online_softmax": dict(
                    hint=ReductionHint.INNER,
                    r_sizes=(128,),
                    rtypes=("online_softmax_reduce",),
                    num_sched=2,
                ),
                "outer_hint": dict(
                    hint=ReductionHint.OUTER,
                    r_sizes=(2, 8, 8),
                    rtypes=("sum", "sum"),
                    num_sched=2,
                    read_dtype=torch.float32,
                ),
                "max_type": dict(rtypes=("max",), num_sched=3, read_dtype=torch.float32),
                "min_type": dict(rtypes=("min",), num_sched=3, read_dtype=torch.float32),
                "prod_type": dict(rtypes=("prod",), num_sched=3, read_dtype=torch.float32),
                "any_type": dict(rtypes=("any",), num_sched=3, read_dtype=torch.float32),
                "argmax_type": dict(
                    rtypes=("argmax_with_value",), num_sched=2, read_dtype=torch.float32
                ),
                "none_type": dict(rtypes=(None,), num_sched=3, read_dtype=torch.float32),
                "mixed_sum_max": dict(
                    rtypes=("sum", "max"), num_sched=3, read_dtype=torch.float32
                ),
                "fp16": dict(
                    rtypes=("sum", "sum"),
                    num_sched=8,
                    dtype=torch.float16,
                    src_dtype=torch.float16,
                ),
                "bf16": dict(
                    rtypes=("sum", "sum"),
                    num_sched=8,
                    dtype=torch.bfloat16,
                    src_dtype=torch.bfloat16,
                ),
                "fp64": dict(
                    rtypes=("sum", "sum"),
                    num_sched=8,
                    dtype=torch.float64,
                    src_dtype=torch.float64,
                ),
                "int64": dict(
                    rtypes=("sum", "sum"),
                    num_sched=8,
                    dtype=torch.int64,
                    src_dtype=torch.int64,
                ),
                "bool": dict(
                    rtypes=("sum", "sum"),
                    num_sched=8,
                    dtype=torch.bool,
                    src_dtype=torch.bool,
                ),
                "dtype_src_mismatch": dict(
                    rtypes=("sum", "sum"),
                    num_sched=8,
                    dtype=torch.float32,
                    src_dtype=torch.float16,
                ),
                "src_mismatch": dict(
                    rtypes=("sum", "sum"),
                    num_sched=8,
                    dtype=torch.float16,
                    src_dtype=torch.float32,
                ),
                "dtype_none": dict(
                    rtypes=("sum", "sum"),
                    num_sched=8,
                    dtype=None,
                    src_dtype=torch.float32,
                ),
                "src_dtype_none": dict(
                    rtypes=("sum", "sum"),
                    num_sched=8,
                    dtype=torch.float32,
                    src_dtype=None,
                ),
                "single_node_single_sched_sum": dict(
                    hint=ReductionHint.INNER,
                    r_sizes=(2, 8, 8),
                    rtypes=("sum",),
                    num_sched=1,
                    read_dtype=torch.float32,
                ),
                "cooperative": dict(
                    rtypes=("sum", "sum"), num_sched=8, cooperative=True, read_dtype=torch.float32
                ),
                "mix_order": dict(
                    rtypes=("sum", "sum"), num_sched=8, mix_order=True, read_dtype=torch.float32
                ),
                "multi_r_numels": dict(
                    rtypes=("sum", "sum"), num_sched=8, r_numels=(64, 128), read_dtype=torch.float32
                ),
                "x_singleton": dict(rtypes=("sum", "sum"), num_sched=8, xnumel=1, read_dtype=torch.float32),
                "x_zero": dict(rtypes=("sum", "sum"), num_sched=8, xnumel=0, read_dtype=torch.float32),
                "x_bool": dict(rtypes=("sum", "sum"), num_sched=8, xnumel=True, read_dtype=torch.float32),
                "x_bool_false": dict(
                    rtypes=("sum", "sum"), num_sched=8, xnumel=False, read_dtype=torch.float32
                ),
                "x_absent": dict(
                    rtypes=("sum", "sum"), num_sched=8, include_numel=False, read_dtype=torch.float32
                ),
                "x_none": dict(rtypes=("sum", "sum"), num_sched=8, xnumel=None, read_dtype=torch.float32),
                "x_string": dict(
                    rtypes=("sum", "sum"), num_sched=8, xnumel="2", read_dtype=torch.float32
                ),
                "x_float": dict(
                    rtypes=("sum", "sum"), num_sched=8, xnumel=2.5, read_dtype=torch.float32
                ),
                "x_negative": dict(
                    rtypes=("sum", "sum"), num_sched=8, xnumel=-2, read_dtype=torch.float32
                ),
                "rnumel_zero": dict(rtypes=("sum", "sum"), num_sched=8, rnumel=0, read_dtype=torch.float32),
                "rnumel_negative": dict(
                    rtypes=("sum", "sum"), num_sched=8, rnumel=-1, read_dtype=torch.float32
                ),
                "rnumel_4096": dict(
                    rtypes=("sum", "sum"), num_sched=8, rnumel=4096, read_dtype=torch.float32
                ),
                "rnumel_bool": dict(
                    rtypes=("sum", "sum"), num_sched=8, rnumel=True, read_dtype=torch.float32
                ),
                "rnumel_absent": dict(
                    rtypes=("sum", "sum"), num_sched=8, include_rnumel=False, read_dtype=torch.float32
                ),
                "rnumel_none": dict(
                    rtypes=("sum", "sum"), num_sched=8, rnumel=None, read_dtype=torch.float32
                ),
                "rnumel_string": dict(
                    rtypes=("sum", "sum"), num_sched=8, rnumel="128", read_dtype=torch.float32
                ),
                "rnumel_float": dict(
                    rtypes=("sum", "sum"), num_sched=8, rnumel=128.0, read_dtype=torch.float32
                ),
            }
            import sympy

            negatives["x_symbolic"] = dict(
                rtypes=("sum", "sum"), num_sched=8, xnumel=sympy.Symbol("s0"), read_dtype=torch.float32
            )
            negatives["r_symbolic"] = dict(
                rtypes=("sum", "sum"), num_sched=8, rnumel=sympy.Symbol("r0"), read_dtype=torch.float32
            )
            for label, kw in negatives.items():
                with self.subTest(negative=label):
                    self.assertFalse(
                        _call_persistent_gate(kw, mk=1, is_a5=False),
                        f"expected A2 rejection for {label}",
                    )

            base_kw = positive["two_sum_multi_axis_default"]
            self.assertFalse(
                _call_persistent_gate(
                    base_kw, mk=1, is_a5=False, layout_fact=None
                ),
                "layout-proof failure must reject A2",
            )
            self.assertFalse(
                _call_persistent_gate(
                    base_kw, mk=1, is_a5=False, batch_invariant=True
                ),
                "batch-invariant must reject A2",
            )
            for bad_soc in (
                None,
                -1,
                True,
                False,
                100,
                200,
                220,
                221,
                222,
                223,
                225,
                240,
                250,
                260,
            ):
                with self.subTest(bad_soc=bad_soc):
                    self.assertFalse(
                        _call_persistent_gate(
                            base_kw, mk=1, is_a5=False, soc=bad_soc
                        ),
                        f"expected fail-closed A2 gate for soc={bad_soc!r}",
                    )
            self.assertFalse(
                _call_persistent_gate(
                    base_kw, mk=1, is_a5=False, soc_error=True
                ),
                "soc probe failure must reject A2",
            )

            # Verified 910B4 UB budget boundary: 8192*4*5=163840 <= 192 KiB,
            # 10240*4*5=204800 > 192 KiB.
            ub_ok = dict(
                hint=ReductionHint.DEFAULT,
                rnumel=8192,
                rtypes=("sum", "sum"),
                num_sched=4,
                r_sizes=(2, 8, 512),
                read_dtype=torch.float32,
            )
            ub_over = dict(ub_ok, rnumel=10240, r_sizes=(2, 8, 640))
            self.assertTrue(
                _call_persistent_gate(
                    ub_ok, mk=1, is_a5=False, max_r=16384
                )
            )
            self.assertFalse(
                _call_persistent_gate(
                    ub_over, mk=1, is_a5=False, max_r=16384
                )
            )

        def test_a5_gate_preserved(self):
            from torch._inductor.runtime.hints import ReductionHint

            # A5 explicit-MK single-axis INNER paths stay admitted.
            self.assertTrue(
                _call_persistent_gate(
                    dict(
                        hint=ReductionHint.INNER,
                        r_sizes=(128,),
                        rtypes=("sum",),
                        num_sched=1,
                    ),
                    mk=1,
                    is_a5=True,
                )
            )
            self.assertTrue(
                _call_persistent_gate(
                    dict(
                        hint=ReductionHint.INNER,
                        r_sizes=(128,),
                        rtypes=("online_softmax_reduce",),
                        num_sched=1,
                    ),
                    mk=1,
                    is_a5=True,
                )
            )
            # A5 explicit-MK preserves the legacy absent-numel fallback
            # (getattr default sympy.Integer(2)); A2 must reject it above.
            self.assertTrue(
                _call_persistent_gate(
                    dict(
                        hint=ReductionHint.INNER,
                        r_sizes=(128,),
                        rtypes=("sum",),
                        num_sched=1,
                        include_numel=False,
                    ),
                    mk=1,
                    is_a5=True,
                )
            )
            # A5 explicit-MK single-node gate rejects multi-axis INNER sums.
            self.assertFalse(
                _call_persistent_gate(
                    dict(
                        hint=ReductionHint.INNER,
                        r_sizes=(2, 8, 8),
                        rtypes=("sum",),
                        num_sched=1,
                    ),
                    mk=1,
                    is_a5=True,
                )
            )
            # A5 explicit-MK keeps the DEFAULT multi-rnode all-sum rule.
            self.assertTrue(
                _call_persistent_gate(
                    dict(
                        hint=ReductionHint.DEFAULT,
                        r_sizes=(128,),
                        rtypes=("sum", "sum"),
                        num_sched=2,
                    ),
                    mk=1,
                    is_a5=True,
                )
            )
            self.assertFalse(
                _call_persistent_gate(
                    dict(
                        hint=ReductionHint.DEFAULT,
                        r_sizes=(128,),
                        rtypes=("sum",),
                        num_sched=2,
                    ),
                    mk=1,
                    is_a5=True,
                )
            )
            # A5 default MK0 paths stay admitted/rejected as before.
            self.assertTrue(
                _call_persistent_gate(
                    dict(
                        hint=ReductionHint.INNER,
                        r_sizes=(128,),
                        rtypes=("welford_reduce",),
                        num_sched=2,
                    ),
                    mk=0,
                    is_a5=True,
                )
            )
            self.assertFalse(
                _call_persistent_gate(
                    dict(
                        hint=ReductionHint.INNER,
                        r_sizes=(2, 8, 8),
                        rtypes=("welford_reduce",),
                        num_sched=2,
                    ),
                    mk=0,
                    is_a5=True,
                )
            )

        def _assert_bn_arm(self, variant, mk, expected_pick=None):
            torch.manual_seed(9)
            init_bn = nn.BatchNorm2d(3).to("npu").train()
            with torch.no_grad():
                init_bn.weight.uniform_(0.5, 1.5)
                init_bn.bias.uniform_(-0.5, 0.5)
                init_bn.running_mean.uniform_(-0.5, 0.5)
                init_bn.running_var.uniform_(0.5, 1.5)
            x_base = torch.randn(2, 3, 8, 8, device="npu")
            g_base = torch.randn(2, 3, 8, 8, device="npu")

            ref_bn = copy.deepcopy(init_bn)
            x_ref = x_base.clone().requires_grad_(True)
            g_ref = g_base.clone()
            y_ref = ref_bn(x_ref)
            if variant == "sum":
                y_ref.sum().backward()
            else:
                y_ref.backward(g_ref)

            run_bn = copy.deepcopy(init_bn)
            x_run = x_base.clone().requires_grad_(True)
            g_run = g_base.clone()
            if variant == "sum":
                def fn(t):
                    y = run_bn(t)
                    y.sum().backward()
                    return y

                args = (x_run,)
            else:
                def fn(t, grad_out):
                    y = run_bn(t)
                    y.backward(grad_out)
                    return y

                args = (x_run, g_run)

            out, code, created, picked = _compile_with_spies(
                fn, args, mk=mk, fullgraph=False
            )

            torch.testing.assert_close(out, y_ref)
            self.assertIsNotNone(x_run.grad)
            self.assertIsNotNone(run_bn.weight.grad)
            self.assertIsNotNone(run_bn.bias.grad)
            torch.testing.assert_close(x_run.grad, x_ref.grad)
            torch.testing.assert_close(run_bn.weight.grad, ref_bn.weight.grad)
            torch.testing.assert_close(run_bn.bias.grad, ref_bn.bias.grad)
            torch.testing.assert_close(run_bn.running_mean, ref_bn.running_mean)
            torch.testing.assert_close(run_bn.running_var, ref_bn.running_var)
            _assert_scalar_broadcast_rank_matches_dense(
                self, code, require_any=(variant == "sum")
            )

            kernels = _parse_decorated_kernels(code)
            mks = _parse_multi_kernels(code)
            clean = _strip_comment_lines(code)
            if mk == 0:
                self.assertEqual(mks, [])
                self.assertEqual(picked, [])
                self.assertNotIn("async_compile.multi_kernel", clean)
                self.assertNotIn("persistent_reduction(", clean)
                self.assertTrue(
                    all(k["decorator"] != "persistent_reduction"
                        for k in kernels.values())
                )
                self.assertTrue(created)
                for rec in created:
                    self.assertEqual(rec["n"], 1)
                    self.assertEqual(rec["members"], [(False, False, False)])
            else:
                self.assertGreaterEqual(len(mks), 2, f"expected BN pairs: {mks}")
                for mkdef in mks:
                    names = mkdef["kernels"]
                    self.assertEqual(len(names), 2, mkdef)
                    self.assertEqual(
                        {kernels[n]["decorator"] for n in names},
                        {"reduction", "persistent_reduction"},
                    )
                dual = [rec for rec in created if rec["n"] == 2]
                self.assertGreaterEqual(
                    len(dual), 2, f"expected dual-candidate choices: {created}"
                )
                for rec in dual:
                    self.assertEqual(
                        set(rec["members"]),
                        {(False, True, False), (True, True, True)},
                    )
                for rec in created:
                    if rec["n"] == 1:
                        self.assertEqual(
                            rec["members"], [(False, False, False)]
                        )
                self.assertGreaterEqual(len(picked), len(mks), picked)
                for pick, n_kernels in picked:
                    self.assertEqual(n_kernels, 2)
                    if expected_pick is None:
                        self.assertIn(pick, (0, 1))
                    else:
                        self.assertEqual(pick, expected_pick)
                run_calls = _run_calls(code)
                candidate_names = {
                    n for mkdef in mks for n in mkdef["kernels"]
                }
                self.assertFalse(set(run_calls) & candidate_names)
                for mkdef in mks:
                    self.assertIn(mkdef["var"], run_calls)
                wrapper = "\n".join(_parse_wrapper_call_bodies(code))
                self.assertNotIn("torch.ops.aten.", wrapper)

        def test_batchnorm_training_sum_backward_multikernel(self):
            for mk, expected_pick in ((2, 0), (3, 1), (1, None)):
                with self.subTest(mk=mk):
                    self._assert_bn_arm("sum", mk, expected_pick)
            with self.subTest(mk=0):
                self._assert_bn_arm("sum", 0)

        def test_batchnorm_training_weighted_gradout_multikernel(self):
            for mk, expected_pick in ((2, 0), (3, 1)):
                with self.subTest(mk=mk):
                    self._assert_bn_arm("weighted", mk, expected_pick)
            with self.subTest(mk=0):
                self._assert_bn_arm("weighted", 0)

        def test_multi_axis_persistent_shape_assert(self):
            from torch_npu._inductor.triton_experimental.codegen.triton import (
                NPUTritonKernel,
            )

            torch.manual_seed(11)
            x = torch.rand(2, 3, 16, 16, device="npu")
            checked = []
            original_codegen = NPUTritonKernel.codegen_kernel

            def codegen(kernel, *args, **kwargs):
                source = original_codegen(kernel, *args, **kwargs)
                if not kernel.persistent_reduction:
                    return source
                for tree in kernel.range_trees:
                    free = [
                        node for node in tree.nodes.values()
                        if node.name not in getattr(tree, "tree_node_mapping", {})
                        and node.name not in (getattr(tree, "_npu_scalar_odometer", ()) or ())
                    ]
                    if not tree.is_reduction or tree.is_loop or len(free) < 2:
                        continue
                    self.assertNotIn(tree.prefix, kernel._npu_rtree_promoted)
                    self.assertTrue(kernel._npu_assert_shapes, "missing persistent shape reconstruction")
                    self.assertTrue(any(
                        shape and f"{tree.prefix.upper()}BLOCK" in tuple(map(str, shape))
                        for shape in kernel._npu_assert_shapes.values()
                    ))
                    checked.append(tuple(node.name for node in free))
                return source

            def fn(t):
                return torch.var_mean(t, dim=(0, 2, 3), correction=0)

            expected = fn(x)
            with mock.patch.object(NPUTritonKernel, "codegen_kernel", codegen):
                out, code, created, picked = _compile_with_spies(
                    fn, (x,), mk=3, fullgraph=True,
                    extra_patch={
                        "test_configs.runtime_triton_shape_assert": True,
                        "test_configs.runtime_triton_dtype_assert": True,
                    },
                )
            for got, want in zip(out, expected):
                torch.testing.assert_close(got, want)
            self.assertTrue(any(rec["n"] == 2 for rec in created), created)
            self.assertTrue(picked)
            self.assertTrue(all(pick == 1 and n == 2 for pick, n in picked), picked)
            self.assertIn("tl.static_assert", code)
            self.assertTrue(checked, "expected a persistent tree with multiple free reduction nodes")

        def test_multi_axis_welford_pair(self):
            torch.manual_seed(11)
            x_base = torch.rand(2, 3, 16, 16, device="npu")

            def fn(t):
                return torch.var_mean(t, dim=(0, 2, 3), correction=0)

            ref = fn(x_base)
            for mk, expected_pick in ((0, None), (2, 0), (3, 1)):
                x = x_base.clone()
                with self.subTest(mk=mk):
                    out, code, created, picked = _compile_with_spies(
                        fn, (x,), mk=mk, fullgraph=True
                    )
                    for got, want in zip(out, ref):
                        torch.testing.assert_close(got, want)
                    kernels = _parse_decorated_kernels(code)
                    mks = _parse_multi_kernels(code)
                    if mk == 0:
                        self.assertEqual(mks, [])
                        self.assertEqual(picked, [])
                        self.assertTrue(
                            all(
                                k["decorator"] != "persistent_reduction"
                                for k in kernels.values()
                            )
                        )
                        for rec in created:
                            self.assertEqual(rec["n"], 1)
                            self.assertEqual(
                                rec["members"], [(False, False, False)]
                            )
                    else:
                        self.assertGreaterEqual(len(mks), 1, mks)
                        for mkdef in mks:
                            names = mkdef["kernels"]
                            self.assertEqual(len(names), 2, mkdef)
                            self.assertEqual(
                                {kernels[n]["decorator"] for n in names},
                                {"reduction", "persistent_reduction"},
                            )
                        dual = [rec for rec in created if rec["n"] == 2]
                        self.assertGreaterEqual(len(dual), 1, created)
                        for rec in dual:
                            self.assertEqual(
                                set(rec["members"]),
                                {(False, True, False), (True, True, True)},
                            )
                        self.assertGreaterEqual(len(picked), len(mks), picked)
                        for pick, n_kernels in picked:
                            self.assertEqual(n_kernels, 2)
                            self.assertEqual(pick, expected_pick)
                        wrapper = "\n".join(_parse_wrapper_call_bodies(code))
                        self.assertNotIn("torch.ops.aten.", wrapper)

        def test_single_axis_sum_multikernel(self):
            torch.manual_seed(11)

            def fn(t):
                return (t * 3).sum(-1)

            cases = (
                (8, 3, 1),
                (128, 2, 0),
                (128, 3, 1),
                (255, 2, 0),
                (255, 3, 1),
                (256, 1, "bench"),
                (256, 0, None),
                (257, 1, None),
            )
            for width, mk, expected_pick in cases:
                x = torch.rand(128, width, device="npu")
                with self.subTest(width=width, mk=mk):
                    out, code, created, picked = _compile_with_spies(
                        fn, (x,), mk=mk, fullgraph=True
                    )
                    torch.testing.assert_close(out, fn(x))
                    mks = _parse_multi_kernels(code)
                    kernels = _parse_decorated_kernels(code)
                    if expected_pick is None:
                        self.assertEqual(mks, [])
                        self.assertEqual(picked, [])
                        self.assertTrue(created)
                        self.assertTrue(all(rec["n"] == 1 for rec in created))
                        continue
                    self.assertEqual(len(mks), 1, mks)
                    names = mks[0]["kernels"]
                    self.assertEqual(len(names), 2)
                    self.assertEqual(
                        {kernels[name]["decorator"] for name in names},
                        {"reduction", "persistent_reduction"},
                    )
                    dual = [rec for rec in created if rec["n"] == 2]
                    self.assertEqual(len(dual), 1, created)
                    self.assertEqual(
                        set(dual[0]["members"]),
                        {(False, True, False), (True, True, True)},
                    )
                    if expected_pick == "bench":
                        self.assertEqual(len(picked), 1, picked)
                        self.assertIn(picked[0][0], (0, 1))
                        self.assertEqual(picked[0][1], 2)
                    else:
                        self.assertEqual(picked, [(expected_pick, 2)])

            # Fused cast from non-FP32 input buffer into FP32 sum must stay
            # closed on A2.
            x_fp16 = torch.rand(128, 128, device="npu", dtype=torch.float16)
            with self.subTest(fused_cast_input="fp16"):
                out, code, created, picked = _compile_with_spies(
                    lambda t: t.to(torch.float32).sum(-1),
                    (x_fp16,),
                    mk=1,
                    fullgraph=True,
                )
                torch.testing.assert_close(
                    out, x_fp16.to(torch.float32).sum(-1)
                )
                self.assertEqual(_parse_multi_kernels(code), [])
                self.assertEqual(picked, [])
                self.assertTrue(created)
                self.assertTrue(all(rec["n"] == 1 for rec in created))

            # Fused epilogue cast from FP32 sum to non-FP32 output buffer must
            # stay closed on A2 via the IR write-buffer FP32 proof.
            x_fp32 = torch.rand(128, 128, device="npu", dtype=torch.float32)
            with self.subTest(fused_cast_output="fp16"):
                out, code, created, picked = _compile_with_spies(
                    lambda t: (t * 3).sum(-1).to(torch.float16),
                    (x_fp32,),
                    mk=1,
                    fullgraph=True,
                )
                self.assertEqual(out.dtype, torch.float16)
                torch.testing.assert_close(
                    out, (x_fp32 * 3).sum(-1).to(torch.float16)
                )
                kernels = _parse_decorated_kernels(code)
                self.assertEqual(len(kernels), 1, kernels)
                self.assertEqual(
                    {k["decorator"] for k in kernels.values()},
                    {"reduction"},
                )
                self.assertEqual(_parse_multi_kernels(code), [])
                self.assertEqual(picked, [])
                self.assertTrue(created)
                self.assertTrue(all(rec["n"] == 1 for rec in created))
                self.assertTrue(
                    all(
                        not member[0]
                        for rec in created
                        for member in rec["members"]
                    ),
                    created,
                )

        def test_negative_routes_no_persistent_pair(self):
            def crossed(t):
                # 3D (3, 8, 8) exercises the same transposed multi-axis sum
                # flat-layout rejection without hitting the separate 4D
                # crossed-load reduction compiler bug in triton-ascend.
                return (t * t.transpose(-1, -2)).sum((1, 2))

            def two_sum(t):
                return t.sum((0, 2, 3)), t.square().sum((0, 2, 3))

            def global_sum(t):
                return t.sum()

            def amax(t):
                return t.amax((0, 2, 3))

            def bool_epilogue_multi_axis(t):
                return t.sum((0, 2)) > 0.0

            def fp16_prologue_multi_axis(t):
                return t.to(torch.float32).sum((0, 2)) + 1.0

            cases = (
                ("crossed_multi_axis_sum", crossed, (3, 8, 8), None, torch.float32),
                ("dynamic_outer_two_sum", two_sum, (2, 3, 8, 8), [0], torch.float32),
                ("singleton_x_global_sum", global_sum, (2, 3, 8, 8), None, torch.float32),
                ("non_target_amax", amax, (2, 3, 8, 8), None, torch.float32),
                ("wrong_dtype_two_sum", two_sum, (2, 3, 8, 8), None, torch.float16),
                ("multi_axis_bool_epilogue", bool_epilogue_multi_axis, (2, 8, 8), None, torch.float32),
                ("multi_axis_fp16_prologue_epilogue", fp16_prologue_multi_axis, (2, 8, 8), None, torch.float16),
            )
            for label, fn, shape, mark_dims, dtype in cases:
                x = torch.rand(*shape, device="npu", dtype=dtype)
                ref = fn(x)
                with self.subTest(label=label):
                    out, code, created, picked = _compile_with_spies(
                        fn,
                        (x,),
                        mk=1,
                        fullgraph=True,
                        mark_dims=mark_dims,
                    )
                    self.assertEqual(_parse_multi_kernels(code), [])
                    clean = _strip_comment_lines(code)
                    self.assertNotIn("persistent_reduction(", clean)
                    kernels = _parse_decorated_kernels(code)
                    self.assertTrue(
                        all(k["decorator"] != "persistent_reduction"
                            for k in kernels.values())
                    )
                    self.assertTrue(created)
                    self.assertTrue(all(rec["n"] == 1 for rec in created))
                    self.assertEqual(picked, [])
                    if isinstance(ref, tuple):
                        for got, want in zip(out, ref):
                            torch.testing.assert_close(got, want)
                    else:
                        torch.testing.assert_close(out, ref)

        def test_a2_softmax_route_unchanged(self):
            x = torch.rand(2, 1024, device="npu")
            ref = torch.softmax(x, -1)
            # Default MK0 routing stays on raw aclnn softmax; explicit-MK
            # A2 online softmax admission is covered in
            # test_multi_kernel_softmax_persistent.py.
            out, code, created, picked = _compile_with_spies(
                lambda t: torch.softmax(t, -1),
                (x,),
                mk=0,
                fullgraph=True,
            )
            clean = _strip_comment_lines(code)
            self.assertEqual(_parse_decorated_kernels(code), {})
            self.assertEqual(_parse_multi_kernels(code), [])
            self.assertEqual(created, [])
            self.assertEqual(picked, [])
            self.assertEqual(_run_calls(code), [])
            self.assertIn("torch.ops.aten._softmax.default", clean)
            self.assertNotIn("async_compile.multi_kernel", clean)
            torch.testing.assert_close(out, ref)

    return _IsolatedCases


def _run_isolated_case(case_name):
    cases = _isolated_cases()
    suite = unittest.TestSuite([cases(case_name)])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        return 0
    if result.errors:
        return 2
    return 1


def _assert_isolated_case(testcase, case_name, timeout):
    command = [
        sys.executable,
        os.path.abspath(__file__),
        "--isolated-case",
        case_name,
    ]
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        testcase.fail(
            f"isolated case {case_name} timed out after {timeout}s\n"
            f"command: {command}\noutput:\n{output}"
        )
    details = (
        f"isolated case {case_name} exited with {completed.returncode}\n"
        f"command: {command}\n"
        f"output:\n{completed.stdout}"
    )
    if completed.returncode == 1:
        testcase.fail(details)
    if completed.returncode != 0:
        raise RuntimeError(details)


class TestA2PersistentCapabilityAndGate(unittest.TestCase):
    def test_persistent_layout_consumer_and_choices_signature(self):
        _assert_isolated_case(
            self, "test_persistent_layout_consumer_and_choices_signature", timeout=300
        )

    def test_capability_contract(self):
        _assert_isolated_case(self, "test_capability_contract", timeout=300)

    def test_a2_gate_contract(self):
        _assert_isolated_case(self, "test_a2_gate_contract", timeout=300)

    def test_a5_gate_preserved(self):
        _assert_isolated_case(self, "test_a5_gate_preserved", timeout=300)


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
class TestA2BatchNormMultiKernelNpu(unittest.TestCase):
    def setUp(self):
        # These integration tests assert the actual Ascend910B4 code paths.
        if torch_npu._C._npu_get_soc_version() != 224:
            self.skipTest("requires Ascend910B4")

    def test_batchnorm_training_sum_backward_multikernel(self):
        _assert_isolated_case(
            self,
            "test_batchnorm_training_sum_backward_multikernel",
            timeout=1200,
        )

    def test_batchnorm_training_weighted_gradout_multikernel(self):
        _assert_isolated_case(
            self,
            "test_batchnorm_training_weighted_gradout_multikernel",
            timeout=1200,
        )

    def test_multi_axis_persistent_shape_assert(self):
        _assert_isolated_case(
            self, "test_multi_axis_persistent_shape_assert", timeout=900
        )

    def test_multi_axis_welford_pair(self):
        _assert_isolated_case(
            self,
            "test_multi_axis_welford_pair",
            timeout=900,
        )

    def test_single_axis_sum_multikernel(self):
        # A2 fullgraph compile of the 10 subcases (9 previously measured ~658s
        # plus the fused fp16-output negative subcase) on Ascend910B4; keep
        # headroom for slower CI runners.
        _assert_isolated_case(
            self, "test_single_axis_sum_multikernel", timeout=1200
        )

    def test_negative_routes_no_persistent_pair(self):
        _assert_isolated_case(
            self,
            "test_negative_routes_no_persistent_pair",
            timeout=1200,
        )

    def test_a2_softmax_route_unchanged(self):
        _assert_isolated_case(
            self,
            "test_a2_softmax_route_unchanged",
            timeout=600,
        )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--isolated-case":
        raise SystemExit(_run_isolated_case(sys.argv[2]))
    unittest.main()
