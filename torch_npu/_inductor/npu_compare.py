import importlib
import logging
import os
import sys
from collections import defaultdict
from typing import Any, Iterable, Mapping

import torch
from torch._inductor.compile_fx import clone_preserve_strides


log = logging.getLogger(__name__)

_call_counter: dict = defaultdict(int)


def clone_for_accuracy(arg):
    if not isinstance(arg, torch.Tensor):
        return arg
    cloned = clone_preserve_strides(arg)
    return cloned.float() if cloned.dtype == torch.bfloat16 else cloned


def compare_outputs(
    actual_outputs: Iterable[Any],
    expected_outputs: Iterable[Any],
    kernel_name: str,
    tolerances: Mapping[Any, Mapping[str, float]],
    dump_path: str = "",
):
    failed_indices = []
    for idx, (actual, expected) in enumerate(zip(actual_outputs, expected_outputs)):
        if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
            continue
        if actual.dtype != expected.dtype:
            expected = expected.to(actual.dtype)

        tol = tolerances.get(actual.dtype, tolerances["default"])
        rtol, atol = tol["rtol"], tol["atol"]
        matches = torch.isclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
        if not matches.all():
            _report_mismatch(idx, actual, expected, matches, rtol, atol, kernel_name, dump_path=dump_path)
            failed_indices.append(idx)
        del matches

    return not failed_indices


def _report_mismatch(idx, actual, expected, matches, rtol, atol, kernel_name, dump_path=""):
    try:
        abs_diff = torch.abs(actual - expected)
    except RuntimeError:
        abs_diff = torch.abs(actual.to(torch.float32) - expected.to(torch.float32))
    expected_abs = torch.abs(expected)
    if not expected_abs.is_floating_point() and not expected_abs.is_complex():
        expected_abs = expected_abs.to(torch.float32)
    rel_diff = abs_diff / torch.clamp(expected_abs, min=1e-20)
    rel_diff.masked_fill_(matches, 0)
    number_of_elements = matches.numel()
    total_mismatches = number_of_elements - int(torch.sum(matches))
    mismatch_mask = ~matches
    mismatch_indices = torch.nonzero(mismatch_mask.flatten())[:5].reshape(-1)
    sample_info = ""
    if mismatch_indices.numel() > 0:
        idx_flat = mismatch_indices[:3].tolist()
        idx_unflat = [list(torch.unravel_index(torch.tensor(i), actual.shape)) for i in idx_flat]
        samples = "; ".join(
            f"pos{idx_unflat[j]}: actual={actual.flatten()[i].item():.6e}, expected={expected.flatten()[i].item():.6e}"
            for j, i in enumerate(idx_flat)
        )
        sample_info = f", Sample values: [{samples}]"
    msg = (
        "CHECK ACCURACY FAILED! "
        f"Kernel: {kernel_name}, Output idx: {idx}, "
        f"actual_shape={list(actual.shape)}, actual_dtype={actual.dtype}, "
        f"expected_shape={list(expected.shape)}, expected_dtype={expected.dtype}, "
        f"Mismatched: {total_mismatches}/{number_of_elements} "
        f"({total_mismatches / number_of_elements:.1%}), "
        f"Greatest Rel Diff: {rel_diff.max().item()}, "
        f"Greatest Abs Diff: {abs_diff.max().item()}, "
        f"rtol: {rtol}, atol: {atol}{sample_info}"
    )
    if dump_path:
        msg += f", dump_path: {dump_path}"
    print(msg, flush=True)
    del abs_diff, rel_diff


def _resolve_symbolic_layout(elem, fx_args, pre):
    """Evaluate a serialized layout expression without eval.

    Grammar: int | ["sym", input_pos] | ["bdim", base_dim] |
    ["add"|"mul", e...] | ["pow", base, exp].
    """
    if isinstance(elem, int) and not isinstance(elem, bool):
        return elem
    if not isinstance(elem, (list, tuple)) or not elem:
        return None
    op = elem[0]
    if op == "sym":
        if len(elem) != 2:
            return None
        val = fx_args[elem[1]]
        return int(val) if isinstance(val, int) and not isinstance(val, bool) else None
    if op == "bdim":
        if len(elem) != 2:
            return None
        d = elem[1]
        if not isinstance(d, int) or d < 0 or d >= pre.dim():
            return None
        return int(pre.shape[d])
    vals = []
    for sub in elem[1:]:
        val = _resolve_symbolic_layout(sub, fx_args, pre)
        if val is None:
            return None
        vals.append(val)
    if op == "add":
        return sum(vals)
    if op == "mul":
        out = 1
        for val in vals:
            out *= val
        return out
    if op == "pow":
        if len(vals) != 2 or vals[1] < 0:
            return None
        return vals[0] ** vals[1]
    return None


def _rebuild_symbolic_layouts(fx_args, fx_inputs, symbolic_layouts, num_inputs):
    """Rebuild input views whose compile-time layout is symbolic.

    Dynamic shapes put SymInt expressions into a view placeholder's
    size/stride; reshape(-1) cannot express more than one unknown dim and
    symbolic strides have no concrete as_strided form.  Each expression is
    resolved against the already-resolved scalar inputs (call_args_mapping
    entries / scalar recipes) and the view is rebuilt from the runtime base
    buffer.  Unresolvable or unsafe layouts are left untouched.
    """
    for ind, layout in symbolic_layouts.items():
        if not isinstance(ind, int) or ind < 0 or ind >= num_inputs:
            continue
        if ind >= len(fx_args):
            continue
        pre = fx_args[ind]
        if not isinstance(pre, torch.Tensor):
            continue
        size = []
        stride = []
        ok = True
        for elem in layout.get("size", ()):
            val = _resolve_symbolic_layout(elem, fx_args, pre)
            if val is None:
                ok = False
                break
            size.append(val)
        if not ok:
            continue
        for elem in layout.get("stride", ()):
            val = _resolve_symbolic_layout(elem, fx_args, pre)
            if val is None:
                ok = False
                break
            stride.append(val)
        if not ok or not size or len(size) != len(stride):
            continue
        offset = layout.get("offset", 0)
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            continue
        if any(d < 0 for d in size) or any(s < 0 for s in stride):
            continue
        if tuple(pre.shape) == tuple(size) and tuple(pre.stride()) == tuple(stride):
            continue
        _numel = 1
        for d in size:
            _numel *= d
        # A contiguous view is exactly a logical reshape of the base: use
        # reshape, which does not depend on the base's physical strides.
        if offset == 0 and _numel == pre.numel():
            _contiguous = True
            _acc = 1
            for d, s in zip(reversed(size), reversed(stride)):
                if s != _acc:
                    _contiguous = False
                    break
                _acc *= d
            if _contiguous:
                if tuple(pre.shape) != tuple(size):
                    fx_inputs[ind] = pre.reshape(size)
                continue
        # Non-contiguous / offset views: rebuild only the base-storage case
        # (rank mismatch).  A same-rank layout difference keeps the previous
        # behavior instead of reinterpreting the argument.
        if pre.dim() == len(size):
            continue
        max_offset = 0
        for d, s in zip(size, stride):
            max_offset += (d - 1) * s
        if offset + max_offset >= pre.numel():
            continue
        try:
            rebuilt = torch.as_strided(pre, size, stride, offset)
        except Exception:
            continue
        fx_inputs[ind] = rebuilt


def get_triton_fx_graph_call(inductor_meta, auto_fallback=False):
    kernel_name = inductor_meta.get("kernel_name", "triton_")
    traced_graph_hash = inductor_meta.get("traced_graph_hash")
    if not traced_graph_hash:
        return None, None, None, None
    dump_dir = inductor_meta.get("traced_graph_dir", "")
    dump_path = os.path.join(dump_dir, traced_graph_hash)
    if dump_dir == "" or not os.path.exists(dump_path):
        return None, None, None, None
    sys.path.append(dump_path)
    fx_module = importlib.import_module(traced_graph_hash)
    sys.path.remove(dump_path)

    model = fx_module.model
    num_inputs = fx_module.num_inputs
    num_outputs = fx_module.num_outputs
    non_contiguous_indices = fx_module.non_contiguous_indices
    mismatch_indices_shapes = fx_module.mismatch_indices_shapes
    mismatch_indices_strides = getattr(fx_module, "mismatch_indices_strides", {})
    mismatch_indices_offsets = getattr(fx_module, "mismatch_indices_offsets", {})
    symbolic_layouts = getattr(fx_module, "symbolic_layouts", {})

    def fx_graph_call(*fx_args):
        fx_inputs = [fx_args[idx].contiguous() if idx in non_contiguous_indices['inputs'] else
                     fx_args[idx] for idx in range(num_inputs)]
        if symbolic_layouts:
            _rebuild_symbolic_layouts(fx_args, fx_inputs, symbolic_layouts, num_inputs)
        if len(mismatch_indices_shapes):
            for ind, shape in mismatch_indices_shapes.items():
                if ind >= num_inputs:
                    break
                if symbolic_layouts and ind in symbolic_layouts:
                    continue
                # Rebuild from the pre-contiguous clone (runtime strides kept).
                _pre = fx_args[ind]
                _strides = mismatch_indices_strides.get(ind) if mismatch_indices_strides else None
                _offset = (mismatch_indices_offsets.get(ind)
                           if mismatch_indices_offsets else None)
                _rebuilt = None
                if _strides is not None and len(_strides) == len(shape):
                    try:
                        _shape_numel = 1
                        for _d in shape:
                            _shape_numel *= int(_d)
                        _max_offset = 0
                        for _d, _s in zip(shape, _strides):
                            _max_offset += (int(_d) - 1) * int(_s)
                        _dims_ok = (all(int(_d) >= 0 for _d in shape)
                                    and all(int(_s) >= 0 for _s in _strides))
                        _is_view = (tuple(_pre.shape) == tuple(int(_d) for _d in shape)
                                    and tuple(_pre.stride()) == tuple(int(_s) for _s in _strides))
                        if _dims_ok and not _is_view:
                            if _offset is not None and _offset >= 0:
                                if _offset + _max_offset < _pre.numel():
                                    _rebuilt = torch.as_strided(_pre, shape, _strides, _offset)
                            elif (ind not in non_contiguous_indices['inputs']
                                    and _shape_numel == _pre.numel()
                                    and _max_offset < _pre.numel()):
                                _rebuilt = torch.as_strided(_pre, shape, _strides)
                    except Exception:
                        _rebuilt = None
                if _rebuilt is None:
                    _rebuilt = fx_inputs[ind].reshape(shape)
                fx_inputs[ind] = _rebuilt
        model_outputs = model.forward(*fx_inputs)
        for idx, (out1, out2) in enumerate(zip(model_outputs, fx_args[num_inputs:(num_inputs + num_outputs)])):
            out1 = out1.reshape(out2.shape)
            if idx in non_contiguous_indices['outputs']:
                out2.copy_(out1)
            else:
                out2.data = out1.data

    def fallback_call(*args):
        fx_args = [args[idx] for idx in fx_module.call_args_mapping]
        return fx_graph_call(*fx_args)

    if auto_fallback:
        return fallback_call, kernel_name, None, None
    return fx_graph_call, kernel_name, dump_path, fx_module


def check_accuracy_triton(*args, launcher, grid, stream, inductor_meta, **kwargs):
    import torch_npu._inductor.config as npu_config
    try:
        fx_graph_call, kernel_name, dump_path, fx_module = get_triton_fx_graph_call(inductor_meta)
    except Exception as e:
        # A dump file that cannot even be imported (e.g. a malformed
        # serialized recipe) must degrade to a warning, not break the
        # forward — same convention as every other failure path here.
        log.warning("kernel=%s: could not import dumped fx module, comparison skipped: %s",
                    inductor_meta.get("kernel_name", "triton_"), repr(e))
        return None
    if not fx_graph_call:
        return None
    call_outputs_indices = fx_module.call_args_mapping[fx_module.num_inputs:]

    _call_counter[kernel_name] += 1
    invocation = _call_counter[kernel_name]
    scalar_resolved_from = getattr(fx_module, "scalar_resolved_from", {})
    embedded_constants = getattr(fx_module, "embedded_constants", {})
    template_input_layouts = getattr(fx_module, "template_input_layouts", [])

    # Record resolved recipes for FAIL diagnostics.
    _recipe_used = bool(scalar_resolved_from)
    _recipe_resolved = {}
    try:
        fx_args = []
        for pos, idx in enumerate(fx_module.call_args_mapping):
            if idx == -1:
                # SymInt scalar: resolve from the compile-time recipe; a
                # product recipe multiplies the runtime dims, a single-dim
                # recipe uses one dim.
                _recipe = scalar_resolved_from[pos]
                if isinstance(_recipe, (list, tuple)) and _recipe and isinstance(_recipe[0], (list, tuple)):
                    _resolved = 1
                    for _kidx, _d in _recipe:
                        _resolved *= int(args[_kidx].shape[_d])
                else:
                    _kidx, _d = _recipe
                    _resolved = int(args[_kidx].shape[_d])
                _recipe_resolved[pos] = (_recipe, _resolved)
                fx_args.append(_resolved)
                continue
            if idx == -2:
                # Embedded-constant input: the value was embedded into the dump file
                # at compile time (embedded_constants); the input has no runtime
                # kernel argument (baked into the source), so build it from the
                # embedded value for the FX recompute — this is what lets kernels
                # containing constants be fully compared.
                meta = embedded_constants[pos]
                const = torch.tensor(meta["value"], dtype=getattr(torch, meta["dtype"])).npu()
                fx_args.append(const.float() if const.dtype == torch.bfloat16 else const)
                continue
            arg = args[idx]
            if isinstance(arg, int):
                fx_args.append(arg)
                continue

            if not isinstance(arg, torch.Tensor):
                arg = torch.tensor(arg).npu()
            fx_arg = clone_preserve_strides(arg).float() if arg.dtype == torch.bfloat16 else clone_preserve_strides(
                arg)
            if template_input_layouts and pos < len(template_input_layouts) and template_input_layouts[pos]:
                # Template input layout recipe: the kernel argument is the base
                # storage of a view/expand (e.g. the broadcast bmm's 2D weight
                # mat2, a transposed mat1); rebuild the view the kernel actually
                # reads via as_strided from the IR-recorded (size, stride) before
                # the FX recompute. When the runtime argument already carries
                # the recorded shape (a wrapper-materialized view buffer), its
                # clone holds the view's data from offset 0 — keep the
                # offset-free as_strided; only the shape-mismatch (base-storage)
                # case honors the recorded offset.
                lay = template_input_layouts[pos]
                if tuple(arg.shape) == tuple(lay["size"]):
                    fx_arg = torch.as_strided(fx_arg, lay["size"], lay["stride"])
                else:
                    fx_arg = torch.as_strided(fx_arg, lay["size"], lay["stride"],
                                              lay.get("offset", 0))
            fx_args.append(fx_arg)

        input_indices = fx_module.call_args_mapping[:fx_module.num_inputs]
        input_shapes = {f"args[{i}]": list(args[i].shape) if isinstance(args[i], torch.Tensor) else type(args[i]).__name__
                        for i in input_indices if i >= 0}
        output_indices = call_outputs_indices
        output_shapes = {f"args[{i}]": list(args[i].shape) if isinstance(args[i], torch.Tensor) else type(args[i]).__name__
                         for i in output_indices}
        log.debug("kernel=%s invocation=#%s inputs=%s outputs=%s",
                  kernel_name, invocation, input_shapes, output_shapes)
        _input_snapshot = {}
        for idx in fx_module.call_args_mapping[:fx_module.num_inputs]:
            if idx < 0:
                # Negative sentinels (-1 scalar recipe / -2 embedded constant) map
                # to no runtime argument; skip the snapshot.
                continue
            if isinstance(args[idx], torch.Tensor):
                _input_snapshot[idx] = args[idx].cpu()

        fx_graph_call(*fx_args)
    except Exception as e:
        # Recipe/dump inconsistencies (missing metadata key, as_strided
        # extent overflow, reshape mismatch...) must degrade to a warning
        # with the kernel still running normally, never break the user's
        # forward. Returning None makes run() launch the kernel as usual.
        _fx_args = locals().get("fx_args", ())

        def _arg_desc(a):
            if isinstance(a, torch.Tensor):
                return tuple(a.shape)
            if isinstance(a, (int, float, bool)):
                return a
            return type(a).__name__

        try:
            _shapes = [_arg_desc(a) for a in _fx_args]
        except Exception:
            _shapes = "?"
        log.warning(
            "kernel=%s invocation=#%s: accuracy comparison skipped, fx recompute failed: %s; "
            "fx_args=%s symbolic_layouts=%s mismatch_shapes=%s scalar_recipes=%s",
            kernel_name, invocation, repr(e), _shapes,
            getattr(fx_module, "symbolic_layouts", {}),
            getattr(fx_module, "mismatch_indices_shapes", {}),
            getattr(fx_module, "scalar_resolved_from", {}))
        return None

    launcher(*args, **kwargs, stream=stream)

    # The NPU launcher is async: without a sync, compare_outputs could read
    # the output buffer before the kernel finished writing it (garbage reads
    # with chunked writes). Synchronize once so the comparison sees the
    # kernel's real result.
    torch.npu.synchronize()

    passed = compare_outputs(
        [args[i] for i in call_outputs_indices],
        fx_args[fx_module.num_inputs:],
        kernel_name=kernel_name,
        tolerances=npu_config.acc_comp_tol,
        dump_path=dump_path,
    )

    if not passed and dump_path:
        fail_path = os.path.join(dump_path, f'data_fail_{invocation}.pth')
        fail_args = list(args)
        for idx, cpu_tensor in _input_snapshot.items():
            fail_args[idx] = cpu_tensor
        torch.save(fail_args, fail_path)
        log.warning("kernel=%s invocation=#%s FAIL: saved input snapshot to data_fail_%s.pth",
                    kernel_name, invocation, invocation)

    if not passed and _recipe_used:
        kernel_int_values = [arg for arg in args if isinstance(arg, int)]
        for pos, (_recipe, val) in _recipe_resolved.items():
            # The recipe may be a single-dim tuple (kidx, d) or a product
            # list [(kidx, d), ...].
            if isinstance(_recipe, (list, tuple)) and _recipe and isinstance(_recipe[0], (list, tuple)):
                _src = "x".join("args[%s].shape[%s]" % (k, d) for k, d in _recipe)
            else:
                _src = "args[%s].shape[%s]" % _recipe
            if val in kernel_int_values:
                log.warning(
                    "kernel=%s FAIL: scalar pos=%s resolved=%s "
                    "(from %s), matches kernel int arg. "
                    "Likely a real kernel bug. dump_path=%s",
                    kernel_name, pos, val, _src, dump_path,
                )
            else:
                log.warning(
                    "kernel=%s FAIL: scalar pos=%s resolved=%s "
                    "(from %s), NOT found in kernel int args %s. "
                    "Likely a tool artifact (scalar resolution mismatch). dump_path=%s",
                    kernel_name, pos, val, _src, kernel_int_values, dump_path,
                )

    for arg in fx_args:
        del arg
    return True


def check_accuracy_mlir(*args, kernel_name, launchers, num_outputs, dynamic, **kwargs):
    from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir import config as anir_config
    launcher_fx = launchers[1]
    launcher = launchers[0]

    num_inputs = len(args) - num_outputs
    fx_outputs = [clone_for_accuracy(arg) for arg in args[num_inputs:]]
    fx_inputs = [clone_for_accuracy(arg) for arg in args[:num_inputs]]
    fx_args = fx_inputs + fx_outputs

    launcher_fx(*fx_args, **kwargs)

    if dynamic:
        args_new = ()
        for arg in args:
            if not torch.is_tensor(arg):
                args_new = args_new + (arg,)
                continue
            args_new = args_new + (arg, arg, 0) + arg.size() + arg.stride()
    else:
        args_new = args

    output = launcher(*args_new, **kwargs)
    result = compare_outputs(
        args[num_inputs:],
        fx_outputs,
        kernel_name=kernel_name,
        tolerances=anir_config.acc_comp_tol,
    )
    del fx_inputs
    return (output, result)


def _load_fx_model(acc_meta):
    """Load the traced FX GraphModule from disk for accuracy comparison."""
    if acc_meta.get('_fx_model') is not None:
        return acc_meta['_fx_model']
    dump_path = os.path.join(
        os.getenv("TORCHINDUCTOR_CACHE_DIR"),
        acc_meta['traced_graph_cache'],
        str(acc_meta['device_index']),
        acc_meta['traced_graph_hash'],
    )
    sys.path.insert(0, dump_path)
    try:
        module = importlib.import_module(acc_meta['traced_graph_hash'])
    finally:
        sys.path.remove(dump_path)
    Model = getattr(module, acc_meta['traced_graph_hash'])
    model = Model()
    acc_meta['_fx_model'] = model
    return model


def check_accuracy_dvm(kobj, acc_meta, kernel_name, args):
    """Run DVM kernel then compare outputs against FX graph reference."""
    from torch_npu._inductor import config as npu_config

    fx_model = _load_fx_model(acc_meta)

    num_outputs = acc_meta['num_outputs']
    num_inputs = len(args) - num_outputs

    fx_inputs = [clone_for_accuracy(arg) for arg in args[:num_inputs]]
    fx_outputs = fx_model.forward(*fx_inputs)
    if not isinstance(fx_outputs, (tuple, list)):
        fx_outputs = (fx_outputs,)

    kobj.run(*args)

    compare_outputs(
        args[num_inputs:],
        fx_outputs,
        kernel_name=kernel_name,
        tolerances=npu_config.acc_comp_tol,
    )
