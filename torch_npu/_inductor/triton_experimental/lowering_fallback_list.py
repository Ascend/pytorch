# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Triton-EX fallback policy; unlisted operators retain their lowering.

Packet entries block all overloads; concrete entries block only that overload.
Precision fallbacks apply only to full-width/complex inputs or dtype arguments.
"""

import torch

from . import device_props

aten = torch.ops.aten
prims = torch.ops.prims
npu = torch.ops.npu

EXPLICIT_FALLBACK_LIST = [
    # Group 1: no upstream lowering; decomposition removed so the native kernel runs.
    aten.reflection_pad2d.default,
    aten.reflection_pad2d_backward.default,
    aten.upsample_bilinear2d.default,
    aten.upsample_bilinear2d_backward.default,
    # upsample_nearest{1,3}d_backward: disable_implicit_decomposition pops the forward
    # nearest py_kernels, so the grad graph carries the bare backward op. nearest2d has
    # an upstream lowering; the 1d/3d variants do not -- fall back natively.
    aten.upsample_nearest1d_backward.default,
    aten.upsample_nearest3d_backward.default,
    # #4937: index_fill's compiled backward reaches aten._unique.default, which has no
    # upstream lowering and no decomposition -- the bulk pass walks `lowerings`, so it
    # cannot discover the op and a strict-mode compile raises MissingOperatorWithoutDecomp.
    # Register each overload explicitly (multi-output: values/indices/inverse), and keep
    # the _unique2 family lined up so a chain-exposed sibling needs no follow-up PR.
    aten._unique.default,
    aten._unique.out,
    aten._unique2.default,
    aten._unique2.out,
    # Group 2 (#4936): aten ops with neither an upstream lowering nor a
    # decomposition -- CUDA compiles them only through the implicit fallback.
    # The .default pair is what the grad-enabled opinfo graph hits; the .out
    # pair is registered for pre-dispatch/export graphs that spell the op in
    # out= form, matching how the default backend's list pairs its
    # grid_sampler_2d_backward entries.
    aten.grid_sampler_3d.default,
    aten.grid_sampler_3d.out,
    aten.grid_sampler_3d_backward.default,
    aten.grid_sampler_3d_backward.out,
    # histogram/histogramdd: upstream makes only the bin-count overloads
    # (histogram.bin_ct, _histogramdd_bin_edges, _histogramdd_from_bin_cts)
    # fallbacks; the bins-as-tensor overloads the opinfo samples use have
    # neither a lowering nor a decomposition. Both are therefore registered
    # here explicitly: removing them would break implicit_fallbacks=False
    # compilation with MissingOperatorWithoutDecomp.
    aten.histogram.bins_tensor,
    aten._histogramdd_from_bin_tensors.default,
    # pad(mode="replicate") on a 5D input: upstream decomposes the forward and
    # makes replication_pad1d/2d_backward fallbacks, but leaves the 3d backward
    # with neither.
    aten.replication_pad3d_backward.default,
    # Group 3: torch_npu-private op, a bare node in the gather-family backward graphs;
    # non-contiguous access -- triton codegen must not lower it, native fallback only.
    npu.npu_gather_backward.default,
    # #4935: dropout private ops with no TE lowering. The native_dropout
    # decomposition routes the forward through npu._npu_dropout (packed uint8 mask);
    # once it falls back, the autograd chain exposes npu.npu_dropout_backward. Both
    # consume an NPUGeneratorImpl; native fallback keeps the RNG order identical to
    # eager.
    npu._npu_dropout.default,
    npu.npu_dropout_backward.default,
    # Private backward ops that the autograd formula of a
    # decomposed/falling-back forward emits as bare nodes. Each needs a Meta
    # impl in op-plugin so AOTAutograd can trace it, but the bulk registration
    # pass walks the upstream `lowerings` table, which can never hold a
    # torch_npu-private op -- so each still has to be named here or a strict
    # compile raises MissingOperatorWithoutDecomp.
    # L1 and smooth_l1(beta=0) emit this private native backward op.
    # npu.l1_loss_backward already had a Meta impl in op-plugin before !6241;
    # the other 5 (npu_renorm_backward, stft_backward, fft_r2c_backward,
    # fft_c2r_backward, repeat_interleave_backward_tensor) get their Meta
    # registrations from op-plugin !6241; metadata regressions live in
    # test/test_custom_ops/test_private_backward_meta.py in that repository.
    npu.l1_loss_backward.default,
    npu.npu_renorm_backward.default,
    npu.stft_backward.default,
    npu.fft_r2c_backward.default,
    npu.fft_c2r_backward.default,
    npu.repeat_interleave_backward_tensor.default,
    # repeat_interleave's eager autograd formula produces this private backward op,
    # so no upstream lowering or decomposition can ever cover it.
    npu.repeat_interleave_backward_int.default,
    # Black-list sync (2026-11-17): ops that the default backend black-list
    # (`_inductor/lowering_fallback_list.py`) covers but whose upstream lowering
    # table has no entry -- the bulk fallback pass walks `lowerings`, so it
    # cannot discover them and strict-mode compilation raises
    # MissingOperatorWithoutDecomp. Torch's own decompositions never emit these
    # two primitives, but a graph that builds them directly does not compile in
    # strict mode without these entries.
    # The default list's `aten.bucketize.Scalar_out` / `Tensor_out` are NOT
    # carried over: `out=` calls are functionalized to the non-out form before
    # inductor, so those overloads never reach the lowering pass and the entries
    # would be inert (`aten.embedding_dense_backward.default` is covered by
    # PR #49467, so it is intentionally not duplicated here). `while_loop` /
    # `associative_scan` in the default list are plain Python functions, not
    # ops -- dead entries, intentionally not carried over.
    prims.remainder.default,
    prims.signbit.default,
    # KLDiv's private backward ops are decomposed instead (decomposition.py,
    # _override_kl_div_backward_decomp); also listing them here breaks backend init.
]

# The matrix square root backward is only defined by newer op-plugin builds.
if hasattr(npu, "npu_linalg_matrix_sqrth_backward"):
    EXPLICIT_FALLBACK_LIST.append(npu.npu_linalg_matrix_sqrth_backward.default)

# A5 keeps the upstream decomposition; only other devices need a native fallback.
if not device_props.is_a5():
    EXPLICIT_FALLBACK_LIST.append(aten.embedding_dense_backward.default)

# Remaining fallback families/overloads, grouped by namespace.
LOWERING_FALLBACK_NAMES = frozenset(
    {
        # _c10d_functional
        "_c10d_functional.all_gather_into_tensor",
        "_c10d_functional.all_gather_into_tensor_coalesced",
        "_c10d_functional.all_gather_into_tensor_out",
        "_c10d_functional.all_reduce_coalesced",
        "_c10d_functional.all_reduce_coalesced_",
        "_c10d_functional.all_to_all_single",
        "_c10d_functional.batch_p2p_ops",
        "_c10d_functional.broadcast",
        "_c10d_functional.broadcast_",
        "_c10d_functional.irecv",
        "_c10d_functional.isend",
        "_c10d_functional.reduce_scatter_tensor",
        "_c10d_functional.reduce_scatter_tensor_out",

        # _quantized
        "_quantized.wrapped_fbgemm_linear_fp16_weight.default",
        "_quantized.wrapped_fbgemm_pack_gemm_matrix_fp16.default",

        # aten
        "aten.__and__.bool",
        "aten.__and__.int",
        "aten.__ilshift__.Scalar",
        "aten.__ilshift__.Tensor",
        "aten.__irshift__",
        "aten.__ixor__",
        "aten.__lshift__.Tensor",
        "aten.__lshift__.Tensor_out",
        "aten.__lshift__.int",
        "aten.__or__.bool",
        "aten.__or__.int",
        "aten.__rshift__",
        "aten.__xor__",
        "aten._adaptive_avg_pool2d.default",
        "aten._adaptive_avg_pool2d.out",
        "aten._adaptive_avg_pool2d_backward.out",
        "aten._adaptive_avg_pool3d.out",
        "aten._adaptive_avg_pool3d_backward.out",
        "aten._addmm_activation.out",
        "aten._amp_update_scale_.default",
        "aten._cdist_forward.out",
        "aten._convolution.out",
        "aten._cudnn_rnn.default",
        "aten._cudnn_rnn.out",
        "aten._cudnn_rnn_backward.default",
        "aten._cudnn_rnn_backward.out",
        "aten._dyn_quant_matmul_4bit.default",
        "aten._dyn_quant_pack_4bit_weight.default",
        "aten._efficient_attention_backward.default",
        "aten._efficient_attention_forward.default",
        "aten._efficientzerotensor.default",
        "aten._efficientzerotensor.out",
        "aten._embedding_bag.out",
        "aten._embedding_bag_backward.default",
        "aten._embedding_bag_forward_only.out",
        "aten._embedding_bag_per_sample_weights_backward.default",
        "aten._embedding_bag_per_sample_weights_backward.out",
        "aten._flash_attention_backward.default",
        "aten._flash_attention_forward.default",
        "aten._flash_attention_forward.quantized",
        "aten._foobar",
        "aten._foreach_clamp_min.Scalar",
        "aten._foreach_clone.default",
        "aten._foreach_clone.out",
        "aten._foreach_copy.default",
        "aten._foreach_copy.out",
        "aten._foreach_div.Tensor",
        "aten._foreach_mul_.List",
        "aten._foreach_mul_.Scalar",
        "aten._foreach_pow.List",
        "aten._foreach_rsqrt",
        "aten._foreach_sub.Scalar",
        "aten._fused_moving_avg_obs_fq_helper.default",
        "aten._fused_moving_avg_obs_fq_helper.out",
        "aten._fused_moving_avg_obs_fq_helper_functional.default",
        "aten._grouped_mm.default",
        "aten._histogramdd_bin_edges.default",
        "aten._histogramdd_from_bin_cts.default",
        "aten._int_mm",
        "aten._jagged_to_padded_dense_forward.default",
        "aten._linalg_det.result",
        "aten._linalg_eigh.eigenvalues",
        "aten._linalg_slogdet.sign",
        "aten._linalg_solve_ex.result",
        "aten._padded_dense_to_jagged_forward",
        "aten._pdist_backward.default",
        "aten._pdist_backward.out",
        "aten._pdist_forward.default",
        "aten._pdist_forward.out",
        "aten._scaled_dot_product_attention_math_for_mps.default",
        "aten._scaled_dot_product_cudnn_attention.default",
        "aten._scaled_dot_product_cudnn_attention_backward.default",
        "aten._scaled_dot_product_efficient_attention.default",
        "aten._scaled_dot_product_efficient_attention_backward.default",
        "aten._scaled_dot_product_flash_attention.default",
        "aten._scaled_dot_product_flash_attention.quantized",
        "aten._scaled_dot_product_flash_attention_backward.default",
        "aten._scaled_dot_product_fused_attention_overrideable.default",
        "aten._scaled_dot_product_fused_attention_overrideable_backward.default",
        "aten._scaled_grouped_mm.default",
        "aten._scaled_mm.default",
        "aten._scaled_mm_v2.default",
        "aten._segment_reduce_backward.default",
        "aten._sparse_coo_tensor_with_dims_and_tensors.default",
        "aten._sparse_coo_tensor_with_dims_and_tensors.out",
        "aten._thnn_fused_lstm_cell.default",
        "aten._thnn_fused_lstm_cell.out",
        "aten._to_sparse.default",
        "aten._to_sparse.out",
        "aten._to_sparse.sparse_dim",
        "aten._to_sparse.sparse_dim_out",
        "aten._trilinear.default",
        "aten._trilinear.out",
        "aten._unsafe_index",
        "aten._unsafe_index_put.default",
        "aten._unsafe_index_put.hacked_twin",
        "aten._unsafe_masked_index_put_accumulate",
        "aten._unsafe_view.default",
        "aten._unsafe_view.out",
        "aten._weight_int4pack_mm_for_cpu",
        "aten._weight_int8pack_mm",
        "aten.adaptive_max_pool2d",
        "aten.adaptive_max_pool3d_backward.grad_input",
        "aten.add_.Scalar",
        "aten.add_.Tensor",
        "aten.add_.t",
        "aten.addbmm.default",
        "aten.addbmm.out",
        "aten.addcdiv",
        "aten.any.all_out",
        "aten.any.bool",
        "aten.any.float",
        "aten.any.int",
        "aten.any.str",
        "aten.argmax",
        "aten.argmin",
        "aten.avg_pool2d",
        "aten.avg_pool3d",
        "aten.baddbmm",
        "aten.bernoulli.p",
        "aten.bernoulli_.Tensor",
        "aten.bernoulli_.float",
        "aten.bitwise_left_shift.Scalar_Tensor_out",
        "aten.bitwise_left_shift.Tensor",
        "aten.bitwise_left_shift.Tensor_out",
        "aten.bitwise_left_shift_.Tensor",
        "aten.bitwise_left_shift_.Tensor_Scalar",
        "aten.bitwise_not_.default",
        "aten.bitwise_right_shift",
        "aten.bitwise_right_shift_",
        "aten.bitwise_xor",
        "aten.bitwise_xor_",
        "aten.broadcast_tensors.default",
        "aten.bucketize.Tensor",
        "aten.cholesky_inverse.out",
        "aten.cholesky_solve.out",
        "aten.constant_pad_nd.out",
        # aten.convolution is deliberately NOT listed here. NPU bias-ful
        # convolutions keep bias inside ExternKernelChoice(aten_convolution) /
        # convert_1x1_conv_to_mm via lowering._register_convolution_bias_routing(),
        # avoiding both bias peeling and FallbackKernel overhead.
        "aten.cummax",
        "aten.cummin",
        "aten.cumprod",
        "aten.detach_.default",
        "aten.diagonal_copy.default",
        "aten.diagonal_copy.out",
        "aten.digamma.default",
        "aten.digamma.out",
        "aten.div_.Tensor",
        "aten.embedding",
        "aten.empty_like.default",
        "aten.empty_strided.default",
        "aten.empty_strided.out",
        "aten.erfc.Scalar",
        "aten.erfc.default",
        "aten.erfc.float",
        "aten.erfc.int",
        "aten.erfc.out",
        "aten.expand_as.default",
        "aten.exponential.default",
        "aten.fill_.Scalar",
        "aten.fill_.Tensor",
        "aten.fractional_max_pool2d",
        "aten.fractional_max_pool2d_backward.default",
        "aten.fractional_max_pool2d_backward.grad_input",
        "aten.fractional_max_pool3d",
        "aten.fractional_max_pool3d_backward.default",
        "aten.fractional_max_pool3d_backward.grad_input",
        "aten.frexp.Tensor",
        "aten.frexp.Tensor_out",
        "aten.frexp.default",
        "aten.gather",
        "aten.grid_sampler_2d_backward.out",
        "aten.histc.default",
        "aten.histc.out",
        "aten.histogram.bin_ct",
        "aten.i0.default",
        "aten.i0.out",
        "aten.igamma.default",
        "aten.igamma.out",
        "aten.igammac.default",
        "aten.igammac.out",
        "aten.index.Tensor",
        "aten.index.Tensor_hacked_twin",
        "aten.index.Tensor_out",
        "aten.index.list_Tensor",
        "aten.index.list_bool",
        "aten.index.list_float",
        "aten.index.list_int",
        "aten.index.list_str",
        "aten.index.str",
        "aten.kthvalue.default",
        "aten.ldexp.default",
        "aten.ldexp.out",
        "aten.lift.default",
        "aten.lift_fresh.default",
        "aten.linalg_cholesky_ex.L",
        "aten.linalg_householder_product.out",
        "aten.linalg_inv_ex.inverse",
        "aten.linalg_ldl_factor_ex.out",
        "aten.linalg_ldl_solve.out",
        "aten.linalg_lu.default",
        "aten.linalg_lu.out",
        "aten.linalg_lu_factor_ex.out",
        "aten.linalg_lu_solve.out",
        "aten.linalg_matrix_exp.default",
        "aten.linalg_matrix_exp.out",
        "aten.linalg_solve_triangular.out",
        "aten.logcumsumexp",
        "aten.logical_not_.default",
        "aten.logical_or.default",
        "aten.logical_or.out",
        "aten.logical_or_.default",
        "aten.logical_xor.default",
        "aten.logical_xor.out",
        "aten.logical_xor_.default",
        "aten.lu_unpack.out",
        "aten.max_pool2d_with_indices",
        "aten.max_pool2d_with_indices_backward.default",
        "aten.max_pool2d_with_indices_backward.grad_input",
        "aten.max_pool3d_with_indices",
        "aten.max_pool3d_with_indices_backward.grad_input",
        "aten.median.dim",
        "aten.miopen_rnn.default",
        "aten.miopen_rnn.out",
        "aten.miopen_rnn_backward.default",
        "aten.miopen_rnn_backward.out",
        "aten.mode.default",
        "aten.mul_.Tensor",
        "aten.mul_.t",
        "aten.nanmedian.dim_values",
        "aten.nanmedian.out",
        "aten.native_dropout.out",
        "aten.new_empty.default",
        "aten.nonzero.default",
        "aten.ormqr.out",
        "aten.polygamma.default",
        "aten.polygamma.out",
        "aten.rand.default",
        "aten.rand.generator",
        "aten.rand.generator_out",
        "aten.rand.out",
        "aten.rand_like.default",
        "aten.rand_like.generator",
        "aten.rand_like.generator_out",
        "aten.rand_like.out",
        "aten.randint.generator_out",
        "aten.randint.low",
        "aten.randint.low_generator_out",
        "aten.randint.low_out",
        "aten.randint.out",
        "aten.randint_like.Tensor_generator",
        "aten.randint_like.Tensor_generator_out",
        "aten.randint_like.Tensor_out",
        "aten.randint_like.default",
        "aten.randint_like.generator_out",
        "aten.randint_like.low_dtype",
        "aten.randint_like.low_dtype_out",
        "aten.randint_like.low_generator_dtype_out",
        "aten.randint_like.out",
        "aten.randn",
        "aten.randn_like.default",
        "aten.randn_like.generator",
        "aten.randn_like.generator_out",
        "aten.randn_like.out",
        "aten.randperm.generator_out",
        "aten.randperm.out",
        "aten.relu_.default",
        "aten.replication_pad1d_backward.grad_input",
        "aten.replication_pad2d_backward.default",
        "aten.replication_pad2d_backward.grad_input",
        "aten.resize_.default",
        "aten.resize_as_.default",
        "aten.scatter.reduce",
        "aten.scatter.reduce_out",
        "aten.scatter.src_out",
        "aten.scatter.value_out",
        "aten.scatter.value_reduce",
        "aten.scatter.value_reduce_out",
        "aten.scatter_.reduce",
        "aten.scatter_.src",
        "aten.scatter_.value",
        "aten.scatter_.value_reduce",
        "aten.scatter_add.out",
        "aten.scatter_add_.default",
        "aten.scatter_reduce.two",
        "aten.scatter_reduce.two_out",
        "aten.scatter_reduce_.two",
        "aten.searchsorted.Tensor",
        "aten.segment_reduce.default",
        "aten.set_.source_Tensor",
        "aten.sigmoid_",
        "aten.sort.default",
        "aten.sort.stable",
        "aten.special_airy_ai.default",
        "aten.special_airy_ai.out",
        "aten.special_bessel_j0.default",
        "aten.special_bessel_j0.out",
        "aten.special_bessel_j1.default",
        "aten.special_bessel_j1.out",
        "aten.special_bessel_y0.default",
        "aten.special_bessel_y0.out",
        "aten.special_bessel_y1.default",
        "aten.special_bessel_y1.out",
        "aten.special_erfcx.default",
        "aten.special_erfcx.out",
        "aten.special_gammainc.out",
        "aten.special_gammaincc.out",
        "aten.special_i0e.default",
        "aten.special_i0e.out",
        "aten.special_i1.default",
        "aten.special_i1.out",
        "aten.special_i1e.default",
        "aten.special_i1e.out",
        "aten.special_modified_bessel_i0.default",
        "aten.special_modified_bessel_i0.out",
        "aten.special_modified_bessel_i1.default",
        "aten.special_modified_bessel_i1.out",
        "aten.special_modified_bessel_k0.default",
        "aten.special_modified_bessel_k0.out",
        "aten.special_modified_bessel_k1.default",
        "aten.special_modified_bessel_k1.out",
        "aten.special_ndtri.default",
        "aten.special_ndtri.out",
        "aten.special_scaled_modified_bessel_k0.default",
        "aten.special_scaled_modified_bessel_k0.out",
        "aten.special_scaled_modified_bessel_k1.default",
        "aten.special_scaled_modified_bessel_k1.out",
        "aten.special_spherical_bessel_j0.default",
        "aten.special_spherical_bessel_j0.out",
        "aten.special_zeta.default",
        "aten.special_zeta.other_scalar",
        "aten.special_zeta.other_scalar_out",
        "aten.special_zeta.out",
        "aten.special_zeta.self_scalar",
        "aten.special_zeta.self_scalar_out",
        "aten.squeeze_.default",
        "aten.squeeze_.dim",
        "aten.squeeze_.dims",
        "aten.squeeze_copy.default",
        "aten.squeeze_copy.dim",
        "aten.squeeze_copy.dim_out",
        "aten.squeeze_copy.dims",
        "aten.squeeze_copy.dims_out",
        "aten.squeeze_copy.out",
        "aten.sub_.Scalar",
        "aten.sub_.Tensor",
        "aten.topk.default",
        "aten.triangular_solve.X",
        "aten.unfold.default",
        "aten.uniform.out",
        "aten.unique_consecutive.default",
        "aten.unique_dim_consecutive.default",
        "aten.upsample_linear1d_backward.grad_input",
        "aten.view_as_complex.default",

        # higher_order
        "higher_order.auto_functionalized",
        "higher_order.graphsafe_run_with_rng_state",
        "higher_order.inline_asm_elementwise",
        "higher_order.run_and_save_rng_state",
        "higher_order.run_dtensor_rng_op",
        "higher_order.run_with_rng_state",

        # inductor

        # prims
        "prims._low_memory_max_pool_offsets_to_indices",
        "prims._make_token.default",
        "prims._sink_tokens.default",
        "prims.abs.default",
        "prims.add.default",
        "prims.atan2.default",
        "prims.bessel_j0.default",
        "prims.bessel_j1.default",
        "prims.bitwise_xor",
        "prims.ceil.default",
        "prims.digamma.default",
        "prims.div.default",
        "prims.eq.default",
        "prims.erfcx.default",
        "prims.exp.default",
        "prims.frexp",
        "prims.ge.default",
        "prims.gt.default",
        "prims.hypot.default",
        "prims.igamma.default",
        "prims.igammac.default",
        "prims.inductor_cvt_e8m0_rceil.default",
        "prims.inductor_lookup_seed.default",
        "prims.inductor_rand_eager_offset.default",
        "prims.inductor_random.default",
        "prims.inductor_seed.default",
        "prims.inductor_seeds.default",
        "prims.le.default",
        "prims.lgamma.default",
        "prims.log.default",
        "prims.log1p.default",
        "prims.log2.default",
        "prims.lt.default",
        "prims.maximum.default",
        "prims.minimum.default",
        "prims.ndtri",
        "prims.ne.default",
        "prims.neg.default",
        "prims.nextafter.default",
        "prims.rsqrt.default",
        "prims.sign.default",
        "prims.spherical_bessel_j0",
        "prims.sqrt.default",
        "prims.sub.default",
        "prims.var",
        "prims.xor_sum",
        "prims.zeta",

        # quantized
        "quantized.max_pool2d.default",

        # rngprims
        "rngprims.philox_rand",

    }
)

# The launcher remaps full-width buffers to 32-bit storage. These newly
# enabled lowerings retain native semantics for values that cannot be narrowed.
LOWERING_PRECISION_FALLBACK_DTYPES = frozenset(
    {torch.int64, torch.float64, torch.complex64, torch.complex128}
)
LOWERING_PRECISION_FALLBACK_NAMES = frozenset(
    {
        # aten
        "aten.__lshift__.Scalar",
        "aten._convolution.default",
        "aten._convolution.deprecated",
        "aten._foreach_abs.default",
        "aten._foreach_add.List",
        "aten._foreach_add.Scalar",
        "aten._foreach_add.Tensor",
        "aten._foreach_add_.List",
        "aten._foreach_add_.Scalar",
        "aten._foreach_addcdiv.Scalar",
        "aten._foreach_addcdiv_.Scalar",
        "aten._foreach_addcmul.Scalar",
        "aten._foreach_addcmul_.Scalar",
        "aten._foreach_clamp_max.List",
        "aten._foreach_clamp_max.Scalar",
        "aten._foreach_clamp_min.List",
        "aten._foreach_copy_.default",
        "aten._foreach_div.List",
        "aten._foreach_div.Scalar",
        "aten._foreach_div_.List",
        "aten._foreach_div_.Scalar",
        "aten._foreach_maximum.List",
        "aten._foreach_maximum.Scalar",
        "aten._foreach_minimum.List",
        "aten._foreach_minimum.Scalar",
        "aten._foreach_neg.default",
        "aten._foreach_pow.Scalar",
        "aten._foreach_pow.ScalarAndTensor",
        "aten._foreach_reciprocal.default",
        "aten._foreach_reciprocal.out",
        "aten._foreach_sign.default",
        "aten._foreach_sign.out",
        "aten._foreach_sqrt.default",
        "aten._foreach_sqrt.out",
        "aten._foreach_sub.List",
        "aten._unsafe_masked_index.default",
        "aten.addcmul.default",
        "aten.any.default",
        "aten.any.dim",
        "aten.any.dims",
        "aten.any.dims_out",
        "aten.any.out",
        "aten.avg_pool2d_backward.default",
        "aten.avg_pool2d_backward.grad_input",
        "aten.avg_pool3d_backward.default",
        "aten.avg_pool3d_backward.grad_input",
        "aten.bitwise_left_shift.Scalar_Tensor",
        "aten.bitwise_left_shift.Tensor_Scalar",
        "aten.constant_pad_nd.default",
        "aten.ldexp.Tensor",
        "aten.scatter.value",
        "aten.scatter_add.default",
        "aten.sign.default",
        "aten.signbit.default",
        "aten.upsample_nearest2d_backward.default",

        # prims
        "prims._low_memory_max_pool_with_offsets.default",
        "prims.acos.default",
        "prims.acosh.default",
        "prims.asin.default",
        "prims.asinh.default",
        "prims.atan.default",
        "prims.atanh.default",
        "prims.bitwise_and.default",
        "prims.bitwise_not.default",
        "prims.bitwise_or.default",
        "prims.copy_strided.default",
        "prims.cos.default",
        "prims.cosh.default",
        "prims.erf.default",
        "prims.erfc.default",
        "prims.exp2.default",
        "prims.expm1.default",
        "prims.fma.default",
        "prims.fmod.default",
        "prims.inductor_force_stride_order.default",
        "prims.log10.default",
        # prims.prepare_softmax_online.default is listed so that wide-precision
        # inputs (int64/float64/complex) keep the extern fallback: this table is
        # a conditional dtype router, not an unconditional blacklist, so the
        # entry does not touch the fp16/bf16/fp32 online-softmax forms (#49178).
        "prims.prepare_softmax_online.default",
        "prims.reciprocal.default",
        "prims.remainder.default",
        "prims.rev.default",
        "prims.scalar_tensor.default",
        "prims.sin.default",
        "prims.sinh.default",
        "prims.sum.default",
        "prims.tan.default",
        "prims.tanh.default",

        # quantized_decomposed
        "quantized_decomposed.dequantize_per_channel.default",
        "quantized_decomposed.dequantize_per_tensor.default",
        "quantized_decomposed.dequantize_per_tensor.tensor",
        "quantized_decomposed.quantize_per_channel.default",
        "quantized_decomposed.quantize_per_tensor.default",
        "quantized_decomposed.quantize_per_tensor.tensor",
    }
)


def is_precision_fallback(op):
    return str(op) in LOWERING_PRECISION_FALLBACK_NAMES


def is_lowering_fallback(op):
    if isinstance(op, torch._ops.HigherOrderOperator):
        return f"higher_order.{op}" in LOWERING_FALLBACK_NAMES
    if isinstance(op, torch._ops.OpOverload):
        if str(op.overloadpacket) in LOWERING_FALLBACK_NAMES:
            return True
    return str(op) in LOWERING_FALLBACK_NAMES
