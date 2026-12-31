# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Central configuration for the triton_experimental backend.

Each tunable is a typed module-level default; ``install_config_module`` (torch's
own machinery) turns this module into a live config object with attribute access,
``config.patch(...)`` overrides, and backend-hash serialization::

    from torch_npu._inductor.triton_experimental import config
    if config.rsplit_outer: ...
    with config.patch(rsplit_outer=False): ...

No env-var layer: this object is the single source of truth. Code generation
captures the configuration needed by kernel compilation and candidate selection
in ``inductor_meta`` so workers and restored wrappers use the producer's values.
"""

import sys
from typing import Optional

from torch.utils._config_module import install_config_module


# =====================================================================
# Feature gates -- default ON. Guarded by ``if config.<name>:``.
# =====================================================================

# Cross-core r-axis split for OUTER reductions (40-core partial + combine).
rsplit_outer: bool = True

# Keep the rsplit per-core partial workspace in fp32 for fp16/bf16 outputs.
# The partial kernel accumulates in fp32 and stores one partial per core, so a
# low-precision workspace rounds every partial before the combine and the final
# result drifts up to 2 ulp from the single-kernel fp32 reduction.
rsplit_fp32_partials: bool = True

# Rewrite ``.to(tl.int1)`` load casts as ``!= 0`` (the packed-i1 trunc path can
# UB-OOB on Ascend).
rewrite_int1_cast_as_ne: bool = True

# Register lane-slice (extract_slice) rewrite for stride-k select loads, plus its
# strided-store companion.
select_extract_slice: bool = True
select_extract_slice_strided: bool = True

# A5 (910_95) ONLY: lower aten.embedding as a CANN register row gather
# (``extension.custom("__builtin_index_select", ...)``) via ops.index_select,
# instead of the upstream indirect ``tl.load(weight + H*idx + h)``. The extension
# op exists only on A5; gated by device_props.is_a5(), off elsewhere.
cann_index_select: bool = True

# Fold a fused ``(a + b) % c`` index so a divisor==1 x-tree axis stays linear.
fold_fused_mod: bool = True

# Fold a dual-view r-node index (mirrors fold_dual_decomp on the x-tree).
fold_dualview_rnode: bool = True

# Reindex a strided pointwise x-axis into a linear loop nest (pure reindex).
split_strided_pointwise: bool = True

# Keep a permuted store out of a fusion (operand-side permute instead).
no_fuse_permuted_store: bool = True

# Transposed dual-view x-node fold (axes a pure permutation of basis).
fold_transposed_xnode: bool = True

# Dual-decomposition fold and its flat-r-node companion.
fold_dual_decomp: bool = True
fold_flat_rnode: bool = True

# Expand div/mod in index formulas so axes merge at the upper layer.
expand_divmod: bool = True

# Collapse the x-tree where legal.
collapse_xtree: bool = True

# Emit tile-1 strided axes as scalar odometer offsets (no rank slot), and allow
# it inside reductions.
scalar_odometer_axes: bool = True
scalar_odo_in_reduction: bool = True

# Reduction-tree real-block autotile (dynamic-shape r0_ path).
rtree_real_block_autotune: bool = True

# Mix-order reduction: pinned tile for the vectorized rsplit kernel (see
# npu_triton_heuristics.persistent_reduction). mix_order_xblock=0 derives
# XBLOCK from the device UB budget and the reduction block size; XBLOCK=1
# deadlocks back-to-back launches, so the derived value never goes below 2.
mix_order_xblock: int = 0
mix_order_num_warps: int = 8

# Redirect a root-modulo axis split onto the stride-1 leaf.
split_root_modulo: bool = True

# Split a fused REDUCTION axis carrying ModularIndexing into inner/outer sub-nodes
# so ``r % s`` folds to the inner axis and the load address becomes affine;
# without it the modulo stays a scalar gather.
split_reduction_modulo: bool = True

# Skip re-adding a dense broadcast_to when the mask axes are already covered.
skip_redundant_broadcast: bool = True


# Defensive ``tl.maximum(idx, 0)`` wrap on masked loads whose index can go
# negative at the origin (inner-dim slice base remaps like ``-4 + x0 + ...``,
# constant_pad_nd windows). Masked lanes are never dereferenced, but the clamp
# makes the address non-affine and triton-ascend then demotes the whole load
# to scalar accesses — yolov3 fused_sigmoid on 910B2: 1.7ms clamped vs 19us
# declamped (~88x kernel-level). Modes:
#   "provable" — skip the clamp ONLY when the effective mask provably implies
#          index >= 0 on kept lanes (re-resolve the tmp mask's emitted DSL
#          definition into ``sym >= k`` atoms + linear lower-bound proof);
#          a proven skip is a mathematical no-op. Default.
#   "on"  — always clamp (historical 95c9094da7 behavior)
#   "log" — clamp unchanged + record every site to the counters (and to
#           nonnegative_clamp_log_path when set) — zero behavior change
#   "off" — never clamp (relies on masked lanes not being dereferenced,
#           which is version-bound — reverify on stack upgrades)
# Runtime control is config.patch(nonnegative_clamp_mode=...) — per this
# module's contract there is no env-var layer.
nonnegative_clamp_mode: str = "provable"

# File path for "log" mode site records; None disables file output.
nonnegative_clamp_log_path: Optional[str] = None

# Realize a strided slice input into a contiguous buffer.
realize_strided_slice_input: bool = True

# Realize a sub-16B tail broadcast into its own contiguous buffer.
realize_tail_bcast: bool = True

# Reduce XBLOCK by input stride (input-stride-priority reduction tiling).
reduce_xblock_by_input_stride: bool = True

# Unify real_block==tile for eligible free axes (flat greedy tiling).
unify_block: bool = True

# Pad the innermost reduction block up to a multiple of 8.
pad_min_block_to_8: bool = True

# Odometer-offset optimization for free-axis iteration.
odometer_opt: bool = True

# Reassociate ``sum(X + broadcast(Y))`` -> ``sum(X) + broadcast(sum(Y))``
# (linear-op reassociation, not bit-identical).
reassociate_sum_of_add: bool = True

# Elide an int->float->int round-trip.
elide_int_float_int: bool = True

# Fold ``Max(1, size)`` in loop-merge index formulas so conv-output axes merge.
fold_max1_in_loop_merge: bool = True

# Downcast fp64/i64 boundary once, deduped across fused kernels.
int64_boundary_cast: bool = True
dedup_downcast: bool = True

# Group-dispatch across the 40 cores.
group_dispatch: bool = True

# --- default-ON gates whose NAME reads as "disable X"; guarded by
#     ``if not config.<name>:`` (True == feature active). ---

# Disable recursive dict tag guards (torch_npu monkeypatch conflict workaround).
disable_recursive_dict_tag_guards: bool = True
# Disable the shape-padding pad_mm family. Stays ON by default: the NPU
# gates for mm/addmm/bmm are already in place (overrides.py), but turning it
# on is deferred until the compile-side failure on large padded shapes is
# resolved (#4956 tracks flipping this to False).
disable_pad_mm: bool = True
# Disable the add+mm -> addmm fusion.
disable_addmm_fusion: bool = True

# Auto-preload libmspti.so, and use the mspti device-time autotune bench path.
enable_mspti: bool = True
autotune_mspti: bool = True

# --- shared triton/autotune gates (read by our Python; not passed to triton) ---

# Linearize triton codegen (the NPU flat-index codegen path).
codegen_linearize: bool = True
# Fold a >65535 grid down so all blocks run in parallel.
all_blocks_parallel: bool = True
# Enhanced autotune config sweep.
autotune_enhance: bool = True
# ON: default 1D pointwise and reduction path uses the legacy block-list cascade instead of the
# formula-driven _pw1d_formula_configs (A/B fallback; off by default).
autotune_fallback: bool = False
# ON: cached_autotune drops candidates that keep the whole innermost x axis
# resident in the block (XBLOCK >= x0 length on a multi-node x chain) on
# kernels that carry the TE nearest2d-backward lowering (codegen marker
# has_upsample_nearest2d_backward): both probed triton-ascend generations
# (3.2.2 with vendored core 3.2.0, and 3.6.0.post2) abort on exactly that
# op+shape combination (MarkTensorKind MLIR assert, "invalid tensor
# dimension size"), so the filter is not gated on the API generation;
# non-TE full-tile kernels compiled fine in the same probes. Callers with
# their own candidate contracts (npu_permute_gather pinning, min_xblock
# floors, combo kernels) keep their lists untouched when the filter has no
# legal seed.
# Diagnostics only: set False to restore the unfiltered candidate ladder
# (negative control).
fulltile_x0_filter: bool = True


# =====================================================================
# Feature gates -- default OFF (experimental / opt-in).
# =====================================================================

# Emit an error instead of a warning when a kernel demotes fp64 to fp32: the NPU
# has no fp64 load, so those kernels are emitted with fp32 pointers (or compute
# f64 intermediates in fp32) and every f64 computation silently loses precision.
# Opt-in so the default path keeps compiling; set True to make the downgrade a
# build-time failure.
strict_fp64: bool = False

# Drop the dead accumulator ``tl.where`` guard in reductions (SSA proof over
# per-load pad-lane facts, not text matching).
elide_reduction_where: bool = True

# Promoted rtree shape fix: after the flat-loop rewrite, re-align masked-load ptrs
# (bar-shaped index vs block-shaped mask) and store offsets (pre-promotion rank vs
# rank-N value) with the promoted block shape. triton-ascend rejects the implicit
# ptr-vs-mask broadcasts upstream Triton tolerates.
promoted_rtree_shape_fix: bool = True

# Inject ``care_padding=False`` on masked loads.
inject_care_padding: bool = False

# Refactor expanded conv-output store strides onto precomputed ks.
refactor_clamp_stride: bool = False

# =====================================================================
# Permute-gather strided-reduction rewrite (opt-in: enable_permute_gather).
# All tuning thresholds live in this section; codegen keeps only the UB-budget
# formula constants (_PG_UB_*), matching upstream practice of keeping formula
# internals module-local (e.g. TRITON_MAX_BLOCK in torch/_inductor codegen).
# =====================================================================

# Realize a permute+gather into a contiguous buffer at lowering. Default ON: a
# non-unit inner stride pushed onto the reduction axis (e.g. T5 fwd softmax with a
# relative-position bias, logical [heads,q,k] over [q,k,heads] storage) degrades to
# a scalar gather on Ascend -- ~55ms/iter. Realizing the permute removes the gather
# (T5 fwd softmax pos_bias ~50ms -> ~0.46ms, 110x). See lowering.npu_permute for the
# guards that keep transpose-for-matmul (harmless non-unit inner stride) on the fast
# no-realize path.
realize_permute_gather: bool = True

# Launch floor for the realize path above, in elements. Below this the permuted
# buffer is so small that a separate copy kernel is pure launch overhead: the
# consumer's strided read of the tiny table is cheap, while materializing it adds
# a whole kernel. Measured on a [16, 16] f32 reduction-output transpose feeding a
# pointwise epilogue (nested reduction test): realize 0.270ms / 3 kernels vs
# zero-copy view 0.206ms / 2 kernels, identical values. 0 disables the floor.
permute_realize_min_elems: int = 1024

# Codegen a contiguous-DMA + tl.gather for a permute that pushes a non-unit stride
# onto the reduction axis, instead of the strided tl.load (scalar gather on Ascend).
# Keeps the permute as a zero-copy logical view (no realize buffer) and rewrites the
# consumer load into a contiguous burst DMA of the whole row, then a register-level
# gather into the logical tile. Requires a reduction axis with unit-input-coeff interior
# (single-interior geometry, e.g. bias[Sq,Sk,H] permute(2,0,1) reduce over Sk); other
# shapes fall back to the strided load. OFF by default; opt-in per compile.
enable_permute_gather: bool = False

# Why 256: the measured fp32 gather/trans crossover sits between stride_r=24
# (96B: gather wins) and 64 (256B: gather loses, its flat tile overflows UB at
# R0=128); 64 fp32 = 256B is also half the 910B2 segment-prefetch granularity
# knee (512B). NOT a DMA alignment boundary -- the flat DMA is alignment-agnostic.
#
# Benefit gate for the permute-gather rewrite, in bytes of transpose granularity
# (permuted inner stride * elemsize). Below this (stride_bytes < gate) the
# register gather wins: its flat contiguous DMA is alignment-agnostic and the
# flat tile stays under UB (H<=63 fp32). At/above the gate the layout goes to
# the trans mode (block_ptr + tl.trans, tails via boundary_check): a gather flat
# tile would overflow UB (measured H=64: trans 65.7us vs gather R0=64 93.2us,
# R0=128 compile fail) and trans beats the realized transpose (two-kernel 219us).
# Measured crossover (fp32, per-iteration device time): stride_r=24/96B gather
# 46.7us < strided 66us < eager 58us; stride_r=64/256B gather 99us ~ strided
# 102us > eager 67us; stride_r=128/512B gather 324us > strided 190us. At the
# same threshold lowering keeps the permute zero-copy (view for the rewrite) vs
# realizing it (fast strided fallback).
permute_gather_stride_gate_bytes: int = 256

# Why 64: 64 fp32 = 256B chunk = the gate's DMA efficiency unit; pow2 and a
# 32B-multiple (hard constraint below), keeping the XBLOCK pin autotune-legal
# while boundary_check absorbs tails.
#
# Static-trans int-axis chunk width, in ELEMENTS (fp32: 64 = 256B chunk, i.e.
# the same boundary as the gate above). Static trans pins XBLOCK =
# min(stride_r, ktile) instead of stride_r, so the interior axis is chunked
# across programs (x1_blocks = ceil(H/ktile)) through the greedy tile chain +
# group dispatch -- the same mechanism dynamic-H trans already uses, with tails
# kept exact by boundary_check. Decouples the R0_BLOCK UB cap from H (R0 stops
# collapsing as H grows: H=4096 R0 1 -> 64, 300 -> 5 r-trips). Must be a
# multiple of 32B/elemsize (fp32: 8), else tile_align rounding breaks the
# forced-tiling eval and the rewrite falls back to strided.
permute_gather_ktile: int = 64

# Dynamic-H (symbolic reduction stride) fallback: the gather index must be
# compile-time affine in stride_r (rejected by the geometry's static-int gate), so
# dynamic H can only ride the trans mode's block_ptr + boundary_check, which is
# shape-generic. OFF -> the strided-load fallback for dynamic H.
permute_gather_dynamic_trans: bool = True

# Why 4096: TRITON's max_block -- the same cap family as upstream
# TRITON_MAX_BLOCK (see npu_triton_config_reduction).
#
# Gather-mode XBLOCK cap: the gather rewrite pins XBLOCK = stride_r (the
# interior axis runs the full head in one tile), and the reduction heuristic
# caps XBLOCK at TRITON's max_block (4096, see npu_triton_config_reduction). A
# stride_r above that cannot be gathered -> permute_gather_mode returns None
# for the gather branch, so lowering realizes the permuted layout (the
# pre-dispatch behavior) instead of compiling an "XBLOCK too large" kernel for
# huge H (measured H=16384 fp32). The trans branch is NOT capped: it pins
# XBLOCK = min(stride_r, permute_gather_ktile), which stays 64 for any H, so
# huge H goes through trans with the int axis chunked across programs.
permute_gather_max_xblock: int = 4096


def permute_gather_mode(stride_r, elemsize):
    """Dispatch the permute rewrite for a static permuted inner stride of
    ``stride_r`` elements of ``elemsize`` bytes: "gather" / "trans" / None
    (fall back to realize). Per-branch caps and mode semantics: see the flags
    above. Dynamic (symbolic) strides are dispatched in the codegen geometry,
    which can see the symbolic reduction coefficient. Reads the live config
    object (install_config_module moves the typed defaults off module globals
    into instance attributes)."""
    from torch_npu._inductor.triton_experimental import config as _cfg
    stride_bytes = stride_r * elemsize
    if stride_bytes < _cfg.permute_gather_stride_gate_bytes:
        if stride_r > _cfg.permute_gather_max_xblock:
            return None  # gather pins XBLOCK = stride_r; capped at max_block
        return "gather"
    return "trans"

# Route the plain softmax inside the MASK-COMPOSITE softmax
# (aten._safe_softmax, produced from transformers-style causal-mask + softmax
# patterns) by reduction width, while KEEPING _safe_softmax's own
# fully-masked-row guard (see decomposition._override_safe_softmax_decomp).
#
# Historical cost measurements for the two routes this switch replaced
# (!44889, 910B2 + torch 2.13 + triton-ascend 3.2.2, torchbench/huggingface
# runner, inference, caches cleared, TrOCRForCausalLM; msprof per-kernel
# device time) -- kept for provenance, NOT a measurement of the current
# formulation:
#   * whole composite fused into Triton: materializes the [B,H,S,S] mask in
#     the kernel, +10.3 ms/iter device time, ~2x slower than eager aclnn;
#   * plain eager fallback of the composite: the three-op eager guard chain
#     IsNegInf -> SWhere -> All costs 4.6 ms/iter, pure overhead on TrOCR
#     because its input is already masked_fill-ed and no row is ever fully
#     masked.
# The guard is nevertheless load-bearing: dropping it returns NaN instead of
# zeros for a row that IS fully masked, which is the bug this switch's
# decomposition now fixes. The current formulation is neither of the two
# measured above: it reuses the row maximum the softmax decomposition already
# computes (no full-size boolean temporary, no extra reduction on the
# Triton-fused narrow-row route) and adds a pointwise where epilogue.
safe_softmax_aclnn_fallback: bool = True

# Route the log_softmax family through aclnnLogSoftmax: the loss-path Triton
# log_softmax kernel is slower than aclnnLogSoftmax and its fusion drags a
# gather decomposition along (TrOCR: Gather_AsStrided +2.9 ms/iter).
log_softmax_aclnn_fallback: bool = True

# Plain-softmax size routing: rows (reduction width) up to this bound keep the
# Triton fusion; wider rows fall back to aclnnSoftmax (see decomposition.py
# _override_plain_softmax_width_decomp: >1024 loses persistent-reduction
# eligibility and TE keeps split_reductions off, wide rows degrade to a serial
# per-row scan, 2.5-2.8x slower at vocab widths). 0 disables routing (always
# Triton).
softmax_aclnn_max_fuse_numel: int = 256
# ---- Clone-fold contract -------------------------------------------------
# rescue_rules.fold_verdict (Line 1, lowering.npu_clone) decides fold vs
# materialize from tile-independent physics; npu_header._npu_pointwise_
# tile_contract (Line 2) enforces the stride-1-survives-tiling premise and
# reports violations.  Every default follows the cost asymmetry: an
# unrescued fold costs 30-130x (mobilevit_s 27-48 ms/launch vs ~1 ms
# eager), over-materializing 1.5-3x -- so doubt always materializes.
#   "contract" (default) | "fold-all"/None = upstream lazy | "materialize-all"
clone_policy: Optional[str] = "contract"

# Symbolic layouts are judged by the same verdict over the guard-free
# substrate (statically_known_* / optimization_hint; int()/guard_int -- which
# broke mark_dynamic historically -- is never used).  False = old skip-to-fold.
clone_contract_dynamic: bool = True

# Family-R cost gates (L2 transpose trips / L4 min misplaced-axis extent).
# END-TO-END-MEASURED constants (probe-v2 decision table) -- do not tighten
# analytically; L4 keeps the strict form (the stride-1-axis exemption
# regressed mobilevit_s to 0.28x).
clone_rescue_bet_max_swaps: int = 2
clone_rescue_bet_min_axis: int = 8

# Line 2 switch (False = baseline greedy order, bisect arm) and the
# example-shape second ballot for unprovable numeric gates / undecidable
# orders (verdicts may track the shape bucket on that tier; both outcomes
# are always numerically correct).
pointwise_tile_contract: bool = True
clone_dynamic_hint_tier: bool = True

# "log" (default; None = log) = WARN on fold bets that landed off ①/②;
# "strict" = additionally raise (CI/adversarial); "off" = silent.
clone_contract_check: Optional[str] = "log"


# Reduction-tree real-block promotion (nested scalar r-loops -> real-block tile).
rtree_real_block: bool = True

# Flatten small outer r-nodes.
flatten_small_outer_rnodes: bool = False

# Compare an int arange/numel mask in fp32 (only when numels stay below ~8M).
mask_cmp_fp32: bool = False


# =====================================================================
# Integer tuning knobs.
# =====================================================================

# Scalar-odometer emission budget (max product of tile-1 axis extents).
scalar_odo_budget: int = 1024

# Max reads a single fused kernel may carry.
max_fused_reads: int = 24

# Reduction-tree real-block tile cap.
rtree_real_block_cap: int = 2048

# Below this inner-run vector width, realize a tail broadcast.
tail_bcast_min_vec: int = 8

# Upper bound on a pointwise 2D tile (XBLOCK*YBLOCK); autotune prunes over-UB.
pointwise_tile_max: int = 65536

# Innermost stride-1 axis alignment; <=0 disables alignment.
tile_align: int = 8

# Pinned balanced-tile target (0 = auto / runtime XBLOCK).
balanced_target: int = 0

# --- autotune-bench knobs (read live at bench time) ---
mspti_warmup: int = 5
mspti_active: int = 20
event_bench_max_inner: int = 256
event_bench_max_groups: int = 25
# Reset kernels time each launch with its own event pair, so they cannot
# amortize event overhead by grouping. This caps those per-launch samples
# (the analogue of event_bench_max_groups for the grouped path).
event_bench_max_samples: int = 20


# =====================================================================
# Float tuning knobs.
# =====================================================================

# Target per-group wall time (ms) for the NPU-event autotune bench.
event_bench_target_ms: float = 8.0


# =====================================================================
# Sentinel / optional knobs (None == unset, caller decides).
# =====================================================================

# TEMP diagnostic: pin a single (XBLOCK, R0_BLOCK) as "x,r"; None = full sweep.
pin_xr: Optional[str] = None

# Override Ascend A5 (910_95) detection; None = auto-detect by soc version.
force_is_a5: Optional[bool] = None

# >= Ascend950 AutoBlockify reduction & pointwise pipelining knobs:
# multibuffer_mode: "off" | "replace" (UB-safe -> num_stages=2) | "dual".
reduction_multibuffer_mode: str = "replace"
reduction_coarsen_factor: int = 8  # K tiles/program when total_blocks >= max(512, cores*K)
pointwise_multibuffer_mode: str = "replace"
pointwise_coarsen_factor: int = 16  # two-tier (K, K//2) 1D pointwise coarsening
# UB-safe persistent reductions on >= Ascend950 (multi-pass/Welford/fused INNER & argreduce).
enable_persistent_reduction: bool = True
persistent_reduction_max_rnumel: int = 2048
# Specialize divisible static <=2D single-axis x0mask to compile-time constant True on >= Ascend950.
elide_divisible_xmask: bool = True


# =====================================================================
# Debug toggles.
# =====================================================================

# Master inductor debug (config dumps, autotune config lists, etc.).
debug: bool = False
# Under debug, route compile-worker stdout here so NPU debug prints reach the
# terminal (see _route_worker_logs_for_debug).
worker_log_path: str = "/dev/stdout"
# Per-launcher triton device-time debug.
triton_debug: bool = False


# =====================================================================
# Codegen toggles (sub-config namespace, e.g. config.npu_triton.<x>).
# =====================================================================
class npu_triton:
    # Whether to upcast float16 / bfloat16 to float32 in triton codegen (Experimental).
    codegen_upcast_to_fp32 = True


# =====================================================================
# VF Fusion Controls (owned by the bisheng compile path).
# =====================================================================

# VF Fusion 总开关: 合并多个独立 AIV (Vector) 函数为一个
# True = 启用, False = 关闭 (默认)
enable_vf_fusion: bool = False

# VF Fusion 策略: 控制融合激进度
# None = 不设置 (UBTuner 自动选择)
# "ub-aware-op" = UB 感知模式 (保守, 低 UB 消耗)
# "max-parallel" = 最大并行模式 (激进, 高 UB 消耗, 更高性能)
vf_fusion_mode: Optional[str] = None

# VF Merge 级别: 函数内部 vector 操作合并程度
# None = 不设置 (后端默认值 1)
# 0 = 不合并, 1 = 标准合并
vf_merge_level: Optional[int] = None


# TE ComboKernel configuration.

# 默认关闭；通过准入检查的静态同构 pointwise 成员才会合并。
enable_te_combo_kernel: bool = False

# 预留配置；当前准入逻辑始终拒绝动态 shape。
te_combo_allow_dynamic_shapes: bool = False

# 预留配置；当前准入逻辑始终拒绝 A5。
te_combo_allow_a5: bool = False

# 开启后，TE 组合 kernel 会在 codegen 默认 XBLOCK 的相邻档位（减半/加倍）上
# 实测选优；关闭时仅使用 codegen 默认配置。该开关通过 inductor_meta 的
# npu_backend_config 快照传递，多进程异步编译下也能读到生产端取值。
te_combo_allow_autotune: bool = False

# 默认关闭；开启后准入检查允许静态同构 reduction 成员进组合。
# 组合语义：A5/950 由准入前置判定先行拒绝（te_combo_allow_a5 预留位尚未
# 接线，950 开启本旗标场景未验证）；含 reduction 的组合在分区阶段强制走
# 上游默认路径（跳过 custom 长归约拆分），并与 te_combo_max_members 的
# 成员数上限叠加生效。
te_combo_allow_reduction: bool = False

# 组合成员数上限；少于 2 个成员时使用普通 TE kernel。
te_combo_max_members: int = 8


# Opt in to prefix-chain shared storage for channel cats on NPU inference
# graphs: strictly increasing cat input prefix chains share one buffer sized
# for the chain tail (incremental slice writes, zero-copy intermediate
# views).  Sparse input sharing never qualifies.
shared_input_cat_fusion: bool = False


# adds .patch(), .save_config(), attribute access, backend-hash serialization
install_config_module(sys.modules[__name__])
