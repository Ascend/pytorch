import copy
import functools
import math
import os
import sys
from operator import index as integer_index
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._inductor.runtime.triton_heuristics import Config

from .triton_utils import get_byte_per_numel, NPUKernelType
from .. import config


def aligned_numel_32byte(numel, dtype_bytes):
    min_numel = 32 // dtype_bytes
    if numel <= min_numel:
        return numel
    aligned = ((numel + min_numel - 1) // min_numel) * min_numel
    return aligned


def ub_overflow_retry_configs(
    configs, failures, inductor_meta, constexpr_names, runtime_block_names=(),
    persistent_reduction=False, max_configs=4, *, block_suffix="",
):
    """Continue below the smallest failed tile, in one bounded batch.

    Compiler UB demand is only an estimate for a smaller tile.  Keep the
    compile mode/options and fixed axes, and let compilation validate it.
    """
    axis_names = inductor_meta.get("axis_names", ())
    tiling_axes = inductor_meta.get("tiling_axis", ())
    if not axis_names or not tiling_axes or max_configs <= 0:
        return []
    constexpr_names = set(constexpr_names)
    remap = inductor_meta.get("requires_no_linear_block_remap") is True
    block_names = []
    for axis in tiling_axes:
        name = axis_names[axis].upper() + ("BLOCK" if remap else "BLOCK_SUB") + block_suffix
        if name in constexpr_names:
            block_names.append((axis, name))
    if not block_names:
        return []

    def key(cfg):
        # Runtime blocks and legacy split_blocks do not change compilation.
        ignored = {*runtime_block_names, "split_blocks"}
        options = tuple(getattr(cfg, name, None) for name in ("num_warps", "num_stages", "num_ctas", "maxnreg"))
        return (options, tuple(sorted(
            (name, repr(value)) for name, value in cfg.kwargs.items() if name not in ignored
        )))

    def volume(cfg):
        return functools.reduce(lambda a, b: a * b, (
            cfg.kwargs[name] for _, name in block_names
        ), 1)

    reports = {}
    for cfg, required, available in failures:
        if required > available > 0:
            cfg_key = key(cfg)
            previous = reports.get(cfg_key)
            if previous is None or required * previous[1] < previous[0] * available:
                reports[cfg_key] = (required, available)
    seeds = [cfg for cfg in configs if key(cfg) in reports and all(
        isinstance(cfg.kwargs.get(name), int) and cfg.kwargs[name] > 0 for _, name in block_names
    )]
    if not seeds:
        return []
    seed = min(seeds, key=lambda cfg: (volume(cfg), bool(cfg.kwargs.get("multibuffer", False))))
    minimum_volume = min(volume(cfg) for cfg in configs if all(
        isinstance(cfg.kwargs.get(name), int) and cfg.kwargs[name] > 0 for _, name in block_names
    ))
    required, available = reports[key(seed)]
    # Leave 20% headroom for alignment, fixed buffers and non-linear lowering.
    target_volume = min(minimum_volume - 1, volume(seed) * available * 4 // (required * 5))
    fixed_axes = set(inductor_meta.get("no_loop_axis", ()))
    shrink_names = [name for axis, name in block_names if axis not in fixed_axes and not (
        persistent_reduction and axis_names[axis].startswith("r")
    )]
    if not shrink_names:
        return []

    candidate = copy.deepcopy(seed)

    def descend():
        # Reduce outer axes first, then continue into the inner tile.  This
        # follows one chain rather than expanding a Cartesian product of axes.
        for name in shrink_names:
            value = candidate.kwargs[name]
            if value > 1:
                candidate.kwargs[name] = 1 << ((value - 1).bit_length() - 1)
                return True
        return False

    while volume(candidate) > max(1, target_volume):
        if not descend():
            break
    seen = {key(cfg) for cfg in configs}
    extra_configs = []
    for _ in range(max_configs):
        candidate_key = key(candidate)
        if volume(candidate) < minimum_volume and candidate_key not in seen:
            extra_configs.append(copy.deepcopy(candidate))
            seen.add(candidate_key)
        if not descend():
            break
    return extra_configs


# generate tiling configs
class TileGenerator:

    def __init__(self, numels, axis_names, tiling_axis, no_loop_axis, split_axis, low_dims, persistent_reduction,
                  dtype, npu_kernel_type=NPUKernelType.SIMD, input_ptr_num=0, dual_reduction=False):
        self.numels = copy.deepcopy(numels)
        self.blocks = [x for x in self.numels]
        self.candidate_blocks = []
        self.sub_blocks = self.blocks.copy()
        self.axis_name = axis_names
        self.tiling_axis = tiling_axis
        # Runtime pins belong to this search, not the caller's codegen metadata.
        self.no_loop_axis = list(no_loop_axis)
        self.split_axis = split_axis
        # Search split-axis subblocks independently of the joint low-dimension descent.
        self.low_dims = [axis for axis in low_dims if axis not in split_axis]
        self.configs = []
        self.dtype_bytes = get_byte_per_numel(dtype)
        self.persistent_reduction = persistent_reduction
        self.rebuild_dynamic_axis()
        self.block_name = {}
        self.sub_block_name = {}
        self.dual_reduction = dual_reduction
        self.npu_kernel_type = npu_kernel_type
        self.max_total_numel = functools.reduce(lambda x, y: x * y, self.blocks) if self.blocks else 1
        self.tiny_kernel = self.max_total_numel < 128 * 1024
        min_input_ptr_num = min(input_ptr_num, 3) if config.is_ascend950 else input_ptr_num
        self.input_ptr_num = 3 if input_ptr_num == 0 else min_input_ptr_num

        local_mem_size = 128 * 1024 if self.npu_kernel_type == NPUKernelType.SIMT_ONLY else config.ub_size
        self.max_numel_threshold = local_mem_size // self.input_ptr_num // self.dtype_bytes
        self.stop_numel = min(self.max_numel_threshold, self.max_total_numel // config.num_vector_core) // 8
        for axis, name in enumerate(self.axis_name):
            if axis not in tiling_axis and axis not in split_axis:
                self.blocks[axis] = 1
                self.sub_blocks[axis] = 1
                continue
            if axis in self.split_axis:
                self.block_name[axis] = f"{name.upper()}BLOCK"
            if axis in self.tiling_axis:
                self.sub_block_name[axis] = f"{name.upper()}BLOCK_SUB"

        self.program_threshold = config.num_vector_core // 8 if self.tiny_kernel and self.npu_kernel_type != NPUKernelType.SIMT_ONLY else config.num_vector_core // 2
        self.program_threshold = min(self.max_total_numel // 128 - 1, self.program_threshold)
        self.program_threshold = max(0, self.program_threshold)

        self.npu_kernel_type = npu_kernel_type
        self.real_tiling_axis = []
        for tiling_axis in self.tiling_axis:
            if tiling_axis in self.no_loop_axis:
                continue
            if self.axis_name[tiling_axis][0] == "r" and self.persistent_reduction:
                continue
            self.real_tiling_axis.append(tiling_axis)
        self.split_axis_num = len(self.split_axis)


    def rebuild_dynamic_axis(self):
        """Add optional runtime no-loop pins using the codegen footprint rule.

        A persistent reduction stays resident together with a pinned output
        tile. Account for the reduction before considering output axes. Explicit
        codegen pins are preserved; dynamic extents add no optional pins.
        """
        if len(self.tiling_axis) <= 3 or self.no_loop_axis:
            return
        try:
            numels = [integer_index(numel) for numel in self.numels]
        except (TypeError, ValueError):
            return
        if any(numel <= 0 for numel in numels):
            return
        current_numels = 1
        if self.persistent_reduction:
            for axis in self.tiling_axis:
                if self.axis_name[axis].startswith("r"):
                    current_numels *= numels[axis]
        # Same low-dim priority as codegen, deterministic across set ordering.
        for axis in sorted(self.low_dims, key=lambda item: (numels[item], item)):
            if (axis not in self.tiling_axis or axis in self.split_axis
                    or self.axis_name[axis].startswith("r")):
                continue
            candidate_numels = current_numels * numels[axis]
            if candidate_numels * self.dtype_bytes > 4 * 1024:
                return
            self.no_loop_axis.append(axis)
            current_numels = candidate_numels


    def reset_configs(self):
        self.configs = []
        self.blocks = [x for x in self.numels]
        self.candidate_blocks = []
        self.sub_blocks = self.blocks.copy()
        for axis, _ in enumerate(self.axis_name):
            if axis not in self.tiling_axis and axis not in self.split_axis:
                self.blocks[axis] = 1
                self.sub_blocks[axis] = 1
        self.real_tiling_axis = []
        for tiling_axis in self.tiling_axis:
            if tiling_axis in self.no_loop_axis:
                continue
            if self.axis_name[tiling_axis][0] == "r" and self.persistent_reduction:
                continue
            self.real_tiling_axis.append(tiling_axis)
        self.split_axis_num = len(self.split_axis)

    @property
    def max_programs(self):
        return config.num_vector_core

    def calculate_total_programs(self, blocks):
        total_programs = 1
        for axis in self.split_axis:
            total_programs *= (self.numels[axis] + blocks[axis] - 1) // blocks[axis]
        return total_programs

    def calcu_last_split_blocks(self, axis):
        splits = 1
        for x in self.split_axis:
            if x != axis:
                splits = splits * ((self.numels[x] + self.blocks[x] - 1) // self.blocks[x])
            else:
                break

        last_splits = config.num_vector_core // splits
        last_blocks = (self.numels[axis] + last_splits - 1) // last_splits
        return last_blocks




    def valid_tile_numel(self, total_numel):
        max_numel = self.max_numel_threshold
        return total_numel <= max_numel

    def calculate_config_numel(self, cfg):
        total_numel = 1
        for i, _ in enumerate(self.sub_blocks):
            sub_block_name = self.sub_block_name.get(i, "")
            config_sub_block = cfg.get(sub_block_name, None)
            if config_sub_block is None:
                total_numel = total_numel * 1
            else:
                total_numel = total_numel * config_sub_block
        return total_numel

    def calculate_total_numel(self):
        smallest = sys.maxsize

        def calculate_total_numel_candi(blocks):
            total_numel = 1
            for axis in self.sub_blocks:
                total_numel = total_numel * axis
            return total_numel

        for candi_blocks in self.candidate_blocks:
            numel = calculate_total_numel_candi(candi_blocks)
            if numel < smallest:
                smallest = numel
        return smallest

    def fill_config(self, cfg, blocks):
        for axis in self.split_axis:
            cfg[self.block_name[axis]] = blocks[axis]
        for axis in self.tiling_axis:
            if self.npu_kernel_type == NPUKernelType.SIMT_ONLY:
                tiling_numel = next_power_of_2(self.sub_blocks[axis])
                while tiling_numel > blocks[axis]:
                    tiling_numel = tiling_numel // 2
            else:
                tiling_numel = min(self.sub_blocks[axis], blocks[axis])
            align_numel = aligned_numel_32byte(tiling_numel, self.dtype_bytes)
            cfg[self.sub_block_name[axis]] = align_numel
        cfg["compile_mode"] = self.npu_kernel_type.compile_mode()

    def cal_cfg_remain_programs(self, cfg):
        remain_programs = 0
        for i, block in enumerate(self.blocks):
            block_name = self.block_name.get(i, "")
            config_block = cfg.get(block_name, None)
            if config_block is None:
                remain_programs += self.numels[i] % block
            else:
                remain_programs += self.numels[i] % config_block
        return remain_programs

    def find_config(self, cfg):
        for config_var in self.configs:
            if config_var.kwargs == cfg:
                return True
        return False

    def add_to_configs(self, candi_block):
        newcfg = {}
        self.fill_config(newcfg, candi_block)
        total_numel = self.calculate_config_numel(newcfg)
        stop_numel_threshold = 0 if len(self.configs) < 10 or self.tiny_kernel else self.stop_numel + 100
        if not self.valid_tile_numel(total_numel):
            return False
        if self.find_config(newcfg):
            return False
        if total_numel < stop_numel_threshold:
            return False

        # This is tmp check for simt overflow, and will be removed latter
        if self.npu_kernel_type == NPUKernelType.SIMT_ONLY and total_numel * self.dtype_bytes > 8 * 1024:
            return False
        self.configs.append(Config(newcfg, num_warps=1, num_stages=2))
        return True

    def desecnd_all_low_dims_with_all_blocks(self):
        restore_sub_blocks = {}
        for x in self.low_dims:
            restore_sub_blocks[x] = self.sub_blocks[x]
        self.descend_all_low_dims()
        for x in self.low_dims:
            self.sub_blocks[x] = restore_sub_blocks[x]

    def descend_tiling_axis(self, axis):
        reached_stop_numel = False
        # use_divisor_ladder is decided once by the probing wrapper in
        # descend_split_tiling, based on the exact size of the original
        # dense-ladder search; until then the original ladder is kept.
        divisors = set()
        if getattr(self, "use_divisor_ladder", False):
            # Divisor rungs of the initial axis extent (computed once per descent).
            try:
                extent = integer_index(self.sub_blocks[axis])
                d = 1
                while d * d <= extent:
                    if extent % d == 0:
                        divisors.add(d)
                        divisors.add(extent // d)
                    d += 1
            except (TypeError, ValueError):
                divisors = set()

        while True:
            if axis in self.real_tiling_axis:
                do_tiling_axis_index = self.real_tiling_axis.index(axis)
                if do_tiling_axis_index + 1 < len(self.real_tiling_axis):
                    tmp_block = copy.deepcopy(self.blocks)
                    tmp_sub_block = copy.deepcopy(self.sub_blocks)
                    self.descend_tiling_axis(self.real_tiling_axis[do_tiling_axis_index + 1])
                    self.blocks = tmp_block
                    self.sub_blocks = tmp_sub_block

            for candi_block in self.candidate_blocks:
                if self.add_to_configs(candi_block):
                    self.desecnd_all_low_dims_with_all_blocks()

            if not self.candidate_blocks:
                if self.add_to_configs(self.blocks):
                    self.desecnd_all_low_dims_with_all_blocks()

            # tile numel reached threshold
            total_numel = self.calculate_total_numel()
            if total_numel <= self.stop_numel:
                if self.add_to_configs(self.blocks):
                    self.desecnd_all_low_dims_with_all_blocks()
                reached_stop_numel = True
                break

            numel = self.sub_blocks[axis]
            if numel == 1:
                if self.add_to_configs(self.blocks):
                    self.desecnd_all_low_dims_with_all_blocks()
                break

            if getattr(self, "use_divisor_ladder", False):
                # Unified descent: power-of-2 rungs unioned with divisor rungs
                # of the axis extent, capped at 16: rungs in 17..31 are never in the
                # original ladder's value domain for extents >= 32 (the original
                # jumps 32 -> 16) and can hang the vector core. Divisor rungs tile the
                # axis without tail masking (e.g. 6 or 12 for extent 24) and
                # can beat every power-of-2 rung, while the dense -1 states
                # that dominated the config count stay excluded.
                next_rung = max(1, next_power_of_2(numel) // 2)
                smaller_divisors = [d for d in divisors if d < numel and d <= 16]
                if smaller_divisors:
                    next_rung = max(next_rung, max(smaller_divisors))
                self.sub_blocks[axis] = next_rung
            elif numel >= 32:
                self.sub_blocks[axis] = next_power_of_2(numel // 2)

            else:  # numel < 32 :
                numel = self.sub_blocks[axis]
                self.sub_blocks[axis] = numel - 1
        return reached_stop_numel

    def descend_split_axis_inner(self, axis_index):
        reached_stop_numel = False
        slow_decend_split = False
        axis = self.split_axis[axis_index]

        initial_total_programs = self.calculate_total_programs(self.blocks)
        can_add_initial_shape = (
            self.blocks[axis] != 1
            and not (self.persistent_reduction and self.axis_name[axis][0] == "r")
            and initial_total_programs <= self.max_programs
            and (initial_total_programs > self.program_threshold or self.dual_reduction)
        )
        if can_add_initial_shape:
            self.add_to_configs(self.blocks)

        while True:
            if axis_index + 1 < self.split_axis_num and not slow_decend_split:
                tmp_block = copy.deepcopy(self.blocks)
                tmp_sub_block = copy.deepcopy(self.sub_blocks)
                self.descend_split_axis_inner(axis_index + 1)
                self.blocks = tmp_block
                self.sub_blocks = tmp_sub_block

            for candi_block in self.candidate_blocks:
                if self.add_to_configs(candi_block):
                    self.desecnd_all_low_dims_with_all_blocks()

            # tile numel reached threshold
            total_numel = self.calculate_total_numel()
            if total_numel <= self.stop_numel:
                if self.add_to_configs(self.blocks):
                    self.desecnd_all_low_dims_with_all_blocks()
                reached_stop_numel = True
                break

            numel = self.blocks[axis]
            if numel == 1:
                if self.add_to_configs(self.blocks):
                    self.desecnd_all_low_dims_with_all_blocks()
                break

            if self.persistent_reduction and self.axis_name[axis][0] == "r":
                reached_stop_numel = True
                break

            if not slow_decend_split or self.npu_kernel_type == NPUKernelType.SIMT_ONLY:
                self.blocks[axis] = numel // 2
                self.sub_blocks[axis] = self.blocks[axis]

            else:
                step = numel // 4 if numel // 4 > 1 else 1
                self.blocks[axis] = numel - step
                self.sub_blocks[axis] = self.blocks[axis]

            total_programs = self.calculate_total_programs(self.blocks)
            if total_programs > self.max_programs:
                last_blocks = self.calcu_last_split_blocks(axis)
                if last_blocks != self.blocks[axis]:
                    self.blocks[axis] = last_blocks
                if tuple(self.blocks) not in self.candidate_blocks:
                    self.candidate_blocks.append(tuple(self.blocks))
                    self.add_to_configs(self.candidate_blocks[-1])
                break

            if total_programs > self.program_threshold or self.dual_reduction:
                if len(self.candidate_blocks) > 2:
                    self.candidate_blocks.pop(0)
                if tuple(self.blocks) not in self.candidate_blocks:
                    self.candidate_blocks.append(tuple(self.blocks))
                if self.tiny_kernel:
                    self.add_to_configs(list(tuple(self.blocks)))
                slow_decend_split = (total_programs > config.num_vector_core // 2)

            total_programs = self.calculate_total_programs(self.blocks)
            if self.blocks[axis] == 1 and (total_programs > self.program_threshold or self.dual_reduction) and tuple(
                    self.blocks) not in self.candidate_blocks:
                if total_programs > self.max_programs:
                    last_blocks = self.calcu_last_split_blocks(axis)
                    if last_blocks != self.blocks[axis]:
                        self.blocks[axis] = last_blocks
                self.candidate_blocks.append(tuple(self.blocks))
                self.add_to_configs(self.candidate_blocks[-1])
                break

        return reached_stop_numel


    def descend_all_low_dims(self):
        low_dim_numels = [self.sub_blocks[x] for x in self.low_dims]
        if not low_dim_numels:
            return

        def descent_all_axis(min_numel):
            for axis in self.low_dims:
                if self.axis_name[axis][0] == "r" and self.persistent_reduction:
                    continue
                if axis in self.no_loop_axis:
                    continue

                numel = self.sub_blocks[axis]
                if numel == 1:
                    continue
                if min_numel > 1 and abs(numel - min_numel) / min_numel < 0.2:
                    continue
                if numel >= 128:
                    self.sub_blocks[axis] = next_power_of_2(numel // 2)
                else:  # numel >4 and numel < 128 :
                    numel = self.sub_blocks[axis]
                    numel = numel // 2
                    self.sub_blocks[axis] = min(aligned_numel_32byte(numel, self.dtype_bytes), next_power_of_2(numel))

        count = 0
        total_numel = self.calculate_total_numel()
        while total_numel > self.stop_numel and count < 100:
            count += 1
            total_numel = self.calculate_total_numel()
            for candi_block in self.candidate_blocks:
                self.add_to_configs(candi_block)
            if not self.candidate_blocks:
                self.add_to_configs(self.sub_blocks)
            min_numel = min(low_dim_numels)
            descent_all_axis(min_numel)
            total_numel_2 = self.calculate_total_numel()
            if total_numel == total_numel_2:
                descent_all_axis(0)

        return total_numel < self.stop_numel

    def tune_multibuffer(self):
        new_cfg = []
        for self_config in self.configs:
            self_config.kwargs['multibuffer'] = False
            config_copied = copy.deepcopy(self_config)
            config_copied.kwargs['multibuffer'] = True
            new_cfg.append(config_copied)
        self.configs.extend(new_cfg)

    def tune_simt_num_warps(self, tune_num_warps_list=None):
        num_warps_list = num_warps_list if tune_num_warps_list else [8, 16, 32, 64]
        configs_without_num_warps = copy.deepcopy(self.configs)
        self.configs = []
        for self_config in configs_without_num_warps:
            for cfg_num_warps in num_warps_list:
                new_cfg = copy.deepcopy(self_config)
                new_cfg.num_warps = cfg_num_warps
                self.configs.append(new_cfg)

    def add_extra_options(self):
        if self.npu_kernel_type != NPUKernelType.SIMT_ONLY:
            self.tune_multibuffer()
        if self.npu_kernel_type == NPUKernelType.SIMT_ONLY:
            self.tune_simt_num_warps()

    def set_kernel_type(self, npu_kernel_type):
        self.npu_kernel_type = npu_kernel_type

    def _descend_split_tiling_dense(self):
        self.reset_configs()
        tiling_not_low_dims = [x for x in self.tiling_axis if x not in self.low_dims]

        def descend_split_axis():

            for axis_index in range(len(self.split_axis)):
                if self.descend_split_axis_inner(axis_index):
                    return True

            total = self.calculate_total_numel()
            return total <= self.stop_numel

        def desceond_tiling_not_low_dims():
            for axis in tiling_not_low_dims:
                if self.axis_name[axis][0] == "r" and self.persistent_reduction:
                    continue
                if axis in self.no_loop_axis:
                    continue

                if self.descend_tiling_axis(axis):
                    return True
            total = self.calculate_total_numel()
            return total <= self.stop_numel

        while True:
            # descend split axis
            if descend_split_axis():
                break
            if len(self.candidate_blocks) > 0:
                self.sub_blocks = list(self.candidate_blocks[0])
            # descend tiling but not low dims
            if desceond_tiling_not_low_dims():
                break
                # descend low dims, need to descend all axis at the same time
            self.descend_all_low_dims()
            break
        self.add_extra_options()
        # do config filter for simt kernel, if there're configs with 0 remain programs others can be dropped because:
        # 1. for simt kernel, numels do not need to too detailed tiling
        # 2. for kernel, loop with no mask which means numel can be divisible by tiling blocksub is preferrable
        if self.npu_kernel_type == NPUKernelType.SIMT_ONLY and len(self.configs) > 0:
            ranked_configs = sorted(
                (
                    (self.cal_cfg_remain_programs(conf.kwargs), conf)
                    for conf in self.configs
                ),
                key=lambda item: item[0],
            )
            self.configs = [conf for _, conf in ranked_configs]
            if ranked_configs[0][0] == 0:
                split_index = len(ranked_configs)
                for i, (remain_programs, _) in enumerate(ranked_configs):
                    if remain_programs != 0:
                        split_index = i
                        break
                self.configs = [conf for _, conf in ranked_configs[:split_index]]
        return self.configs

    def descend_split_tiling(self):
        # Probing wrapper: run the original dense ladder end-to-end first.
        # Enumeration itself is cheap; the real cost of a large search sits in
        # compiling and benchmarking every config downstream. Only when the
        # exact count exceeds a structure-derived budget is the unified
        # (power-of-2 + divisor) ladder swapped in and the search re-run.
        if getattr(self, "use_divisor_ladder", False):
            return self._descend_split_tiling_dense()
        configs = self._descend_split_tiling_dense()
        num_split = self.split_axis_num
        num_tiling = len(self.real_tiling_axis)
        if num_split + num_tiling < 2:
            return configs

        # Dynamic budget derived from the descent structure:
        #  - every split axis caches up to 3 candidates (candidate_blocks cap
        #    in descend_split_axis_inner) and each candidate re-runs the whole
        #    tiling enumeration, so a split axis multiplies the search (~x3)
        #  - every tiling axis multiplies by its ladder length; the unified
        #    ladder yields about log2(extent) rungs per axis, so 12 rungs is
        #    roughly twice the unified density per tiling axis
        #  - add_extra_options expands every config by kernel type:
        #    tune_multibuffer duplicates (x2) for SIMD, tune_simt_num_warps
        #    rebuilds with 4 num_warps choices (x4) for SIMT_ONLY
        from .triton_utils import NPUKernelType
        extra = 4 if self.npu_kernel_type == NPUKernelType.SIMT_ONLY else 2
        split_axis_candidate_cap = 3
        tiling_axis_ladder_rungs = 12
        budget = (
            extra
            * (split_axis_candidate_cap ** num_split)
            * (tiling_axis_ladder_rungs ** num_tiling)
        )
        if len(configs) > budget:
            self.use_divisor_ladder = True
            configs = self._descend_split_tiling_dense()
        return configs
