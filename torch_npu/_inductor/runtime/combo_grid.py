"""Host launch grid and Triton dispatch for a sequence of planned NPU kernels."""

from torch._inductor.runtime.triton_heuristics import (
    SequentialComboKernelGrid as BaseSequentialComboKernelGrid,
)


def _program_count(extent, block, mode="python"):
    if block is None or block == 1:
        return extent
    if isinstance(extent, int) and isinstance(block, int):
        return -(-extent // block)
    # tl.cdiv adds block - 1 before division, which can overflow a valid
    # int32 extent. Both operands are nonnegative and block is positive.
    div = "/" if mode == "cpp" else "//"
    return f"(({extent} {div} {block}) + ({extent} % {block} != 0))"


class SequentialComboKernelGrid(BaseSequentialComboKernelGrid):
    """Flatten NPU subkernel split axes onto the single combo launch dimension."""

    def generate(self, meta, is_lazy=False):
        combo = self.inductor_meta["combo_grid_meta"]
        if "subkernel_grids" in combo:
            grids = [
                self.product([_program_count(n, meta.get(b, b), self.mode) for n, b in axes])
                if axes else 1 for axes in combo["subkernel_grids"]
            ]
            selected = meta.get("NPU_SUBKERNEL", -1)
            self.x_grid = grids[selected] if selected >= 0 else self.summation(grids)
            self.y_grid = self.z_grid = 1
            return
        if "split_numels" not in combo:
            return super().generate(meta, is_lazy=is_lazy)
        block = combo["split_block"]
        block_value = meta.get(block, meta.get("XBLOCK", block)) if is_lazy else meta.get(block, block)
        self.x_grid = self.summation(
            [
                1 if no_split else self.ceildiv(numel, block_value)
                for numel, no_split in zip(combo["split_numels"], combo["no_split"])
            ]
        )
        self.y_grid = 1
        self.z_grid = 1


class SequentialComboDispatch:
    grid_expr = SequentialComboKernelGrid
    local_pids = ("combo_pid_0", "combo_pid_1", "combo_pid_2")

    @classmethod
    def pid_cache(cls):
        return {f"tl.program_id({dim})": pid for dim, pid in enumerate(cls.local_pids)}

    @classmethod
    def codegen_pid_range(cls, kernel, num, code):
        grids = kernel.inductor_meta["combo_grid_meta"]["subkernel_grids"]
        if num == 0:
            for index, axes in enumerate(grids):
                programs = " * ".join(str(_program_count(n, b)) for n, b in axes) or "1"
                previous = f"num_blocks_{index - 1} + " if index else ""
                code.writeline(f"num_blocks_{index} = {previous}{programs}")

        prefix = "if" if num == 0 else "elif"
        offset = f"pid - num_blocks_{num - 1}" if num else "pid"
        code.writeline(f"{prefix} pid < num_blocks_{num}:")
        with code.indent():
            code.writeline(f"pid_offset = {offset}")

    @classmethod
    def codegen_local_pids(cls, code, axes):
        for dim, (extent, block) in enumerate(axes):
            pid = cls.local_pids[dim]
            if dim == len(axes) - 1:
                code.writeline(f"{pid} = pid_offset")
            else:
                programs = _program_count(extent, block)
                code.writeline(f"{pid} = pid_offset % {programs}")
                code.writeline(f"pid_offset = pid_offset // {programs}")
