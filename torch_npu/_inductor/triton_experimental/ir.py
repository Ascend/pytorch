# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
from torch._inductor.dtype_propagation import DtypePropagationOpsHandler
from torch._inductor.ops_handler import OpsHandler
from torch._inductor.shape_propagation import ShapePropagationOpsHandler
from torch._inductor.virtualized import V


def _index_select_op(self, src_name, weight_index, indirect_var, set_indirect, bound):
    return self._default(
        "index_select",
        (src_name, weight_index, indirect_var, set_indirect, bound),
        {},
    )


OpsHandler.index_select = _index_select_op


def _index_select_dtype(src_name, weight_index, indirect_var, set_indirect, bound):
    return V.graph.get_dtype(src_name)


def _index_select_shape(src_name, weight_index, indirect_var, set_indirect, bound):
    return getattr(indirect_var, "shape", None)


DtypePropagationOpsHandler.index_select = staticmethod(_index_select_dtype)
ShapePropagationOpsHandler.index_select = staticmethod(_index_select_shape)
