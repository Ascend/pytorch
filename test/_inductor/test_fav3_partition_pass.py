"""Unit tests for FA v3 dropout ACLGraph partition and npugraphs skip on SoCs >= Ascend950."""

import unittest
from unittest import mock

import torch
import torch.fx as fx
import torch._inductor.config as inductor_config

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
import torch_npu._inductor.config as npu_config
from torch_npu._inductor.fx_passes import _proxy_ops, fav3_partition_pass
from torch_npu.utils import _graph_tree


def _make_fav3_graph(target, *, input_layout="BNSD", keep_prob=0.9, positional=False):
    graph = fx.Graph()
    q = graph.placeholder("q")
    k = graph.placeholder("k")
    v = graph.placeholder("v")
    if target is torch.ops.npu.npu_fusion_attention_v3.default:
        if positional:
            out = graph.call_function(
                target,
                args=(q, k, v, 4, input_layout, None, None, None, 1.0, keep_prob),
            )
        else:
            out = graph.call_function(
                target,
                args=(q, k, v, 4, input_layout),
                kwargs={"keep_prob": keep_prob},
            )
    else:
        dy = graph.placeholder("dy")
        out = graph.call_function(
            target,
            args=(q, k, v, dy, 4, input_layout),
            kwargs={"keep_prob": keep_prob},
        )
    graph.output(out)
    return fx.GraphModule(torch.nn.Module(), graph)


class TestFav3DropoutPartition(unittest.TestCase):
    def _run_partition_pass(self, gm, *, is_gte_950, cudagraphs=True, cann_ge_9_1=True):
        with (
            mock.patch.object(npu_config, "is_ascend950", is_gte_950),
            mock.patch.object(inductor_config.triton, "cudagraphs", cudagraphs),
            mock.patch.object(fav3_partition_pass, "_CANN_GE_9_1", cann_ge_9_1),
        ):
            fav3_partition_pass._FAV3_PMP.apply(gm.graph)
        return [n.target for n in gm.graph.nodes if n.op == "call_function"]

    def test_gte_950_dropout_partitions_all_layouts(self):
        for target in (
            torch.ops.npu.npu_fusion_attention_v3.default,
            torch.ops.npu.npu_fusion_attention_grad_v3.default,
        ):
            proxy = _proxy_ops.PROXY_TARGETS[target]
            for layout in ("BNSD", "BSH", "SBH", "BSND", "TND"):
                gm = _make_fav3_graph(target, input_layout=layout, keep_prob=0.9)
                targets = self._run_partition_pass(gm, is_gte_950=True)
                self.assertEqual(
                    targets, [proxy], f"Expected proxy for {target} layout={layout}"
                )

    def test_gte_950_dropout_positional_args_partitions(self):
        target = torch.ops.npu.npu_fusion_attention_v3.default
        gm = _make_fav3_graph(target, input_layout="BNSD", keep_prob=0.9, positional=True)
        targets = self._run_partition_pass(gm, is_gte_950=True)
        self.assertEqual(targets, [_proxy_ops.PROXY_TARGETS[target]])

    def test_gte_950_no_dropout_stays_captured(self):
        for target in (
            torch.ops.npu.npu_fusion_attention_v3.default,
            torch.ops.npu.npu_fusion_attention_grad_v3.default,
        ):
            for layout in ("BNSD", "BSH", "SBH", "BSND"):
                gm = _make_fav3_graph(target, input_layout=layout, keep_prob=1.0)
                targets = self._run_partition_pass(gm, is_gte_950=True)
                self.assertEqual(
                    targets, [target], f"keep_prob=1.0 should not partition ({layout})"
                )

    def test_lt_950_non_tnd_dropout_unchanged(self):
        for target in (
            torch.ops.npu.npu_fusion_attention_v3.default,
            torch.ops.npu.npu_fusion_attention_grad_v3.default,
        ):
            gm_bnsd = _make_fav3_graph(target, input_layout="BNSD", keep_prob=0.9)
            self.assertEqual(self._run_partition_pass(gm_bnsd, is_gte_950=False), [target])

            gm_tnd = _make_fav3_graph(target, input_layout="TND", keep_prob=0.9)
            self.assertEqual(
                self._run_partition_pass(gm_tnd, is_gte_950=False),
                [_proxy_ops.PROXY_TARGETS[target]],
            )

            gm_tnd_old_cann = _make_fav3_graph(target, input_layout="TND", keep_prob=1.0)
            self.assertEqual(
                self._run_partition_pass(gm_tnd_old_cann, is_gte_950=False, cann_ge_9_1=False),
                [_proxy_ops.PROXY_TARGETS[target]],
            )

    def test_cudagraphs_disabled_early_out(self):
        target = torch.ops.npu.npu_fusion_attention_v3.default
        gm = _make_fav3_graph(target, input_layout="BNSD", keep_prob=0.9)
        targets = self._run_partition_pass(gm, is_gte_950=True, cudagraphs=False)
        self.assertEqual(targets, [target])

    def test_npugraphs_skip_check_by_soc_version(self):
        for target in (
            torch.ops.npu.npu_fusion_attention_v3.default,
            torch.ops.npu.npu_fusion_attention_grad_v3.default,
        ):
            gm_drop = _make_fav3_graph(target, input_layout="BNSD", keep_prob=0.9)
            gm_nodrop = _make_fav3_graph(target, input_layout="BNSD", keep_prob=1.0)
            with mock.patch.object(npu_config, "is_ascend950", True):
                skip_msg = _graph_tree._check_fav3_dropout_skip(gm_drop)
                self.assertIsNotNone(skip_msg)
                self.assertIn("keep_prob=0.9 < 1.0", skip_msg)
                self.assertIn("soc_version >= Ascend950", skip_msg)
                self.assertIsNone(_graph_tree._check_fav3_dropout_skip(gm_nodrop))

            with mock.patch.object(npu_config, "is_ascend950", False):
                self.assertIsNone(_graph_tree._check_fav3_dropout_skip(gm_drop))


if __name__ == "__main__":
    unittest.main()
