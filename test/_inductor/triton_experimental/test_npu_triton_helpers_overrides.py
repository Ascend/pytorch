# Copyright (c) 2026, Huawei Technologies Co., Ltd
"""Pin the shadowing surface of ``npu_triton_helpers``.

The module binds NPU variants of a few upstream Triton helpers and forwards
every other attribute to ``torch._inductor.runtime.triton_helpers`` through a
module-level ``__getattr__``. That forward is silent: if one of the NPU
bindings is renamed or removed, attribute lookup keeps working and resolves to
upstream's implementation instead, changing emitted kernel semantics with no
import error and no call-site error.

These tests compare the declared tuple with the module's actual contents in
both directions, so such a drift fails here rather than in generated code.
They only import modules and need no NPU.
"""

import unittest


class TestNpuTritonHelpersOverrides(unittest.TestCase):
    def _modules(self):
        import torch_npu  # noqa: F401
        from torch._inductor.runtime import triton_helpers as upstream
        from torch_npu._inductor.triton_experimental import (
            npu_triton_helpers as npu_helpers,
        )

        return npu_helpers, upstream

    def test_declared_tuple_matches_module_contents(self):
        npu_helpers, upstream = self._modules()
        declared = set(npu_helpers._NPU_SHADOWED_UPSTREAM_NAMES)

        # Every declared name must still be bound here. A rename drops the
        # name from the module while attribute lookup silently falls through
        # to upstream, so this direction is what catches the rename.
        missing = sorted(
            name for name in declared
            if name not in vars(npu_helpers) or not callable(vars(npu_helpers)[name])
        )
        self.assertEqual(
            missing,
            [],
            f"declared but no longer bound in npu_triton_helpers: {missing}. "
            "Lookups for these now fall through to upstream.",
        )

        # And every name bound here that upstream also defines must be
        # declared, so a new shadowing binding cannot be added unannounced.
        actual = {
            name
            for name, value in vars(npu_helpers).items()
            if not name.startswith("__")
            and callable(value)
            and hasattr(upstream, name)
        }
        # Some supported upstream versions have not introduced every helper
        # yet. The declarations still require all local bindings above, while
        # only existing upstream names can be shadowed on this version.
        expected = {name for name in declared if hasattr(upstream, name)}
        self.assertEqual(
            sorted(actual),
            sorted(expected),
            "npu_triton_helpers shadows a different set of upstream names "
            "than _NPU_SHADOWED_UPSTREAM_NAMES declares",
        )

    def test_forward_reaches_upstream_for_undeclared_names(self):
        npu_helpers, upstream = self._modules()

        # A name upstream defines and this module does not bind must resolve
        # through the forward to upstream's own object.
        forwarded = [
            name
            for name in dir(upstream)
            if not name.startswith("__")
            and callable(getattr(upstream, name, None))
            and name not in vars(npu_helpers)
        ]
        self.assertTrue(
            forwarded, "expected at least one upstream-only helper to forward"
        )
        probe = forwarded[0]
        self.assertIs(getattr(npu_helpers, probe), getattr(upstream, probe))

        # An unknown name must still raise, not return None.
        with self.assertRaises(AttributeError):
            npu_helpers._npu_name_that_does_not_exist_anywhere

    def test_import_does_not_mutate_upstream_triton_helpers(self):
        npu_helpers, upstream = self._modules()
        declared = set(npu_helpers._NPU_SHADOWED_UPSTREAM_NAMES) - {
            "promote_to_tensor"
        }

        for name in sorted(declared):
            if hasattr(upstream, name):
                self.assertIsNot(
                    getattr(upstream, name),
                    getattr(npu_helpers, name),
                    f"npu_triton_helpers mutated upstream triton_helpers.{name}",
                )

        polluted = []
        for name, value in vars(upstream).items():
            if name.startswith("__"):
                continue
            target = getattr(value, "fn", value)
            mod = getattr(target, "__module__", "")
            if isinstance(mod, str) and mod.startswith("torch_npu."):
                polluted.append((name, mod))
        self.assertEqual(
            polluted,
            [],
            f"upstream triton_helpers contains torch_npu objects: {polluted}",
        )


if __name__ == "__main__":
    unittest.main()
