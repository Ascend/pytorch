# Copyright (c) 2026 Huawei Technologies Co., Ltd
# All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Add validation cases for torch.distributed.distributed_c10d.BackendConfig on NPU:
1. PyTorch community exercises BackendConfig only indirectly (through
   init_process_group / new_group fixtures) and never with the "npu:hccl"
   pair or with the "undefined" accelerator probe resolved by a third-party
   backend, so this file is added.
2. This file validates BackendConfig construction for single names,
   "device:backend" strings, the "undefined" branch, the hccl registration
   contract it relies on, error paths, and an end-to-end process group
   (extendable).
"""

import os
import tempfile
from unittest import mock

import torch
import torch.distributed as dist
from torch.distributed.distributed_c10d import Backend, BackendConfig
from torch.testing._internal.common_utils import TestCase, run_tests

device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"
HCCL = "hccl"


def _has_hccl():
    return HCCL in Backend.backend_list


# BackendConfig's "undefined" branch calls
# torch.accelerator.current_accelerator(check_available=True) in this torch
# version. The helper narrows a patch.context to just that call.
def _accelerator_probe_patch(device):
    return mock.patch(
        "torch.accelerator.current_accelerator", return_value=torch.device(device)
    )


class TestBackendConfig(TestCase):
    def _require_hccl(self):
        """Skip on non-NPU hosts, fail loudly when the NPU registration is broken."""
        if _has_hccl():
            return
        if device_type == "npu":
            self.fail(
                "device_type is 'npu' but the hccl backend is not registered; "
                "the NPU backend registration is broken in this environment"
            )
        self.skipTest("hccl backend is not registered in this environment")

    def test_single_backend_expands_capability(self):
        """A bare backend name expands over Backend.backend_capability."""
        checked = []
        for name in list(Backend.backend_list):
            # "undefined" is the lazy-init sentinel, "fake" capability is
            # rewritten by the test harness; both are covered elsewhere.
            if name in (Backend.UNDEFINED, "fake"):
                continue
            expected = dict.fromkeys(Backend.backend_capability[name], name)
            config = BackendConfig(name)
            self.assertEqual(config.get_device_backend_map(), expected)
            self.assertEqual(
                str(config),
                ",".join("{}:{}".format(dev, name) for dev in expected),
            )
            checked.append(name)
        self.assertTrue(checked, "no builtin backend available to validate")

    def test_hccl_registration_contract(self):
        """The npu/hccl registration BackendConfig relies on must be intact."""
        self._require_hccl()
        self.assertEqual(Backend.backend_capability[HCCL], ["npu"])
        self.assertEqual(Backend.default_device_backend_map["npu"], HCCL)
        self.assertEqual(
            Backend.backend_type_map[HCCL], dist.ProcessGroup.BackendType.CUSTOM
        )

    def test_hccl_single_name(self):
        """'hccl' / 'HCCL' / Backend.HCCL all resolve to {'npu': 'hccl'}."""
        self._require_hccl()
        for form in (HCCL, HCCL.upper(), "Hccl", Backend.HCCL):
            with self.subTest(form=form):
                config = BackendConfig(form)
                self.assertEqual(config.get_device_backend_map(), {"npu": HCCL})
                self.assertEqual(str(config), "npu:hccl")

    def test_device_backend_pairs(self):
        """'device:backend' strings are parsed pair by pair, order kept."""
        cases = [
            ("cpu:gloo", {"cpu": "gloo"}),
            ("cpu:gloo,cuda:nccl", {"cpu": "gloo", "cuda": "nccl"}),
            ("cuda:nccl,cpu:gloo", {"cuda": "nccl", "cpu": "gloo"}),
        ]
        if _has_hccl():
            cases.append(("npu:hccl", {"npu": HCCL}))
        for backend_str, expected in cases:
            with self.subTest(backend_str=backend_str):
                config = BackendConfig(backend_str)
                self.assertEqual(config.get_device_backend_map(), expected)
                # __repr__ keeps the order the devices were named in
                self.assertEqual(str(config), backend_str)

    def test_mixed_pair_with_accelerator_backend(self):
        """A host+accelerator pair keeps both entries and their order."""
        self._require_hccl()
        for backend_str in ("cpu:gloo,npu:hccl", "npu:hccl,cpu:gloo"):
            with self.subTest(backend_str=backend_str):
                config = BackendConfig(backend_str)
                self.assertEqual(
                    config.get_device_backend_map(),
                    {"cpu": "gloo", "npu": HCCL}
                    if backend_str.startswith("cpu")
                    else {"npu": HCCL, "cpu": "gloo"},
                )
                self.assertEqual(str(config), backend_str)

    def test_case_normalization(self):
        """Mixed case input is normalized to lowercase device/backend keys."""
        self._require_hccl()
        config = BackendConfig("CPU:GLOO,NPU:HCCL")
        self.assertEqual(config.get_device_backend_map(), {"cpu": "gloo", "npu": HCCL})
        self.assertEqual(str(config), "cpu:gloo,npu:hccl")

    def test_undefined_uses_accelerator_default(self):
        """'undefined' probes the accelerator and looks up its default backend."""
        for device, expected_backend in (
            ("npu", HCCL),
            ("cpu", Backend.GLOO),
        ):
            if device == "npu" and not _has_hccl():
                continue
            with self.subTest(device=device):
                with _accelerator_probe_patch(device):
                    config = BackendConfig(Backend.UNDEFINED)
                self.assertEqual(
                    config.get_device_backend_map(), {device: expected_backend}
                )
                self.assertEqual(str(config), "{}:{}".format(device, expected_backend))

    def test_undefined_raises_without_default_backend(self):
        """An accelerator without a default backend must raise a clear error."""
        # An empty default map makes the lookup fail for whatever device the
        # probe reports, so the test does not depend on the host's hardware.
        with _accelerator_probe_patch("cpu"), mock.patch.object(
            Backend, "default_device_backend_map", {}
        ):
            with self.assertRaisesRegex(ValueError, "We detected accelerator"):
                BackendConfig(Backend.UNDEFINED)

    def test_get_device_backend_map_is_live_dict(self):
        """The accessor exposes the instance dict, with str keys and values."""
        config = BackendConfig("cpu:gloo,cuda:nccl")
        backend_map = config.get_device_backend_map()
        self.assertIs(backend_map, config.device_backend_map)
        self.assertTrue(all(isinstance(k, str) for k in backend_map))
        self.assertTrue(all(isinstance(v, str) for v in backend_map.values()))

    def test_repr_round_trip(self):
        """str(config) fed back in yields the same map."""
        for backend_str in ("cpu:gloo,cuda:nccl", "cpu:gloo,npu:hccl"):
            if "hccl" in backend_str and not _has_hccl():
                continue
            with self.subTest(backend_str=backend_str):
                first = BackendConfig(backend_str)
                second = BackendConfig(str(first))
                self.assertEqual(
                    first.get_device_backend_map(), second.get_device_backend_map()
                )

    def test_invalid_backend_string_raises(self):
        """Malformed backend strings raise ValueError."""
        invalid = [
            "cpu:gloo,cuda:nccl,",           # trailing comma
            "cpu:gloo,cuda:nccl,cpu:dummy",  # duplicate device
            "cpu:gloo:extra",                # more than one colon
        ]
        for backend_str in invalid:
            with self.subTest(backend_str=backend_str):
                with self.assertRaises(ValueError):
                    BackendConfig(backend_str)

    def test_unknown_backend_warns(self):
        """An unregistered name warns and falls back to the assumed devices."""
        name = "bc_verify_unknown_backend"
        with self.assertWarnsRegex(UserWarning, "Device capability"):
            config = BackendConfig(name)
        backend_map = config.get_device_backend_map()
        self.assertEqual(set(backend_map.values()), {name})
        # torch 2.14 assumes "cpu" plus the current accelerator
        self.assertEqual(set(backend_map), {"cpu", device_type})
        # the construction must not register the name as a side effect
        self.assertNotIn(name, Backend.backend_list)

    def test_unknown_device_name_kept_verbatim(self):
        """An unknown device name is recorded as-is; its validation is deferred.

        BackendConfig performs no device-name validation in the
        "device:backend" branch in any supported torch version (2.10 - 2.14):
        the pair is stored verbatim, the name never enters the device/backend
        registry, and rejecting it is left to the process-group creation path.
        This pins that contract instead of the friendlier behaviour one might
        assume (aliasing the name to a known device, or raising here).
        """
        unknown_device = "bc_verify_unknown_device"
        backend_str = "{}:gloo".format(unknown_device)
        self.assertNotIn(unknown_device, Backend.default_device_backend_map)

        config = BackendConfig(backend_str)
        # recorded verbatim, not folded into any known device type
        self.assertEqual(config.get_device_backend_map(), {unknown_device: "gloo"})
        self.assertEqual(str(config), backend_str)
        # constructing must not register the device as a side effect
        self.assertNotIn(unknown_device, Backend.default_device_backend_map)

        # device names are normalized exactly like backend names
        self.assertEqual(
            str(BackendConfig("{}:GLOO".format(unknown_device.upper()))), backend_str
        )

        # an unknown device coexists with a known one and keeps the written order
        mixed_str = "cpu:gloo,{}:gloo".format(unknown_device)
        self.assertEqual(
            BackendConfig(mixed_str).get_device_backend_map(),
            {"cpu": "gloo", unknown_device: "gloo"},
        )
        self.assertEqual(str(BackendConfig(mixed_str)), mixed_str)

    def test_init_process_group_records_backend_config(self):
        """End to end: the created group reports the same device:backend map."""
        acc_backend = "hccl" if _has_hccl() else "gloo"
        backend_str = "{}:{}".format(device_type, acc_backend)
        if device_type == "npu":
            self._require_hccl()
        handle, store_path = tempfile.mkstemp()
        os.close(handle)
        try:
            dist.init_process_group(
                backend_str,
                store=dist.FileStore(store_path, 1),
                rank=0,
                world_size=1,
            )
            # get_backend_config() is str(BackendConfig(...)) recorded at init
            self.assertEqual(dist.get_backend_config(), backend_str)
            # get_backend() echoes the requested string (device form included)
            self.assertIn(dist.get_backend(), (backend_str, acc_backend))
            self.assertEqual(dist.get_rank(), 0)
            self.assertEqual(dist.get_world_size(), 1)
            tensor = torch.ones(4, 4).to(device_type)
            dist.all_reduce(tensor)
            self.assertEqual(float(tensor.sum()), 16.0)
            dist.barrier()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
            if os.path.exists(store_path):
                os.remove(store_path)

    def test_init_process_group_with_single_backend_name(self):
        """End to end: a bare backend name is recorded as device:backend."""
        acc_backend = "hccl" if _has_hccl() else "gloo"
        if device_type == "npu":
            self._require_hccl()
        # A bare name expands over backend_capability, so the recorded config
        # is the expansion, not the name. Assert the wiring, not the expansion
        # (the expansion itself is covered by the unit tests above).
        expected = str(BackendConfig(acc_backend))
        handle, store_path = tempfile.mkstemp()
        os.close(handle)
        try:
            dist.init_process_group(
                acc_backend,
                store=dist.FileStore(store_path, 1),
                rank=0,
                world_size=1,
            )
            self.assertEqual(dist.get_backend_config(), expected)
            self.assertIn(acc_backend, dist.get_backend_config())
            self.assertEqual(dist.get_backend(), acc_backend)
            tensor = torch.full((2, 2), 2.0).to(device_type)
            dist.all_reduce(tensor)
            self.assertEqual(float(tensor.sum()), 8.0)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
            if os.path.exists(store_path):
                os.remove(store_path)


if __name__ == "__main__":
    run_tests()
