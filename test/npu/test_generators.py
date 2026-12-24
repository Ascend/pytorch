# Copyright (c) 2026 Huawei Technologies Co., Ltd
# All rights reserved.
#
# Licensed under the BSD 3-Clause License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Add NPU coverage for torch.Generator APIs:
1. PyTorch community lacks sufficient and direct NPU validations for
   torch.Generator.initial_seed and torch.Generator.get_state, so this
   file is added.
2. This file validates torch.Generator.initial_seed() / seed() /
   manual_seed() / get_state() on NPU (extendable).
"""

import torch

from torch_npu.testing.testcase import TestCase, run_tests

device = 'npu:0'
torch.npu.set_device(device)


def get_npu_type(type_name):
    if isinstance(type_name, type):
        type_name = '{}.{}'.format(type_name.__module__, type_name.__name__)
    module, name = type_name.rsplit('.', 1)
    assert module == 'torch'
    return getattr(torch.npu, name)


class TestGenerators(TestCase):
    def test_generator_get_state(self):
        generator = torch.Generator(device=device)
        generator.manual_seed(1234)
        state = generator.get_state()
        expected = torch.rand(8, device=device, generator=generator)
        generator.set_state(state)
        actual = torch.rand(8, device=device, generator=generator)

        self.assertEqual(state.device.type, "cpu")
        self.assertEqual(state.dtype, torch.uint8)
        self.assertGreater(state.numel(), 0)
        self.assertEqual(actual, expected)

    def test_generator(self):
        g_npu = torch.Generator(device=device)
        print(g_npu.device)
        self.assertExpectedInline(str(g_npu.device), '''npu:0''')

    def test_default_generator(self):
        output = torch.default_generator
        print(output)

    def test_generator_initial_seed_manual_seed_values(self):
        generator = torch.Generator(device=device)
        max_int64 = 0x7FFF_FFFF_FFFF_FFFF
        min_int64 = -max_int64 - 1
        max_uint64 = 0xFFFF_FFFF_FFFF_FFFF
        # manual_seed accepts [min_int64, max_uint64]; negatives wrap into uint64
        test_cases = [
            (0, 0),
            (max_int64, max_int64),
            (max_int64 + 1, max_int64 + 1),
            (max_uint64, max_uint64),
            (-1, max_uint64),
            (min_int64, max_int64 + 1),
        ]

        for seed, expected_seed in test_cases:
            with self.subTest(seed=seed):
                generator.manual_seed(seed)
                self.assertEqual(generator.initial_seed(), expected_seed)

    def test_generator_initial_seed_after_random_generation(self):
        generator = torch.Generator(device=device)
        expected_seed = 12345
        generator.manual_seed(expected_seed)

        torch.rand(8, device=device, generator=generator)

        self.assertEqual(generator.initial_seed(), expected_seed)

    def test_generator_initial_seed_after_seed(self):
        generator = torch.Generator(device=device)

        seed = generator.seed()

        self.assertEqual(generator.initial_seed(), seed)

    def test_generator_seed_returns_uint64(self):
        max_uint64 = 0xFFFF_FFFF_FFFF_FFFF
        generator = torch.Generator(device=device)

        # Every call returns a uint64 and reseeds the generator with that value.
        # No assertion is made on whether consecutive seeds differ: seed() is
        # not required to guarantee distinct values, and asserting it would
        # turn a random coincidence into a flaky failure.
        for _ in range(5):
            seed = generator.seed()
            self.assertIsInstance(seed, int)
            self.assertGreaterEqual(seed, 0)
            self.assertLessEqual(seed, max_uint64)
            self.assertEqual(generator.initial_seed(), seed)

        # seed() takes no argument
        self.assertRaises(TypeError, lambda: generator.seed(0))
        self.assertRaises(TypeError, lambda: generator.seed(seed=0))

    def test_generator_seed_reseeds_stream(self):
        generator = torch.Generator(device=device)
        generator.manual_seed(1234)
        before = torch.rand(8, device=device, generator=generator)

        seed = generator.seed()
        after = torch.rand(8, device=device, generator=generator)

        # seed() reseeds the generator with the value it returns, so the samples
        # drawn afterwards come from the stream that starts at `seed`, not from a
        # continuation of the stream started by manual_seed(1234) above.
        #
        # `seed` comes from the same random source as any other seed and is not
        # checked against 1234, so the two can coincide with a probability on the
        # order of 2^-53. In that case `after` would replay `before` and the check
        # below would fail. Upstream torch behaves the same way, so such a
        # collision is treated as negligible rather than defended against.
        self.assertFalse(torch.equal(before, after))
        self.assertEqual(generator.initial_seed(), seed)

        # a fresh generator seeded with the returned value replays exactly the
        # samples taken after the seed() call
        reference_generator = torch.Generator(device=device)
        reference_generator.manual_seed(seed)
        reference = torch.rand(8, device=device, generator=reference_generator)
        self.assertTrue(torch.equal(after, reference))

    def test_generator_seed_offset_reset(self):
        generator = torch.Generator(device=device)
        if not hasattr(generator, "set_offset") or not hasattr(generator, "get_offset"):
            self.skipTest("Generator.set_offset()/get_offset() not available in this version")
        generator.manual_seed(1234)
        generator.set_offset(100)
        self.assertEqual(generator.get_offset(), 100)

        # set_current_seed() resets the philox offset together with the seed
        generator.seed()
        self.assertEqual(generator.get_offset(), 0)

    def test_generator_seed_keeps_default_generator(self):
        state = torch.npu.get_rng_state(device)
        self.addCleanup(torch.npu.set_rng_state, state, device)

        # a custom Generator must not disturb the default one
        torch.Generator(device=device).seed()

        self.assertEqual(torch.npu.get_rng_state(device), state)


if __name__ == "__main__":
    run_tests()
