import torch
import torch_npu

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
    def test_generator(self):
        g_npu = torch.Generator(device=device)
        print(g_npu.device)
        self.assertExpectedInline(str(g_npu.device), '''npu:0''')

    def test_default_generator(self):
        output = torch.default_generator
        print(output)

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
        torch.npu.manual_seed(1234)
        expected_seed = torch.npu.initial_seed()
        self.assertEqual(expected_seed, 1234)
        try:
            # a custom Generator must not disturb the default one
            torch.Generator(device=device).seed()

            self.assertEqual(torch.npu.initial_seed(), expected_seed)
        finally:
            torch.npu.manual_seed(expected_seed)


if __name__ == "__main__":
    run_tests()
