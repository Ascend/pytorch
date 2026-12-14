import json
import os
import math
import subprocess
import sys
import textwrap
import torch
import torch_npu

import torch_npu.npu.utils as utils

from torch_npu.testing.testcase import TestCase, run_tests


# Capability fallback messages printed when a feature cannot be enabled on this device.
_PAGE_SIZE_1G_FALLBACK = "The application for 1G large-page physical memory failed."
_PINNED_FALLBACKS = (
    "pinned_mem_register setting failure, the current cann version or driver version "
    "does not support this feature",
    "The pinned_mem_register configuration does not take effect",
)
_PIN_MEMORY_EXPANDABLE_FALLBACK = "m_pin_memory_expandable_segments setting failure"


class _AllocConfTestCase(TestCase):
    """Shared helper to run a child process with one PYTORCH_NPU_ALLOC_CONF value."""

    _DEFAULT_ALLOC_SCRIPT = """\
        import torch
        import torch_npu
        from torch_npu.testing.common_utils import set_npu_device

        set_npu_device()
        x = torch.rand(512, 1024, device="npu", dtype=torch.float32)
        y = x + 1
        torch.npu.synchronize()
        print("allocated_bytes:", torch.npu.memory_allocated())
        """

    def _run_alloc_conf_subprocess(self, alloc_conf, script=None, timeout=120, extra_env=None):
        # Run the script with only PYTORCH_NPU_ALLOC_CONF set to alloc_conf.
        env = os.environ.copy()
        env.pop("PYTORCH_ALLOC_CONF", None)
        env.pop("PYTORCH_NPU_ALLOC_CONF", None)
        # The child needs the caching allocator and the capability warnings that decide its
        # skip branch, so drop inherited switches that change either behavior.
        env.pop("PYTORCH_NO_NPU_MEMORY_CACHING", None)
        env.pop("TORCH_NPU_WARNING_DISABLE", None)
        env.pop("TORCH_NPU_DISABLED_WARNING", None)
        env["PYTORCH_NPU_ALLOC_CONF"] = alloc_conf
        if extra_env is not None:
            env.update(extra_env)
        return subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script or self._DEFAULT_ALLOC_SCRIPT)],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def _run_alloc_conf_json(self, alloc_conf, script, require_ok=True, extra_env=None, timeout=120):
        result = self._run_alloc_conf_subprocess(alloc_conf, script=script, extra_env=extra_env, timeout=timeout)
        payload = None
        for line in result.stdout.splitlines():
            if line.startswith("RESULT "):
                payload = json.loads(line[len("RESULT "):])
        if require_ok:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIsNotNone(
                payload, f"child produced no RESULT line.\nstdout: {result.stdout}\nstderr: {result.stderr}")
        return result, payload

    def _assert_expandable_segments(self, result, payload):
        # expandable_segments is a general capability: a fallback to False fails the case instead
        # of skipping it.
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(payload, result.stderr)
        self.assertTrue(
            payload["expandable_segments"],
            f"expandable_segments fell back to False: {result.stderr.strip()}")


class TestAllocator(_AllocConfTestCase):
    def test_huge_memory_alloc_20M(self):
        prev = torch_npu.npu.memory_allocated()
        a = torch.rand(1024 * 1024 * 40, dtype=torch.float32).npu()
        # 实际申请1G内存
        version = utils.get_cann_version(module="CANN")
        if (utils.get_soc_version() >= 260 and version >= "9.1.0"):
            self.assertEqual(torch_npu.npu.memory_allocated(), prev + math.ceil((4 * 40 * 1024 * 1024) / 512) * 512)
        else:
            self.assertEqual(torch_npu.npu.memory_allocated(),
                             prev + math.ceil((4 * 40 * 1024 * 1024 + 32) / 512) * 512)

    def test_huge_memory_alloc_512B(self):
        os.environ["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:False"
        prev = torch_npu.npu.memory_allocated()
        a = torch.rand(8 * 8 * 16, dtype=torch.float32).npu()  # 512B
        # 实际申请1M内存
        version = utils.get_cann_version(module="CANN")
        if (utils.get_soc_version() >= 260 and version >= "9.1.0"):
            self.assertEqual(torch_npu.npu.memory_allocated(), prev + math.ceil((8 * 8 * 16 * 4) / 512) * 512)
        else:
            self.assertEqual(torch_npu.npu.memory_allocated(), prev + math.ceil((8 * 8 * 16 * 4 + 32) / 512) * 512)

    def test_huge_memory_alloc_512B_by_vm(self):
        os.environ["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
        prev = torch_npu.npu.memory_allocated()
        a = torch.rand(8 * 8 * 16, dtype=torch.float32).npu()  # 512B
        # 实际申请1M内存
        version = utils.get_cann_version(module="CANN")
        if (utils.get_soc_version() >= 260 and version >= "9.1.0"):
            self.assertEqual(torch_npu.npu.memory_allocated(), prev + math.ceil((8 * 8 * 16 * 4) / 512) * 512)
        else:
            self.assertEqual(torch_npu.npu.memory_allocated(), prev + math.ceil((8 * 8 * 16 * 4 + 32) / 512) * 512)
        del os.environ["PYTORCH_NPU_ALLOC_CONF"]

    def test_max_non_split_rounding_mb(self):
        device = torch.device("npu")

        def get_reserved_memory():
            return torch.npu.memory_stats(device)["reserved_bytes.all.current"]

        def free_large_and_allocate_small(confg_str):
            # key: set max_split_size_mb and max_non_split_rounding_mb
            # testcase: set max_split_size_mb=50MB, max_non_split_rounding_mb=xxxMB
            torch.npu.memory._set_allocator_settings(confg_str)
            torch.npu.memory.empty_cache()
            torch.npu.synchronize()
            # 100M Tensor and 75M Tensor
            large_size = 100 * 1024 * 1024 // 4
            small_size = 75 * 1024 * 1024 // 4
            # 1. allocate 100MB(>50MB), then free
            large_tensor = torch.randn(large_size, device=device)
            torch.npu.synchronize()
            # free, but memory reserved
            del large_tensor
            torch.npu.synchronize()
            # 2. allocate 75MB(>50MB), 100-75=25MB > 20MB -> need align
            before_alloc = get_reserved_memory()
            small_tensor = torch.randn(small_size, device=device)
            torch.npu.synchronize()
            after_alloc = get_reserved_memory()
            allocated_mem = after_alloc - before_alloc
            # clean
            del small_tensor
            torch.npu.synchronize()
            torch.npu.memory.empty_cache()
            torch.npu.synchronize()
            return allocated_mem

        allocated_mem = free_large_and_allocate_small("max_split_size_mb:50,max_non_split_rounding_mb:20")
        # Expected value is equal 75M, but may have small fluctuation
        self.assertTrue(allocated_mem >= 70 * 1024 * 1024)

        allocated_mem = free_large_and_allocate_small("max_split_size_mb:50,max_non_split_rounding_mb:30")
        # Expected value is equal zero, but may have small fluctuation
        self.assertTrue(allocated_mem < 10 * 1024 * 1024)

    def test_release_lock_on_npumalloc(self):
        # Real testing is performance testing, which need dedicated machine
        # release_lock_on_npumalloc True should have equal or better performance than False
        # Here just function testing/ut
        set_config = True
        try:
            torch.npu.memory._set_allocator_settings("release_lock_on_npumalloc:True")
        except Exception as e:
            set_config = False
        self.assertTrue(set_config)

    def test_both_alloc_conf_envs_rejected(self):
        # PYTORCH_NPU_ALLOC_CONF and PYTORCH_ALLOC_CONF are mutually exclusive; the child
        # process must stop before running any allocation.
        result = self._run_alloc_conf_subprocess(
            "expandable_segments:False",
            extra_env={"PYTORCH_ALLOC_CONF": "expandable_segments:False"},
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Both PYTORCH_NPU_ALLOC_CONF and PYTORCH_ALLOC_CONF have been set", result.stderr)
        self.assertNotIn("allocated_bytes:", result.stdout)


    def test_multi_stream_lazy_reclaim_trigger_event(self):
        code = textwrap.dedent("""\
            import os
            os.environ["PYTORCH_NPU_ALLOC_CONF"] = "multi_stream_lazy_reclaim:True"

            import time
            import torch
            import torch_npu

            max_event_lazy_num = 512
            shared_stream = torch.npu.Stream()
            x_list = []
            for i in range(max_event_lazy_num):
                x_list.append(torch.empty(16, 16, device="npu", dtype=torch.bfloat16))
                x_list[i].record_stream(shared_stream)

            x = torch.empty(16, 16, device="npu", dtype=torch.bfloat16)
            x.record_stream(shared_stream)

            with torch.npu.stream(shared_stream):
                y = x + 0.1

            del x_list
            del x

            time.sleep(0.1)
            dumb = torch.empty(16, 16, device="npu", dtype=torch.bfloat16)
            del dumb
        """)

        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, (
            f"Subprocess failed with return code {result.returncode}.\\n"
            f"stdout: {result.stdout}\\n"
            f"stderr: {result.stderr}"
        )

    def test_mem_malloc_policy_valid_values(self):
        # mem_malloc_policy is passed through to aclrtMemMallocPolicy, here only
        # verifies that the value is accepted and allocation still works.
        for value in ("huge_first", "huge_only", "normal_only", "huge_first|high_band_width"):
            result = self._run_alloc_conf_subprocess(f"expandable_segments:False,mem_malloc_policy:{value}")
            self.assertEqual(
                result.returncode,
                0,
                f"mem_malloc_policy:{value} failed.\n"
                f"stdout: {result.stdout}\nstderr: {result.stderr}",
            )

    def test_mem_malloc_policy_invalid_value(self):
        result = self._run_alloc_conf_subprocess("mem_malloc_policy:huge_frist")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("mem_malloc_policy", result.stderr)

    def test_mem_malloc_policy_unsupported_value(self):
        for value in ("normal_only_p2p", "user_space_readonly"):
            result = self._run_alloc_conf_subprocess(f"mem_malloc_policy:{value}")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not supported", result.stderr)

    def test_mem_malloc_policy_conflict_value(self):
        result = self._run_alloc_conf_subprocess("mem_malloc_policy:huge1g_only|high_band_width")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot be combined", result.stderr)

    def test_mem_malloc_policy_duplicate_key(self):
        configs = (
            "mem_malloc_policy:huge1g_only,mem_malloc_policy:normal_only",
            "mem_malloc_policy:normal_only,mem_malloc_policy:huge1g_only",
            "mem_malloc_policy:huge_only,mem_malloc_policy:huge_only",
            "mem_malloc_policy:huge_only,expandable_segments:False,mem_malloc_policy:normal_only",
        )
        for alloc_conf in configs:
            with self.subTest(alloc_conf=alloc_conf):
                result = self._run_alloc_conf_subprocess(alloc_conf)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("mem_malloc_policy must not be specified more than once", result.stderr)

    def test_mem_malloc_policy_huge1g_only(self):
        # Caching-pool requests use the default policy when 1G pages are unsupported.
        result = self._run_alloc_conf_subprocess("expandable_segments:False,mem_malloc_policy:huge1g_only")
        self.assertEqual(
            result.returncode,
            0,
            f"mem_malloc_policy:huge1g_only failed.\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}",
        )

    def test_page_size_still_works(self):
        result = self._run_alloc_conf_subprocess("page_size:1g")
        self.assertEqual(
            result.returncode,
            0,
            f"page_size:1g failed.\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}",
        )
        self.assertNotIn("`page_size` is deprecated", result.stderr)

    def test_mem_malloc_policy_with_page_size(self):
        for expandable in (False, True):
            for options in (
                "page_size:1g,mem_malloc_policy:normal_only",
                "mem_malloc_policy:normal_only,page_size:1g",
            ):
                alloc_conf = f"expandable_segments:{expandable},{options}"
                with self.subTest(alloc_conf=alloc_conf):
                    result = self._run_alloc_conf_subprocess(alloc_conf)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertNotIn("`page_size` is deprecated", result.stderr)
                    warning = (
                        "does not take effect on virtual memory allocation"
                        if expandable else "`mem_malloc_policy` takes precedence"
                    )
                    self.assertIn(warning, result.stderr)

    def test_mem_malloc_policy_does_not_enable_vmm_1g(self):
        result = self._run_alloc_conf_subprocess("expandable_segments:True,mem_malloc_policy:huge1g_only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("does not take effect on virtual memory allocation", result.stderr)


_ALIGN_SCRIPT = """\
    import json
    import torch
    import torch_npu
    from torch_npu.testing.common_utils import set_npu_device

    set_npu_device()
    first = torch.empty(2 * 1024 * 1024 + 512, dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    second = torch.empty(4 * 1024 * 1024, dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    settings = torch.npu.memory._snapshot()["allocator_settings"]
    print("RESULT", json.dumps({
        "first": first.data_ptr(),
        "second": second.data_ptr(),
        "expandable_segments": bool(settings["expandable_segments"]),
    }))
    """

_ALIGN_WITH_FORMAT_SCRIPT = """\
    import json
    import torch
    import torch_npu
    from torch_npu.testing.common_utils import set_npu_device

    set_npu_device()
    tensor = torch_npu.empty_with_format(
        (1024, 1024), dtype=torch.float32, device="npu", base_addr_aligned_kb=16)
    tensor.fill_(1.0)
    torch.npu.synchronize()
    print("RESULT", json.dumps({
        "remainder": tensor.data_ptr() % (16 * 1024),
        "sum": tensor.sum().item(),
    }))
    """

_PAGE_SIZE_SCRIPT = """\
    import json
    import torch
    import torch_npu
    from torch_npu.testing.common_utils import set_npu_device

    set_npu_device()
    torch.npu.empty_cache()
    torch.npu.synchronize()
    reserved_before = torch.npu.memory_reserved()
    allocated_before = torch.npu.memory_allocated()
    x = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    print("RESULT", json.dumps({
        "reserved_delta": torch.npu.memory_reserved() - reserved_before,
        "allocated_delta": torch.npu.memory_allocated() - allocated_before,
    }))
    """

_PAGE_SIZE_SMALL_SCRIPT = """\
    import json
    import torch
    import torch_npu
    from torch_npu.testing.common_utils import set_npu_device

    set_npu_device()
    torch.npu.empty_cache()
    torch.npu.synchronize()
    reserved_before = torch.npu.memory_reserved()
    x = torch.empty(512 * 1024, dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    print("RESULT", json.dumps({"reserved_delta": torch.npu.memory_reserved() - reserved_before}))
    """

_MAX_SPLIT_SCRIPT = """\
    import json
    import torch
    import torch_npu
    from torch_npu.testing.common_utils import set_npu_device

    set_npu_device()
    x = torch.empty(1024, dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    print("RESULT", json.dumps({"max_split_size": torch.npu.memory_stats()["max_split_size"]}))
    """

_MAX_SPLIT_RUNTIME_SCRIPT = """\
    import json
    import torch
    import torch_npu
    from torch_npu.testing.common_utils import set_npu_device

    set_npu_device()
    before = torch.npu.memory_stats()["oversize_segments.current"]
    torch.npu.memory._set_allocator_settings("max_split_size_mb:50")
    x = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    after = torch.npu.memory_stats()["oversize_segments.current"]
    print("RESULT", json.dumps({"before": before, "after": after}))
    """

_GC_SCRIPT = """\
    import json
    import torch
    import torch_npu
    from torch_npu.testing.common_utils import set_npu_device

    set_npu_device()
    torch.npu.empty_cache()
    torch.npu.synchronize()
    r0 = torch.npu.memory_reserved()
    x = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    r1 = torch.npu.memory_reserved()
    del x
    torch.npu.synchronize()
    r2 = torch.npu.memory_reserved()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        y = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    r3 = torch.npu.memory_reserved()
    print("RESULT", json.dumps({"r0": r0, "r1": r1, "r2": r2, "r3": r3}))
    """

_PINNED_SCRIPT = """\
    import json
    import torch
    import torch_npu
    from torch_npu.testing.common_utils import set_npu_device

    set_npu_device()
    source = torch.arange(64, dtype=torch.float32)
    pinned = source.pin_memory()
    on_npu = pinned.npu()
    back = on_npu.cpu()
    torch.npu.synchronize()
    settings = torch.npu.memory._snapshot()["allocator_settings"]
    print("RESULT", json.dumps({
        "is_pinned": bool(pinned.is_pinned()),
        "equal": bool(torch.equal(back, source)),
        "pinned_mem_register": bool(settings["pinned_mem_register"]),
        "pin_memory_expandable_segments": bool(settings["pin_memory_expandable_segments"]),
    }))
    """


class TestBaseAddrAlignedKb(_AllocConfTestCase):
    """base_addr_aligned_kb controls the base address alignment of NPU allocations."""

    def test_base_addr_aligned_kb_aligns_second_block(self):
        cases = ((None, 16 * 1024), (4, 4 * 1024), (16, 16 * 1024))
        for kb, alignment in cases:
            conf = "expandable_segments:True" if kb is None else f"expandable_segments:True,base_addr_aligned_kb:{kb}"
            with self.subTest(base_addr_aligned_kb=kb):
                result, payload = self._run_alloc_conf_json(conf, _ALIGN_SCRIPT, require_ok=False)
                self._assert_expandable_segments(result, payload)
                second = payload["second"]
                self.assertEqual(
                    second % alignment,
                    0,
                    f"second block 0x{second:x} is not {alignment}-byte aligned with base_addr_aligned_kb={kb}",
                )
                if kb == 4:
                    # The first block pushes the raw address 512B past a 16KB boundary, so
                    # rounding it to 4KB must not land on a 16KB boundary.
                    self.assertNotEqual(
                        second % (16 * 1024),
                        0,
                        f"second block 0x{second:x} stayed 16KB aligned with base_addr_aligned_kb=4",
                    )

    def test_base_addr_aligned_kb_zero_disables_alignment(self):
        result, payload = self._run_alloc_conf_json(
            "expandable_segments:True,base_addr_aligned_kb:0", _ALIGN_SCRIPT, require_ok=False)
        self._assert_expandable_segments(result, payload)
        second = payload["second"]
        self.assertEqual(second % 512, 0, "base_addr_aligned_kb:0 keeps the 512B alignment of block addresses")
        self.assertNotEqual(second % (16 * 1024), 0, "base_addr_aligned_kb:0 must not apply 16KB alignment")

    def test_base_addr_aligned_kb_ignored_without_expandable_segments(self):
        # The 2MB+512B first block leaves the second block 512B past an 8KB boundary. Only the
        # expandable_segments:True path re-aligns it, so the False path keeps a non-zero remainder.
        for expandable in ("True", "False"):
            with self.subTest(expandable_segments=expandable):
                result, payload = self._run_alloc_conf_json(
                    f"expandable_segments:{expandable},base_addr_aligned_kb:8", _ALIGN_SCRIPT, require_ok=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIsNotNone(payload, result.stderr)
                if expandable == "True":
                    self._assert_expandable_segments(result, payload)
                second = payload["second"]
                message = f"second block 0x{second:x} with expandable_segments:{expandable}"
                if expandable == "True":
                    self.assertEqual(second % (8 * 1024), 0, message)
                else:
                    self.assertNotEqual(second % (8 * 1024), 0, message)

    def test_base_addr_aligned_kb_invalid_value(self):
        for value in ("17", "1.5"):
            with self.subTest(base_addr_aligned_kb=value):
                result = self._run_alloc_conf_subprocess(f"expandable_segments:True,base_addr_aligned_kb:{value}")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("base_addr_aligned_kb", result.stderr)

    def test_base_addr_aligned_kb_runtime_setting_rejected(self):
        with self.assertRaises((RuntimeError, ValueError)) as context:
            torch.npu.memory._set_allocator_settings("base_addr_aligned_kb:8")
        self.assertIn("unsupported setting", str(context.exception))

    def test_empty_with_format_base_addr_aligned_kb(self):
        # Keep a 2MB+512B block alive so the next 4MB block starts off a 16KB boundary.
        offset = torch.empty(2 * 1024 * 1024 + 512, dtype=torch.uint8, device="npu")
        tensor = torch_npu.empty_with_format(
            (1024, 1024), dtype=torch.float32, device="npu", base_addr_aligned_kb=16)
        self.assertEqual(tensor.data_ptr() % (16 * 1024), 0)
        tensor.fill_(1.0)
        torch.npu.synchronize()
        self.assertEqual(tensor.sum().item(), 1024 * 1024)
        del tensor, offset

    def test_empty_with_format_base_addr_aligned_kb_uncached(self):
        # Without the caching allocator the aligned address is computed from a direct
        # aclrtMallocAlign32 allocation, so the offset block is not needed here.
        result, payload = self._run_alloc_conf_json(
            "expandable_segments:False",
            _ALIGN_WITH_FORMAT_SCRIPT,
            extra_env={"PYTORCH_NO_NPU_MEMORY_CACHING": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(payload["remainder"], 0, message=payload)
        self.assertEqual(payload["sum"], 1024 * 1024)


class TestPageSize(_AllocConfTestCase):
    """page_size:1g reserves 1GB physical pages for large-pool allocations."""

    def _page_size_1g_probe(self, alloc_conf="page_size:1g"):
        # An 8MB request reserves 1GB only when the 1G page policy is in effect.
        result, payload = self._run_alloc_conf_json(alloc_conf, _PAGE_SIZE_SCRIPT, require_ok=False)
        self.assertEqual(
            result.returncode, 0,
            f"{alloc_conf} failed.\nstdout: {result.stdout}\nstderr: {result.stderr}")
        self.assertIsNotNone(payload, result.stderr)
        # The allocator falls back to the huge-first policy and prints this warning when the CANN
        # or driver version cannot allocate 1G pages; other failures fail the assertion above.
        if _PAGE_SIZE_1G_FALLBACK in result.stderr:
            self.skipTest(f"the current CANN or driver does not support 1G pages: {result.stderr.strip()}")
        return payload

    def test_page_size_1g_reserved_granularity(self):
        payload = self._page_size_1g_probe()
        self.assertEqual(
            payload["reserved_delta"], 1024 ** 3,
            f"page_size:1g must reserve one 1GB page, got {payload['reserved_delta']} bytes")
        self.assertGreaterEqual(payload["allocated_delta"], 8 * 1024 * 1024)
        self.assertLessEqual(payload["allocated_delta"], 8 * 1024 * 1024 + 512)

    def test_small_allocation_uses_2mb_pool(self):
        # page_size:1g only applies to the large pool; a 512KB request still comes from a
        # 2MB small-pool segment, and the small-pool branch ignores the policy on any device.
        result, payload = self._run_alloc_conf_json("page_size:1g", _PAGE_SIZE_SMALL_SCRIPT, require_ok=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(payload, result.stderr)
        self.assertEqual(
            payload["reserved_delta"], 2 * 1024 * 1024,
            f"a 512KB request must reserve one 2MB small-pool segment, got {payload['reserved_delta']} bytes")

    def test_page_size_1g_equals_mem_malloc_policy_huge1g_only(self):
        # On the non-expandable-segments path mem_malloc_policy:huge1g_only enables 1G pages
        # in the same way as page_size:1g.
        self._page_size_1g_probe()
        payload = self._page_size_1g_probe("expandable_segments:False,mem_malloc_policy:huge1g_only")
        self.assertEqual(
            payload["reserved_delta"], 1024 ** 3,
            f"mem_malloc_policy:huge1g_only must reserve one 1GB page, got {payload['reserved_delta']} bytes")

    def test_page_size_invalid_value(self):
        result = self._run_alloc_conf_subprocess("page_size:2g")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unsupported page_size value", result.stderr)

    def test_page_size_runtime_setting_rejected(self):
        with self.assertRaises((RuntimeError, ValueError)) as context:
            torch.npu.memory._set_allocator_settings("page_size:1g")
        self.assertIn("unsupported setting", str(context.exception))


class TestMaxSplitSizeMb(_AllocConfTestCase):
    """max_split_size_mb is configured at process start and bounds block splitting."""

    def test_max_split_size_mb_stats(self):
        result, payload = self._run_alloc_conf_json(
            "expandable_segments:False,max_split_size_mb:50", _MAX_SPLIT_SCRIPT)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(payload["max_split_size"], 50 * 1024 * 1024)

    def test_max_split_size_mb_runtime_setting_applied(self):
        # oversize_segments counts segments whose size is not less than max_split_size, so it
        # turns non-zero only after the runtime setting lowers the limit below the segment size.
        result, payload = self._run_alloc_conf_json("expandable_segments:False", _MAX_SPLIT_RUNTIME_SCRIPT)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(payload["before"], 0, message=payload)
        self.assertEqual(payload["after"], 1, message=payload)

    def test_max_split_size_mb_boundary(self):
        for value, accepted in (("19", False), ("20", True)):
            with self.subTest(max_split_size_mb=value):
                result = self._run_alloc_conf_subprocess(f"expandable_segments:False,max_split_size_mb:{value}")
                if accepted:
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("must be >= 20", result.stderr)

    def test_max_split_size_mb_conflicts_with_expandable_segments(self):
        result = self._run_alloc_conf_subprocess("expandable_segments:True,max_split_size_mb:50")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot be enabled with", result.stderr)


class TestGarbageCollectionThreshold(_AllocConfTestCase):
    """garbage_collection_threshold reclaims cached large blocks when the limit is approached."""

    def _fraction(self):
        total = torch.npu.mem_get_info()[1]
        return (512 * 1024 * 1024) / float(total)

    def _run_gc(self, threshold):
        conf = f"expandable_segments:False,per_process_memory_fraction:{self._fraction():.10f}"
        if threshold is not None:
            conf = f"{conf},garbage_collection_threshold:{threshold}"
        _, payload = self._run_alloc_conf_json(conf, _GC_SCRIPT)
        self.assertGreaterEqual(payload["r2"] - payload["r0"], 128 * 1024 * 1024, payload)
        return payload

    def test_garbage_collection_threshold_reclaims_cached_blocks(self):
        payload = self._run_gc("0.2")
        self.assertLessEqual(
            payload["r3"], payload["r2"] - 64 * 1024 * 1024, f"cached block was not reclaimed: {payload}")

    def test_garbage_collection_threshold_disabled_keeps_cache(self):
        payload = self._run_gc(None)
        self.assertGreater(payload["r3"], payload["r2"], f"cache must be kept without the threshold: {payload}")

    def test_garbage_collection_threshold_not_reached_keeps_cache(self):
        # Garbage collection returns early while the reserved memory stays below the reclaim
        # point, quota times threshold, so a 128MB cache under threshold 0.8 is kept.
        payload = self._run_gc("0.8")
        self.assertGreater(payload["r3"], payload["r2"], f"cache must be kept below the threshold: {payload}")

    def test_garbage_collection_threshold_invalid_value(self):
        # garbage_collection_threshold takes values in the open interval (0.0, 1.0), so both
        # endpoints are rejected.
        for value in ("0", "1.0", "1.5"):
            with self.subTest(garbage_collection_threshold=value):
                result = self._run_alloc_conf_subprocess(
                    f"expandable_segments:False,garbage_collection_threshold:{value}")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("garbage_collect", result.stderr)

    def test_garbage_collection_threshold_runtime_setting_rejected(self):
        with self.assertRaises((RuntimeError, ValueError)) as context:
            torch.npu.memory._set_allocator_settings("garbage_collection_threshold:0.5")
        self.assertIn("unsupported setting", str(context.exception))

    def test_garbage_collection_threshold_conflicts_with_expandable_segments(self):
        result = self._run_alloc_conf_subprocess("expandable_segments:True,garbage_collection_threshold:0.5")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot be enabled with", result.stderr)


class TestPinnedMemRegister(_AllocConfTestCase):
    """pinned_mem_register keeps pinned allocation usable and is exclusive with pin_memory_expandable_segments."""

    def _run_pinned(self, alloc_conf):
        # The allocator turns pinned_mem_register off and warns when the CANN or driver version
        # cannot register host memory; other failures fail the assertion below.
        result, payload = self._run_alloc_conf_json(alloc_conf, _PINNED_SCRIPT, require_ok=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(payload, result.stderr)
        if any(msg in result.stderr for msg in _PINNED_FALLBACKS):
            self.skipTest(f"pinned_mem_register is not supported on this device: {result.stderr.strip()}")
        self.assertTrue(payload["is_pinned"], payload)
        self.assertTrue(payload["equal"], payload)
        return payload

    def test_pinned_mem_register_allocation_roundtrip(self):
        # Pinned allocation and the host-device copy must work and report the register path
        # when the device supports host registration.
        payload = self._run_pinned("pinned_mem_register:True")
        self.assertTrue(payload["pinned_mem_register"], payload)

    def test_pinned_mem_register_conflicts_with_pin_memory_expandable_segments(self):
        # pin_memory_expandable_segments wins the conflict, so pinned_mem_register is turned
        # off and the process still starts.
        self._run_pinned("pinned_mem_register:True")
        result, payload = self._run_alloc_conf_json(
            "pinned_mem_register:True,pin_memory_expandable_segments:True", _PINNED_SCRIPT, require_ok=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNotNone(payload, result.stderr)
        if _PIN_MEMORY_EXPANDABLE_FALLBACK in result.stderr:
            self.skipTest(
                f"pin_memory_expandable_segments is not supported on this device: {result.stderr.strip()}")
        self.assertTrue(payload["is_pinned"], payload)
        self.assertTrue(payload["equal"], payload)
        self.assertTrue(payload["pin_memory_expandable_segments"], payload)
        self.assertFalse(payload["pinned_mem_register"], payload)

    def test_pinned_mem_register_invalid_value(self):
        result = self._run_alloc_conf_subprocess("pinned_mem_register:maybe")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pinned_mem_register", result.stderr)

    def test_pinned_mem_register_runtime_setting_rejected(self):
        with self.assertRaises((RuntimeError, ValueError)) as context:
            torch.npu.memory._set_allocator_settings("pinned_mem_register:True")
        self.assertIn("unsupported setting", str(context.exception))


_RELEASE_LOCK_SCRIPT = """\
    import json
    import threading

    import torch
    import torch_npu
    from torch_npu.testing.common_utils import set_npu_device

    set_npu_device()
    enabled = torch.npu.memory._snapshot()["allocator_settings"]["release_lock_on_npumalloc"]
    threads = 8
    rounds = 50
    sizes = (512, 1024 * 1024, 8 * 1024 * 1024)
    barrier = threading.Barrier(threads, timeout=120)
    pointers = [[0] * threads for _ in range(rounds)]
    values = [[-1] * threads for _ in range(rounds)]
    failures = []

    def worker(tid):
        try:
            for index in range(rounds):
                tensor = torch.empty(sizes[index % len(sizes)], dtype=torch.uint8, device="npu")
                tensor.fill_(tid)
                barrier.wait()
                pointers[index][tid] = tensor.data_ptr()
                values[index][tid] = int(tensor[0].item())
                barrier.wait()
                del tensor
        except Exception as error:
            failures.append(f"thread {tid}: {type(error).__name__}: {error}")
            barrier.abort()

    workers = [threading.Thread(target=worker, args=(tid,)) for tid in range(threads)]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    duplicate_rounds = [index for index in range(rounds) if len(set(pointers[index])) != threads]
    corrupted_rounds = [index for index in range(rounds) if values[index] != list(range(threads))]
    print("RESULT", json.dumps({
        "enabled": bool(enabled),
        "failures": failures,
        "duplicate_rounds": duplicate_rounds,
        "corrupted_rounds": corrupted_rounds,
    }))
    """


class TestReleaseLockOnNpuMalloc(_AllocConfTestCase):
    """release_lock_on_npumalloc keeps concurrent allocations correct."""

    def test_release_lock_on_npumalloc_concurrent(self):
        result, payload = self._run_alloc_conf_json(
            "expandable_segments:False,release_lock_on_npumalloc:True", _RELEASE_LOCK_SCRIPT)
        self.assertTrue(payload["enabled"], "release_lock_on_npumalloc was not applied")
        self.assertEqual(payload["failures"], [])
        self.assertEqual(payload["duplicate_rounds"], [])
        self.assertEqual(payload["corrupted_rounds"], [])

    def test_release_lock_on_npumalloc_invalid_value(self):
        with self.assertRaises((RuntimeError, ValueError)) as context:
            torch.npu.memory._set_allocator_settings("release_lock_on_npumalloc:none")
        self.assertIn("release_lock_on_npumalloc", str(context.exception))


if __name__ == '__main__':
    run_tests()
