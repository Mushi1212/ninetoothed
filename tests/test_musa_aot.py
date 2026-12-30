"""Check AOT driver selection without loading a GPU runtime."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ninetoothed.backends.materializers import cpp, triton
from ninetoothed.backends.materializers.gpu_driver import MACA, MUSA


class TestDriverSelection(unittest.TestCase):
    def test_wrapper_and_guard(self):
        for target, driver in (("musa:22:128", MUSA), ("maca:80:64", MACA)):
            with (
                self.subTest(target=target),
                patch.dict(os.environ, NINETOOTHED_TRITON_TARGET=target),
            ):
                self.assertEqual(cpp._driver_tokens()["header"], driver.header)
                guard = triton._driver_context_guard_source(("op",), driver)
                self.assertIn(f"{driver.prefix}CtxGetCurrent", guard)
                self.assertIn(driver.invalid_handle, guard)
                self.assertNotIn("{drv.", guard)

    def test_warp_count(self):
        for spec, expected in (
            ("musa:22:128", 4),
            ("musa:31:32", 8),
            ("cuda:80:32", 8),
        ):
            with (
                self.subTest(target=spec),
                patch.dict(os.environ, NINETOOTHED_TRITON_TARGET=spec),
            ):
                target = triton._resolve_gpu_triton_target()
                self.assertEqual(triton._launch_warps(target, 8), expected)
                self.assertEqual(triton._launch_warps(target, 2), 2)

    def test_mma_is_opt_in_for_wave128(self):
        for spec in ("musa:22:128", "musa:31:32", "cuda:80:32", "maca:80:64"):
            with (
                self.subTest(target=spec),
                patch.dict(os.environ, NINETOOTHED_TRITON_TARGET=spec),
            ):
                target = triton._resolve_gpu_triton_target()
                defaults = {"num_warps": 2, "num_stages": 1}
                self.assertEqual(
                    triton._gpu_compile_options(target, 2, 1, False), defaults
                )
                expected = defaults.copy()

                if spec == "musa:22:128":
                    expected["en_wmma"] = True

                self.assertEqual(
                    triton._gpu_compile_options(target, 2, 1, True), expected
                )

    def test_target_requires_warp_size(self):
        with patch.dict(os.environ, NINETOOTHED_TRITON_TARGET="musa:22"):
            with self.assertRaisesRegex(ValueError, "warp_size"):
                triton._resolve_gpu_triton_target()

    def test_launch_source(self):
        for spec, header, launch in (
            ("musa:22:128", "<musa.h>", "muLaunchKernel"),
            ("maca:80:64", "<mcr/mc_runtime.h>", "mcModuleLaunchKernel"),
            ("cuda:80:32", "<cuda.h>", "cuLaunchKernel"),
        ):
            with (
                self.subTest(target=spec),
                patch.dict(os.environ, NINETOOTHED_TRITON_TARGET=spec),
                tempfile.TemporaryDirectory() as directory,
            ):
                variant = dict(
                    binary=b"abc",
                    kernel_name="test",
                    shared=0,
                    block_x=128,
                    needs_scratch=False,
                )

                with patch.object(
                    triton, "compile_gpu_triton_variant", return_value=variant
                ):
                    _, path = triton.build_gpu_aot_module(
                        output_dir=directory,
                        op_name="test",
                        header_code="",
                        stub_cpp_code="",
                        kernel_fn=SimpleNamespace(),
                        variants=[
                            dict(signature={}, constants={}, dispatch_cond="true")
                        ],
                        launch_fn_code="",
                    )

                source = path.read_text()
                self.assertIn(header, source)
                self.assertIn(launch, source)
                self.assertNotIn("{drv.", source)
