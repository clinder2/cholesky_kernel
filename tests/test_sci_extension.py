import copy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import torch

from shampoo_package.SCIShampoo import SCIShampoo, _load_sci_extension


def reference(matrix, epsilon):
    eye = torch.eye(matrix.shape[-1], dtype=torch.float64, device=matrix.device)
    values, vectors = torch.linalg.eigh(matrix.double() + epsilon * eye)
    root = (vectors * values.sqrt().unsqueeze(-2)) @ vectors.mT
    return torch.linalg.inv(torch.linalg.cholesky(root)).float()


class SCILoaderTests(unittest.TestCase):
    def tearDown(self):
        _load_sci_extension.cache_clear()

    def test_lazy_load_and_cache(self):
        _load_sci_extension.cache_clear()
        with TemporaryDirectory() as directory:
            root, cutlass = Path(directory) / "mathdx", Path(directory) / "cutlass"
            for path in (root / "include/cusolverdx.hpp", root / "lib/libcusolverdx.a",
                         cutlass / "cutlass/cutlass.h"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            built = mock.Mock()
            built.extra_compile_args = {"nvcc_dlink": ["-dlink"]}
            command = mock.Mock()
            command.get_ext_fullpath.return_value = "/tmp/sci.so"
            distribution = mock.Mock()
            distribution.get_command_obj.return_value = command
            module = object()
            spec = mock.Mock()
            with (mock.patch.dict(os.environ, {"MATHDX_ROOT": str(root),
                                              "CUTLASS_INCLUDE_DIR": str(cutlass)}),
                  mock.patch("torch.utils.cpp_extension.CUDAExtension", return_value=built) as build,
                  mock.patch("setuptools.Distribution", return_value=distribution),
                  mock.patch("importlib.util.spec_from_file_location", return_value=spec),
                  mock.patch("importlib.util.module_from_spec", return_value=module)):
                self.assertIs(_load_sci_extension(750), module)
                self.assertIs(_load_sci_extension(750), module)
                build.assert_called_once()
                kwargs = build.call_args.kwargs
                self.assertIn("cublas", kwargs["libraries"])
                self.assertEqual(kwargs["extra_objects"], [str(root.resolve() / "lib/libcusolverdx.a")])
                self.assertIn("-gencode=arch=compute_75,code=lto_75",
                              kwargs["extra_compile_args"]["nvcc"])
                self.assertIn("-lcusolverdx", kwargs["extra_compile_args"]["nvcc_dlink"])
                self.assertIn("-dlto", kwargs["extra_compile_args"]["nvcc_dlink"])
                command.run.assert_called_once()

    def test_missing_mathdx_is_reported(self):
        _load_sci_extension.cache_clear()
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "MATHDX_ROOT"):
                _load_sci_extension(750)

    def test_cpu_error_before_build_or_state_update(self):
        p = torch.nn.Parameter(torch.ones(2, 2))
        p.grad = torch.ones_like(p)
        opt = SCIShampoo([p], {"lr": 0.1, "beta": 0.9, "custom_sci_kernel": True})
        with mock.patch("shampoo_package.SCIShampoo._load_sci_extension") as load:
            with self.assertRaisesRegex(ValueError, "CUDA float32"):
                opt.step()
            load.assert_not_called()
        torch.testing.assert_close(p, torch.ones_like(p))
        self.assertEqual(torch.count_nonzero(opt.state[p]["L"]).item(), 0)

    def test_tiled_forward_substitution_reference(self):
        torch.manual_seed(42)
        for n in (1, 31, 32, 33, 65, 96):
            with self.subTest(n=n):
                lower = torch.tril(torch.randn(2, n, n, dtype=torch.float64) * 0.02)
                lower.diagonal(dim1=-2, dim2=-1).add_(2.0)
                result = torch.eye(n, dtype=lower.dtype).expand(2, n, n).clone()
                for base in range(0, n, 32):
                    end = min(base + 32, n)
                    result[:, base:end] = torch.linalg.solve_triangular(
                        lower[:, base:end, base:end], result[:, base:end], upper=False)
                    result[:, end:] -= lower[:, end:, base:end] @ result[:, base:end]
                torch.testing.assert_close(result @ lower, torch.eye(n, dtype=lower.dtype).expand_as(result))

    def test_padded_block_cholesky_reference(self):
        torch.manual_seed(42)
        for n in (1, 15, 16, 17, 31, 32, 33, 65):
            with self.subTest(n=n):
                source = torch.randn(2, n, n, dtype=torch.float64)
                matrix = source @ source.mT / n + torch.eye(n, dtype=source.dtype)
                work = matrix.clone()
                for base in range(0, n, 16):
                    width = min(16, n - base)
                    padded = torch.eye(16, dtype=source.dtype).expand(2, 16, 16).clone()
                    padded[:, :width, :width] = work[:, base:base + width, base:base + width]
                    diagonal = torch.linalg.cholesky(padded)[:, :width, :width]
                    work[:, base:base + width, base:base + width] = diagonal
                    end = base + width
                    if end < n:
                        panel = torch.linalg.solve_triangular(
                            diagonal, work[:, end:, base:end].mT, upper=False).mT
                        work[:, end:, base:end] = panel
                        work[:, end:, end:] -= panel @ panel.mT
                torch.testing.assert_close(torch.tril(work), torch.linalg.cholesky(matrix))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
class SCIIntegrationTests(unittest.TestCase):
    def test_factor_batched_small_and_tiled_nondefault_stream(self):
        major, minor = torch.cuda.get_device_capability()
        extension = _load_sci_extension(major * 100 + minor * 10)
        stream = torch.cuda.Stream()
        for n in (2, 15, 16, 17, 31, 32, 33, 48, 65):
            with self.subTest(n=n), torch.cuda.stream(stream):
                generator = torch.Generator(device="cuda").manual_seed(n)
                matrix = torch.randn(2, n, n, device="cuda", generator=generator)
                matrix = matrix @ matrix.mT / n
                epsilon = 0.1
                actual = extension.LaunchSCI(matrix.contiguous(), 60, epsilon, 1e-5)
                expected = reference(matrix, epsilon)
                torch.testing.assert_close(actual, expected, rtol=3e-3, atol=3e-4)

    def test_large_partial_tile(self):
        major, minor = torch.cuda.get_device_capability()
        extension = _load_sci_extension(major * 100 + minor * 10)
        n = 1025
        eye = torch.eye(n, device="cuda")
        actual = extension.LaunchSCI((2.0 * eye).unsqueeze(0), 8, 0.1, 1e-5)
        expected = eye * (2.1 ** -0.25)
        torch.testing.assert_close(actual[0], expected, rtol=3e-3, atol=3e-4)

    def test_invalid_inputs_and_numerical_failure(self):
        major, minor = torch.cuda.get_device_capability()
        extension = _load_sci_extension(major * 100 + minor * 10)
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            extension.LaunchSCI(torch.eye(2).unsqueeze(0), 60, 0.1, 1e-5)
        with self.assertRaisesRegex(RuntimeError, "float32"):
            extension.LaunchSCI(torch.eye(2, device="cuda", dtype=torch.float64).unsqueeze(0),
                                60, 0.1, 1e-5)
        with self.assertRaisesRegex(RuntimeError, "contiguous"):
            extension.LaunchSCI(torch.ones(1, 2, 2, device="cuda").transpose(1, 2),
                                60, 0.1, 1e-5)
        with self.assertRaisesRegex(RuntimeError, "batch index 0.*status 2"):
            extension.LaunchSCI(torch.diag(torch.tensor([-2., 4.], device="cuda")).unsqueeze(0),
                                60, 0.1, 1e-7)

    def test_optimizer_reference_inactive_and_failure_state(self):
        p = torch.nn.Parameter(torch.ones(2, 3, device="cuda"))
        inactive = torch.nn.Parameter(torch.ones_like(p))
        grad = torch.tensor([[1., -2., 0.5], [3., 1., -1.]], device="cuda")
        p.grad = grad.clone()
        epsilon = 0.1
        opt = SCIShampoo([p, inactive], {"lr": 0.1, "beta": 0.0, "matrix_eps": epsilon})
        opt.step()
        direction = reference((grad @ grad.mT).unsqueeze(0), epsilon)[0] @ grad
        direction = direction @ reference((grad.mT @ grad).unsqueeze(0), epsilon)[0].mT
        graft = grad / (grad.abs() + 1e-6)
        expected = torch.ones_like(p) - 0.1 * direction * (graft.norm() / direction.norm())
        torch.testing.assert_close(p, expected, rtol=3e-3, atol=3e-4)
        torch.testing.assert_close(inactive, torch.ones_like(inactive))
        torch.testing.assert_close(opt.state[p]["L"][0], grad @ grad.mT)
        torch.testing.assert_close(opt.state[p]["R"][0], grad.mT @ grad)
        self.assertEqual(torch.count_nonzero(opt.state[p]["L"][1]).item(), 0)

        before = p.detach().clone()
        state = {key: value.clone() for key, value in opt.state[p].items()}
        opt.param_groups[0]["sci_iterations"] = 1
        opt.param_groups[0]["sci_tolerance"] = 1e-7
        with self.assertRaisesRegex(RuntimeError, "status 2"):
            opt.step()
        torch.testing.assert_close(p, before)
        for key, value in state.items():
            torch.testing.assert_close(opt.state[p][key], value)

    def test_stacked_parameters_and_checkpoint(self):
        params = [torch.nn.Parameter(torch.ones(2, 2, device="cuda")) for _ in range(2)]
        gradients = [
            torch.tensor([[1., 2.], [3., 4.]], device="cuda"),
            torch.tensor([[2., -1.], [0.5, 3.]], device="cuda"),
        ]
        defaults = {"lr": 0.1, "beta": 0.8, "matrix_eps": 0.1}
        opt = SCIShampoo(params, defaults.copy())
        separate = [torch.nn.Parameter(p.detach().clone()) for p in params]
        independent = [SCIShampoo([p], defaults.copy()) for p in separate]
        for i in range(2):
            params[i].grad = gradients[i].clone()
            separate[i].grad = gradients[i].clone()
        opt.step()
        for other in independent:
            other.step()
        for p, q in zip(params, separate):
            torch.testing.assert_close(p, q)

        restored_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
        restored = SCIShampoo(restored_params, defaults.copy())
        restored.load_state_dict(copy.deepcopy(opt.state_dict()))
        for p, q in zip(params, restored_params):
            p.grad = torch.ones_like(p)
            q.grad = p.grad.clone()
        opt.step()
        restored.step()
        for p, q in zip(params, restored_params):
            torch.testing.assert_close(p, q)


if __name__ == "__main__":
    unittest.main()
