import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import torch

from shampoo_package.WhiteningShampoo import WhiteningShampoo, _whitening_factor
from shampoo_package.whitening_extension import load_whitening_extension


def reference_step(gradient, epsilon, beta):
    def factor(matrix):
        eye = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
        lower = torch.linalg.cholesky(matrix + epsilon * eye)
        inverse = torch.linalg.inv(lower + epsilon * eye)
        return torch.linalg.cholesky(inverse.mT @ inverse + epsilon * eye)

    left = factor(beta * torch.eye(gradient.shape[0], dtype=gradient.dtype, device=gradient.device)
                  + (1 - beta) * (gradient @ gradient.mT))
    right = factor(beta * torch.eye(gradient.shape[1], dtype=gradient.dtype, device=gradient.device)
                   + (1 - beta) * (gradient.mT @ gradient))
    update = left @ gradient @ right.mT / torch.trace(left)
    graft = gradient / (gradient.abs() + 1e-6)
    return update * (graft.norm() / (update.norm() + 1e-8))


class WhiteningTests(unittest.TestCase):
    def test_custom_factor_uses_damped_chol_inverse_matmul_chol(self):
        matrix = torch.tensor([[2., 0.3], [0.3, 1.]], dtype=torch.float64)
        epsilon = 0.1
        extension = mock.Mock()
        extension.LaunchChol.side_effect = torch.linalg.cholesky
        extension.LaunchTriInv.side_effect = torch.linalg.inv
        actual = _whitening_factor(matrix, epsilon, extension)
        expected = _whitening_factor(matrix, epsilon, None)
        torch.testing.assert_close(actual, expected)
        self.assertEqual([call[0] for call in extension.mock_calls],
                         ["LaunchChol", "LaunchTriInv", "LaunchChol"])
        eye = torch.eye(2, dtype=matrix.dtype)
        lower = torch.linalg.cholesky(matrix + epsilon * eye)
        inverse = torch.linalg.inv(lower + epsilon * eye)
        torch.testing.assert_close(extension.LaunchChol.call_args_list[0].args[0][0],
                                   matrix + epsilon * eye)
        torch.testing.assert_close(extension.LaunchTriInv.call_args.args[0][0],
                                   lower + epsilon * eye)
        torch.testing.assert_close(extension.LaunchChol.call_args_list[1].args[0][0],
                                   inverse.T @ inverse + epsilon * eye)

    def test_reference_update_groups_and_inactive(self):
        p = torch.nn.Parameter(torch.ones(2, 3, dtype=torch.float64))
        q = torch.nn.Parameter(torch.ones(1, 2, dtype=torch.float64))
        inactive = torch.nn.Parameter(torch.ones_like(p))
        p.grad = torch.tensor([[1., -2., 0.5], [3., 1., -1.]], dtype=p.dtype)
        q.grad = torch.tensor([[0.5, 2.]], dtype=q.dtype)
        opt = WhiteningShampoo([{"params": [p, inactive]}, {"params": [q]}],
                               {"lr": 0.1, "beta": 0.8, "epsilon": 0.1})
        expected_p = p.detach().clone() - 0.1 * reference_step(p.grad, 0.1, 0.8)
        expected_q = q.detach().clone() - 0.1 * reference_step(q.grad, 0.1, 0.8)
        opt.step()
        torch.testing.assert_close(p, expected_p)
        torch.testing.assert_close(q, expected_q)
        torch.testing.assert_close(inactive, torch.ones_like(inactive))

    def test_closure_and_default_matrix_epsilon(self):
        p = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.float64))
        p.grad = torch.eye(2, dtype=p.dtype)
        opt = WhiteningShampoo([p], {"lr": 0.1, "beta": 0., "matrix_eps": 0.2})
        expected = p.detach().clone() - 0.1 * reference_step(p.grad, 0.2, 0.)
        loss = opt.step(lambda: (p * p).sum())
        self.assertTrue(loss.requires_grad)
        torch.testing.assert_close(p, expected)

    def test_custom_cpu_rejected_before_loading_or_mutation(self):
        p = torch.nn.Parameter(torch.ones(2, 2))
        p.grad = torch.ones_like(p)
        opt = WhiteningShampoo([p], {"lr": 0.1, "beta": 0.9, "custom_whitening_kernel": True})
        with mock.patch("shampoo_package.WhiteningShampoo.load_whitening_extension") as load:
            with self.assertRaisesRegex(ValueError, "CUDA float32"):
                opt.step()
            load.assert_not_called()
        torch.testing.assert_close(p, torch.ones_like(p))
        torch.testing.assert_close(opt.state[p]["L"], torch.eye(2))

    def test_failed_factorization_does_not_update_parameter_or_statistics(self):
        p = torch.nn.Parameter(torch.ones(2, 2))
        p.grad = torch.ones_like(p)
        opt = WhiteningShampoo([p], {"lr": 0.1, "beta": 1., "epsilon": 0.1})
        opt.state[p]["L"].neg_()
        with self.assertRaises(torch.linalg.LinAlgError):
            opt.step()
        torch.testing.assert_close(p, torch.ones_like(p))
        torch.testing.assert_close(opt.state[p]["L"], -torch.eye(2))
        self.assertEqual(torch.count_nonzero(opt.state[p]["graft"].statistics).item(), 0)

    def test_missing_mathdx_is_reported(self):
        load_whitening_extension.cache_clear()
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "MATHDX_ROOT"):
                load_whitening_extension(800)

    def test_build_uses_device_link_and_target_architecture(self):
        load_whitening_extension.cache_clear()
        with TemporaryDirectory() as directory:
            root = Path(directory) / "mathdx"
            cutlass = Path(directory) / "cutlass"
            (root / "include").mkdir(parents=True)
            (root / "lib").mkdir()
            (cutlass / "cutlass").mkdir(parents=True)
            (root / "include" / "cusolverdx.hpp").touch()
            (root / "lib" / "libcusolverdx.a").touch()
            (cutlass / "cutlass" / "cutlass.h").touch()
            loader = mock.Mock()
            module = object()
            spec = mock.Mock(loader=loader)
            command = mock.Mock()
            command.get_ext_fullpath.return_value = "/tmp/example.so"
            distribution = mock.Mock()
            distribution.get_command_obj.return_value = command
            built_extension = mock.Mock()
            built_extension.extra_compile_args = {
                "nvcc_dlink": ["-dlink", "-L/path with spaces/lib", "-lcusolverdx"]
            }
            with (mock.patch.dict(os.environ, {"MATHDX_ROOT": str(root),
                                              "CUTLASS_INCLUDE_DIR": str(cutlass)}),
                  mock.patch("torch.utils.cpp_extension.CUDAExtension",
                             return_value=built_extension) as extension,
                  mock.patch("setuptools.Distribution", return_value=distribution),
                  mock.patch("importlib.util.spec_from_file_location", return_value=spec),
                  mock.patch("importlib.util.module_from_spec", return_value=module)):
                for sm in (750, 800):
                    with self.subTest(sm=sm):
                        extension.reset_mock()
                        built_extension.extra_compile_args["nvcc_dlink"] = [
                            "-dlink", "-L/path with spaces/lib", "-lcusolverdx"
                        ]
                        self.assertIs(load_whitening_extension(sm), module)
                        self.assertIs(load_whitening_extension(sm), module)
                        extension.assert_called_once()
                        kwargs = extension.call_args.kwargs
                        self.assertNotIn("dlink", kwargs)
                        self.assertNotIn("dlink_libraries", kwargs)
                        self.assertEqual(kwargs["extra_objects"],
                                         [str(root.resolve() / "lib/libcusolverdx.a")])
                        compile_flags = kwargs["extra_compile_args"]["nvcc"]
                        link_flags = kwargs["extra_compile_args"]["nvcc_dlink"]
                        for macro in ("__CUDA_NO_HALF_OPERATORS__",
                                      "__CUDA_NO_HALF_CONVERSIONS__",
                                      "__CUDA_NO_HALF2_OPERATORS__",
                                      "__CUDA_NO_BFLOAT16_CONVERSIONS__"):
                            self.assertIn(f"-U{macro}", compile_flags)
                        self.assertNotIn("-dlto", compile_flags)
                        self.assertIn(f"-DWHITENING_SM={sm}", compile_flags)
                        self.assertIn(f"-gencode=arch=compute_{sm // 10},code=lto_{sm // 10}",
                                      compile_flags)
                        self.assertIn(f"-arch=sm_{sm // 10}", link_flags)
                        self.assertIn("-dlink", link_flags)
                        self.assertIn("-dlto", link_flags)
                        self.assertIn(f"-L{root.resolve() / 'lib'}", link_flags)
                        self.assertIn("-lcusolverdx", link_flags)
                self.assertIn("'-L/path with spaces/lib'",
                              built_extension.extra_compile_args["nvcc_dlink"])
                self.assertEqual(command.run.call_count, 2)
        load_whitening_extension.cache_clear()


@unittest.skipUnless(torch.cuda.is_available() and os.environ.get("MATHDX_ROOT")
                     and os.environ.get("CUTLASS_INCLUDE_DIR"),
                     "CUDA and cuSolverDx paths are required")
class WhiteningCUDAIntegrationTests(unittest.TestCase):
    def test_primitives_and_optimizer_match_torch(self):
        major, minor = torch.cuda.get_device_capability()
        extension = load_whitening_extension(major * 100 + minor * 10)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for n in (1, 16, 32):
                matrix = torch.randn(2, n, n, device="cuda")
                matrix = matrix @ matrix.mT + torch.eye(n, device="cuda")
                lower = extension.LaunchChol(matrix.contiguous())
                torch.testing.assert_close(lower, torch.linalg.cholesky(matrix), rtol=2e-4, atol=2e-5)
                inverse = extension.LaunchTriInv(lower.contiguous())
                torch.testing.assert_close(inverse, torch.linalg.inv(lower), rtol=2e-4, atol=2e-5)
            p = torch.nn.Parameter(torch.ones(16, 8, device="cuda"))
            q = torch.nn.Parameter(p.detach().clone())
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
            defaults = {"lr": 0.1, "beta": 0.8, "epsilon": 0.1}
            custom = WhiteningShampoo([p], {**defaults, "custom_whitening_kernel": True})
            reference = WhiteningShampoo([q], defaults)
            for _ in range(2):
                custom.step()
                reference.step()
            torch.testing.assert_close(p, q, rtol=2e-4, atol=2e-5)
            torch.testing.assert_close(custom.state[p]["L"], reference.state[q]["L"])
            torch.testing.assert_close(custom.state[p]["R"], reference.state[q]["R"])

    def test_invalid_and_failed_batches(self):
        major, minor = torch.cuda.get_device_capability()
        extension = load_whitening_extension(major * 100 + minor * 10)
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            extension.LaunchChol(torch.eye(2).unsqueeze(0))
        with self.assertRaisesRegex(RuntimeError, "dimensions 1..32"):
            extension.LaunchChol(torch.eye(33, device="cuda").unsqueeze(0))
        with self.assertRaisesRegex(RuntimeError, "batch index 1.*status"):
            extension.LaunchChol(torch.stack([torch.eye(2, device="cuda"),
                                             -torch.eye(2, device="cuda")]))
        with self.assertRaisesRegex(RuntimeError, "batch index 0.*status"):
            extension.LaunchTriInv(torch.zeros(1, 2, 2, device="cuda"))


if __name__ == "__main__":
    unittest.main()
