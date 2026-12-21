import copy
import unittest

import torch

from shampoo_package.SCIShampoo import SCIShampoo
from shampoo_package.Shampoo import Shampoo
from shampoo_package.utils import ComputePower, SqrtmNewtonSchulz


DTYPE = torch.float64
DEFAULTS = {"lr": 0.1, "beta": 0.0, "power": 4, "matrix_eps": 1e-4}


def spectral_power(matrix, exponent):
    values, vectors = torch.linalg.eigh(matrix)
    return (vectors * values.pow(exponent)) @ vectors.mT


def reference_update(gradient, cls, matrix_eps):
    left = gradient @ gradient.mT + matrix_eps * torch.eye(gradient.shape[0], dtype=DTYPE)
    right = gradient.mT @ gradient + matrix_eps * torch.eye(gradient.shape[1], dtype=DTYPE)
    if cls is SCIShampoo:
        left = torch.linalg.inv(torch.linalg.cholesky(spectral_power(left, 0.5)))
        right = torch.linalg.inv(torch.linalg.cholesky(spectral_power(right, 0.5)))
    else:
        left = spectral_power(left, -0.25)
        right = spectral_power(right, -0.25)
    direction = left @ gradient @ right.mT
    graft = gradient / (gradient.abs() + 1e-6)
    return direction * (graft.norm() / direction.norm())


class MatrixPowerTests(unittest.TestCase):
    def test_matrix_power_single_and_batch(self):
        matrix = torch.tensor([[4.0, -1.0], [-1.0, 2.0]], dtype=DTYPE)
        expected = spectral_power(matrix + 0.01 * torch.eye(2, dtype=DTYPE), -0.25)
        torch.testing.assert_close(
            ComputePower(matrix, 4, ridge_epsilon=0.01, relative_epsilon=False),
            expected, rtol=1e-5, atol=1e-7
        )
        batch = torch.stack([matrix, matrix * 2])
        result = ComputePower(batch, 4, ridge_epsilon=0.01, relative_epsilon=False)
        for i in range(2):
            expected = spectral_power(batch[i] + 0.01 * torch.eye(2, dtype=DTYPE), -0.25)
            torch.testing.assert_close(result[i], expected, rtol=1e-5, atol=1e-7)

    def test_inverse_power_diagonal_zero_and_relative_damping(self):
        matrices = torch.stack([
            torch.diag(torch.tensor([4.0, 1.0], dtype=DTYPE)),
            torch.zeros((2, 2), dtype=DTYPE),
        ])
        result = ComputePower(matrices, 4, ridge_epsilon=0.01)
        expected = torch.diag(torch.tensor([4.04, 1.04], dtype=DTYPE).pow(-0.25))
        torch.testing.assert_close(result[0], expected, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(result[1], torch.eye(2, dtype=DTYPE) * 0.01**-0.25,
                                   rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(matrices[1], torch.zeros_like(matrices[1]))
        scalar = ComputePower(torch.tensor([[4.0]], dtype=DTYPE), 4, ridge_epsilon=0.01,
                              relative_epsilon=False)
        torch.testing.assert_close(scalar, torch.tensor([[4.01**-0.25]], dtype=DTYPE),
                                   rtol=1e-5, atol=1e-7)
        with self.assertRaises(ValueError):
            ComputePower(matrices, 0.5)
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            ComputePower(matrices, 4, iter_count=1, relative_epsilon=False)

    def test_sqrt_and_rank_deficient_input(self):
        matrix = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=DTYPE)
        damped = matrix + 1e-4 * torch.eye(2, dtype=DTYPE)
        root = SqrtmNewtonSchulz(damped, num_iters=60)
        torch.testing.assert_close(root @ root, damped, rtol=1e-5, atol=1e-8)
        well_conditioned = matrix + torch.eye(2, dtype=DTYPE)
        root = SqrtmNewtonSchulz(well_conditioned)
        torch.testing.assert_close(root @ root, well_conditioned, rtol=1e-5, atol=1e-8)


class OptimizerTests(unittest.TestCase):
    def test_reference_update_and_inactive_parameter(self):
        for cls in (Shampoo, SCIShampoo):
            with self.subTest(optimizer=cls.__name__):
                p = torch.nn.Parameter(torch.ones(2, 3, dtype=DTYPE))
                inactive = torch.nn.Parameter(torch.ones_like(p))
                gradient = torch.tensor([[1.0, -2.0, 0.5], [3.0, 1.0, -1.0]], dtype=DTYPE)
                p.grad = gradient.clone()
                optimizer = cls([p, inactive], DEFAULTS.copy())
                optimizer.step()
                expected = torch.ones_like(p) - DEFAULTS["lr"] * reference_update(
                    gradient, cls, DEFAULTS["matrix_eps"]
                )
                torch.testing.assert_close(p, expected, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(inactive, torch.ones_like(inactive))
                state = optimizer.state[p]
                torch.testing.assert_close(state["L"][0], gradient @ gradient.mT)
                torch.testing.assert_close(state["R"][0], gradient.mT @ gradient)
                self.assertEqual(torch.count_nonzero(state["L"][1]).item(), 0)
                self.assertEqual(torch.count_nonzero(state["graft_statistics"][1]).item(), 0)

    def test_zero_rank_deficient_and_multiple_groups(self):
        for cls in (Shampoo, SCIShampoo):
            with self.subTest(optimizer=cls.__name__):
                p = torch.nn.Parameter(torch.ones(2, 2, dtype=DTYPE))
                q = torch.nn.Parameter(torch.ones(3, 1, dtype=DTYPE))
                p.grad = torch.zeros_like(p)
                q.grad = torch.tensor([[1.0], [2.0], [3.0]], dtype=DTYPE)
                opt = cls([{"params": [p]}, {"params": [q]}], DEFAULTS.copy())
                opt.step()
                torch.testing.assert_close(p, torch.ones_like(p))
                self.assertTrue(torch.isfinite(q).all())
                self.assertFalse(torch.equal(q, torch.ones_like(q)))

    def test_stacked_parameters_match_independent_optimizers(self):
        gradients = (
            (torch.tensor([[1., 2.], [3., 4.]], dtype=DTYPE),
             torch.tensor([[-2., 1.], [0.5, 3.]], dtype=DTYPE)),
            (None, torch.tensor([[2., -1.], [1., 0.]], dtype=DTYPE)),
            (torch.tensor([[0.5, 1.], [-1., 2.]], dtype=DTYPE), None),
        )
        for cls in (Shampoo, SCIShampoo):
            with self.subTest(optimizer=cls.__name__):
                stacked = [torch.nn.Parameter(torch.ones(2, 2, dtype=DTYPE)) for _ in range(2)]
                separate = [torch.nn.Parameter(p.detach().clone()) for p in stacked]
                defaults = {**DEFAULTS, "beta": 0.8}
                opt = cls(stacked, defaults.copy())
                independent = [cls([p], defaults.copy()) for p in separate]
                for step_grads in gradients:
                    for p, q, grad in zip(stacked, separate, step_grads):
                        p.grad = None if grad is None else grad.clone()
                        q.grad = None if grad is None else grad.clone()
                    opt.step()
                    for other in independent:
                        other.step()
                    for p, q in zip(stacked, separate):
                        torch.testing.assert_close(p, q)

    def test_negative_power_equivalent_and_invalid_power(self):
        results = []
        for power in (4, -0.25):
            p = torch.nn.Parameter(torch.ones(2, 2, dtype=DTYPE))
            p.grad = torch.tensor([[1.0, -2.0], [3.0, 4.0]], dtype=DTYPE)
            opt = Shampoo([p], {**DEFAULTS, "power": power})
            opt.step()
            results.append(p.detach().clone())
        torch.testing.assert_close(*results)
        with self.assertRaises(ValueError):
            ComputePower(torch.eye(2), 0)

    def test_checkpoint_roundtrip_and_closure(self):
        for cls in (Shampoo, SCIShampoo):
            with self.subTest(optimizer=cls.__name__):
                p = torch.nn.Parameter(torch.ones(2, 2, dtype=DTYPE))
                p.grad = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=DTYPE)
                opt = cls([p], DEFAULTS.copy())
                opt.step()
                checkpoint = copy.deepcopy(opt.state_dict())
                q = torch.nn.Parameter(p.detach().clone())
                restored = cls([q], DEFAULTS.copy())
                restored.load_state_dict(checkpoint)
                p.grad = torch.tensor([[0.5, 1.0], [-2.0, 3.0]], dtype=DTYPE)
                q.grad = p.grad.clone()

                def closure():
                    self.assertTrue(torch.is_grad_enabled())
                    return q.sum()

                opt.step()
                self.assertIsNotNone(restored.step(closure))
                torch.testing.assert_close(p, q)

    def test_invalid_shapes_and_sparse_gradients(self):
        for cls in (Shampoo, SCIShampoo):
            with self.subTest(optimizer=cls.__name__):
                with self.assertRaises(ValueError):
                    cls([torch.nn.Parameter(torch.ones(2))], DEFAULTS.copy())
                p = torch.nn.Parameter(torch.ones(2, 2))
                p.grad = torch.sparse_coo_tensor(
                    [[0], [1]], [1.0], (2, 2), check_invariants=True
                )
                with self.assertRaisesRegex(ValueError, "Sparse"):
                    cls([p], DEFAULTS.copy()).step()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_step_and_newton_schulz(self):
        for cls in (Shampoo, SCIShampoo):
            with self.subTest(optimizer=cls.__name__):
                p = torch.nn.Parameter(torch.ones(2, 2, device="cuda"))
                p.grad = torch.tensor([[1., -2.], [3., 4.]], device="cuda")
                cls([p], DEFAULTS.copy()).step()
                self.assertTrue(torch.isfinite(p).all())
                self.assertFalse(torch.equal(p, torch.ones_like(p)))
        matrix = torch.eye(2, device="cuda") * 2
        root = SqrtmNewtonSchulz(matrix)
        torch.testing.assert_close(root @ root, matrix)


if __name__ == "__main__":
    unittest.main()
