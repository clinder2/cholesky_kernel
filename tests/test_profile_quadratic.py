import ast
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from notebooks.profile_quadratic import VARIANTS, QuadraticModel, get_lr, make_optimizer
from shampoo_package.SCIShampoo import SCIShampoo
from shampoo_package.Shampoo import Shampoo


class QuadraticProfilingTests(unittest.TestCase):
    def test_notebook_whitening_environment(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "profiling.ipynb"
        notebook = json.loads(path.read_text())
        cell = ast.parse("".join(notebook["cells"][-1]["source"]))
        setup = next(node for node in cell.body if isinstance(node, ast.If)
                     and isinstance(node.test, ast.Compare)
                     and isinstance(node.test.left, ast.Constant)
                     and node.test.left.value == "whitening_custom")
        code = compile(ast.Module(body=[setup], type_ignores=[]), str(path), "exec")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "mathdx"
            cutlass = Path(directory) / "cutlass"
            for file in (root / "include/cusolverdx.hpp", root / "lib/libcusolverdx.a",
                         cutlass / "cutlass/cutlass.h"):
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            env = {"MATHDX_ROOT": str(root), "CUTLASS_INCLUDE_DIR": str(cutlass)}
            exec(code, {"env": env, "variants": ("whitening_custom",), "Path": Path, "os": os})
            self.assertEqual(env["MATHDX_ROOT"], str(root.resolve()))
            self.assertEqual(env["CUTLASS_INCLUDE_DIR"], str(cutlass.resolve()))
            bundled = root / "external/cutlass/include/cutlass/cutlass.h"
            bundled.parent.mkdir(parents=True)
            bundled.touch()
            env = {"MATHDX_ROOT": str(root)}
            exec(code, {"env": env, "variants": ("whitening_custom",), "Path": Path, "os": os})
            self.assertEqual(env["CUTLASS_INCLUDE_DIR"], str(bundled.parent.parent.resolve()))
            bundled.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "cutlass.h"):
                exec(code, {"env": {"MATHDX_ROOT": str(root)},
                            "variants": ("whitening_custom",), "Path": Path, "os": os})
            exec(code, {"env": {}, "variants": ("shampoo",), "Path": Path, "os": os})

    def test_notebook_variants_are_complete_worker_choices(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "profiling.ipynb"
        notebook = json.loads(path.read_text())
        cell = ast.parse("".join(notebook["cells"][-1]["source"]))
        assignments = [
            node for node in cell.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "variants"
                    for target in node.targets)
        ]
        self.assertEqual(len(assignments), 1)
        variants = ast.literal_eval(assignments[0].value)
        self.assertIsInstance(variants, tuple)
        self.assertTrue(variants)
        self.assertTrue(all(variant in VARIANTS for variant in variants))

    def test_schedule_boundaries_and_monotonicity(self):
        with mock.patch("notebooks.profile_quadratic.LR_SCHEDULE", "WCD"):
            values = [get_lr(i, 1000, 0.1) for i in range(1000)]
            with self.assertRaises(ValueError):
                get_lr(1000, 1000, 0.1)
        self.assertAlmostEqual(values[0], 0.001)
        self.assertAlmostEqual(values[99], 0.1)
        self.assertAlmostEqual(values[100], 0.1)
        self.assertAlmostEqual(values[799], 0.1)
        self.assertAlmostEqual(values[800], 0.1)
        self.assertAlmostEqual(values[-1], 0.001)
        self.assertTrue(all(a <= b for a, b in zip(values[:99], values[1:100])))
        self.assertTrue(all(a >= b for a, b in zip(values[800:-1], values[801:])))
        self.assertTrue(all(math.isfinite(value) for value in values))
        with mock.patch("notebooks.profile_quadratic.LR_SCHEDULE", "constant"):
            self.assertEqual(get_lr(0, 1000, 0.3), 0.3)

    def test_sci_torch_quadratic_loss_decreases(self):
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            torch.manual_seed(42)
            n = 128
            a = 0.5 * torch.rand(n, n) / math.sqrt(n)
            model = QuadraticModel(a, torch.rand(n, n))
            optimizer = make_optimizer("scishampoo_torch", model.weight,
                                       {"lr": 0.3, "beta": 0.85, "matrix_eps": 10})
            initial_loss = model().item()
            for _ in range(20):
                optimizer.zero_grad(set_to_none=True)
                loss = model()
                loss.backward()
                optimizer.step()
            self.assertLess(model().item(), initial_loss * 0.5)
        finally:
            torch.set_num_threads(threads)

    def test_objective_gradient(self):
        a = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64)
        weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
        model = QuadraticModel(a, weight)
        model().backward()
        torch.testing.assert_close(model.weight.grad, a.mT @ (a @ weight - a))

    def test_optimizer_variants(self):
        p = torch.nn.Parameter(torch.ones(2, 2))
        self.assertIsInstance(make_optimizer("shampoo", p), Shampoo)
        default = make_optimizer("scishampoo_torch", p)
        custom = make_optimizer("scishampoo_custom", p)
        self.assertIsInstance(default, SCIShampoo)
        self.assertFalse(default.kernel)
        self.assertTrue(custom.kernel)
        with self.assertRaises(ValueError):
            make_optimizer("unknown", p)


if __name__ == "__main__":
    unittest.main()
