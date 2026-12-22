import ast
import json
import math
import unittest
from pathlib import Path

import torch

from notebooks.profile_quadratic import VARIANTS, QuadraticModel, get_lr, make_optimizer
from shampoo_package.SCIShampoo import SCIShampoo
from shampoo_package.Shampoo import Shampoo


class QuadraticProfilingTests(unittest.TestCase):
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
        values = [get_lr(i, 1000) for i in range(1000)]
        self.assertAlmostEqual(values[0], 0.001)
        self.assertAlmostEqual(values[99], 0.1)
        self.assertAlmostEqual(values[100], 0.1)
        self.assertAlmostEqual(values[799], 0.1)
        self.assertAlmostEqual(values[800], 0.1)
        self.assertAlmostEqual(values[-1], 0.001)
        self.assertTrue(all(a <= b for a, b in zip(values[:99], values[1:100])))
        self.assertTrue(all(a >= b for a, b in zip(values[800:-1], values[801:])))
        self.assertTrue(all(math.isfinite(value) for value in values))
        with self.assertRaises(ValueError):
            get_lr(1000, 1000)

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
