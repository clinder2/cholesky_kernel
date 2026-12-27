import ast
import csv
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from notebooks.profile_quadratic import (
    VARIANTS, QuadraticModel, get_lr, make_optimizer, prepare_timing_events,
    step, write_timings,
)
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

    def test_step_records_events_around_optimizer_on_current_stream(self):
        model = QuadraticModel(torch.eye(2), torch.ones(2, 2))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        stream = mock.sentinel.stream
        start, end = mock.Mock(), mock.Mock()
        calls = mock.Mock()
        calls.attach_mock(start, "start")
        calls.attach_mock(end, "end")
        original_step = optimizer.step

        def optimizer_step():
            calls.optimizer_step()
            return original_step()

        with mock.patch("torch.cuda.current_stream", return_value=stream) as current_stream, \
             mock.patch("torch.cuda.nvtx.range_push"), \
             mock.patch("torch.cuda.nvtx.range_pop"), \
             mock.patch.object(optimizer, "step", side_effect=optimizer_step), \
             mock.patch("builtins.print"):
            step(model, optimizer, 0, 10, (start, end))
        current_stream.assert_called_once_with(model.weight.device)
        self.assertEqual(calls.mock_calls, [
            mock.call.start.record(stream), mock.call.optimizer_step(),
            mock.call.end.record(stream),
        ])

    def test_prepare_events_initializes_and_synchronizes_stream(self):
        stream = mock.Mock()
        events = [mock.Mock() for _ in range(4)]
        with mock.patch("torch.cuda.current_stream", return_value=stream) as current_stream, \
             mock.patch("torch.cuda.Event", side_effect=events) as event:
            timings = prepare_timing_events(2, torch.device("cuda"))
        current_stream.assert_called_once_with(torch.device("cuda"))
        self.assertEqual(event.call_args_list, [mock.call(enable_timing=True)] * 4)
        self.assertEqual(timings, [(events[0], events[1]), (events[2], events[3])])
        for item in events:
            item.record.assert_called_once_with(stream)
        stream.synchronize.assert_called_once_with()

    def test_write_timings_preserves_iteration_order(self):
        first, second, end = mock.Mock(), mock.Mock(), mock.Mock()
        first.elapsed_time.return_value = 1.25
        second.elapsed_time.return_value = 3.5
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "timings.csv"
            with mock.patch("builtins.print"):
                write_timings(path, [(first, end), (second, end)])
            with path.open(newline="") as output:
                self.assertEqual(list(csv.reader(output)), [
                    ["iteration", "optimizer_step_ms"], ["0", "1.25"], ["1", "3.5"],
                ])
        first.elapsed_time.assert_called_once_with(end)
        second.elapsed_time.assert_called_once_with(end)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_step_events_measure_optimizer(self):
        model = QuadraticModel(torch.eye(2, device="cuda"),
                               torch.ones(2, 2, device="cuda"))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        timings = prepare_timing_events(1, model.weight.device)
        with mock.patch("builtins.print"):
            step(model, optimizer, 0, 10, timings[0])
        torch.cuda.synchronize(model.weight.device)
        self.assertEqual(len(timings), 1)
        self.assertGreater(timings[0][0].elapsed_time(timings[0][1]), 0)
        self.assertFalse(torch.equal(model.weight, torch.ones_like(model.weight)))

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
