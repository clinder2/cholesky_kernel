"""Run one quadratic optimizer workload under Nsight Systems."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "shampoo_package"))

import argparse
import math

import torch
from torch import nn

from shampoo_package.SCIShampoo import SCIShampoo
from shampoo_package.Shampoo import Shampoo
from shampoo_package.WhiteningShampoo import WhiteningShampoo


VARIANTS = ("shampoo", "scishampoo_torch", "scishampoo_custom", "whitening_torch", "whitening_custom")
LR_SCHEDULE = "constant"


def get_lr(iteration, total_iters, curr_lr, peak_lr=0.1, min_lr=0.001):
    """Linear warmup for 10%, constant to 80%, then cosine decay."""
    global LR_SCHEDULE
    if LR_SCHEDULE == "constant":
        return curr_lr
    if total_iters < 10 or not 0 <= iteration < total_iters:
        raise ValueError("Expected total_iters >= 10 and 0 <= iteration < total_iters.")
    if not 0 <= min_lr <= peak_lr:
        raise ValueError("Expected 0 <= min_lr <= peak_lr.")
    warmup_end = max(1, total_iters // 10)
    decay_start = max(warmup_end, 4 * total_iters // 5)
    if iteration < warmup_end:
        return peak_lr * (iteration + 1) / warmup_end
    if iteration < decay_start:
        return peak_lr
    progress = (iteration - decay_start) / max(1, total_iters - 1 - decay_start)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * progress))


class QuadraticModel(nn.Module):
    def __init__(self, a, initial_weight):
        super().__init__()
        self.register_buffer("a", a)
        self.weight = nn.Parameter(initial_weight.clone())

    def forward(self):
        residual = self.a @ self.weight - self.a
        return 0.5 * residual.square().sum()


def make_optimizer(variant, parameter, defaults={"lr": 0.1, "beta": 0.1, "matrix_eps": 10}):
    if variant == "shampoo":
        return Shampoo([parameter], {**defaults, "power": 4})
    if "whitening" in variant:
        if variant=="whitening_custom":
            defaults['custom_whitening_kernel'] = True
            return WhiteningShampoo([parameter], {**defaults})
        return WhiteningShampoo([parameter], {**defaults})
    if variant not in VARIANTS:
        raise ValueError(f"Unknown optimizer variant: {variant}")
    return SCIShampoo([parameter], {
        **defaults,
        "custom_sci_kernel": variant == "scishampoo_custom",
        "sci_iterations": 20,
        "sci_tolerance": 0.01,
    })


def step(model, optimizer, iteration, total_iters):
    for group in optimizer.param_groups:
        group["lr"] = get_lr(iteration, total_iters, group['lr'])
    optimizer.zero_grad(set_to_none=True)
    loss = model()
    loss.backward()
    torch.cuda.nvtx.range_push("optimizer.step")
    try:
        optimizer.step()
    finally:
        torch.cuda.nvtx.range_pop()
    print(loss)
    return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=.1)
    parser.add_argument("--beta", type=float, default=.85)
    parser.add_argument("--matrix_eps", type=float, default=10)
    parser.add_argument("--lr_schedule", type=str, default="WCD")
    args = parser.parse_args()
    if args.iterations < 10 or args.size < 1:
        parser.error("--iterations must be >= 10 and --size must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("Nsight profiling requires a CUDA-enabled PyTorch GPU runtime.")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    a = 0.5 * torch.rand(args.size, args.size, device=device) / math.sqrt(args.size)
    initial_weight = torch.rand(args.size, args.size, device=device)
    defaults = {'lr': args.lr, 'beta': args.beta, 'matrix_eps': args.matrix_eps}
    global LR_SCHEDULE
    LR_SCHEDULE = args.lr_schedule

    # Warm up CUDA and compile the extension outside the capture, then reset
    # the model and optimizer so all profiles start from the same state.
    warmup_model = QuadraticModel(a, initial_weight)
    warmup_optimizer = make_optimizer(args.variant, warmup_model.weight, defaults)
    for i in range(5):
        step(warmup_model, warmup_optimizer, i, args.iterations)
    torch.cuda.synchronize()
    del warmup_model, warmup_optimizer
    model = QuadraticModel(a, initial_weight)
    optimizer = make_optimizer(args.variant, model.weight, defaults)

    torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
    try:
        for i in range(args.iterations):
            step(model, optimizer, i, args.iterations)
        torch.cuda.synchronize()
    finally:
        torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
    final_loss = model().item()
    if not math.isfinite(final_loss) or not torch.isfinite(model.weight).all().item():
        raise RuntimeError(f"{args.variant} produced non-finite parameters or loss")
    print(f"{args.variant}: {args.iterations} iterations, final loss {final_loss:.8g}")


if __name__ == "__main__":
    main()
