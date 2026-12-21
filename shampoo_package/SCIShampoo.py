import torch
from torch.optim import Optimizer
from functools import lru_cache
from pathlib import Path

if __package__:
    from .Grafting import AdagradGraft
else:
    from Grafting import AdagradGraft


@lru_cache(maxsize=1)
def _load_sci_extension():
    from torch.utils.cpp_extension import load_inline

    print("hello")
    csrc = Path(__file__).resolve().parent.parent / "csrc"
    return load_inline(
        name="sci_shampoo_cuda",
        cpp_sources=(
            "torch::Tensor LaunchSCI(torch::Tensor input, int64_t iterations, "
            "double epsilon, double tolerance);"
        ),
        cuda_sources='#include "sci_torch.cuh"',
        functions=["LaunchSCI"],
        extra_include_paths=[str(csrc)],
        with_cuda=True,
        verbose=True
    )


class SCIShampoo(Optimizer):
    def __init__(self, params, defaults):
        super().__init__(params, defaults)
        if "custom_sci_kernel" in defaults:
            self.kernel = defaults["custom_sci_kernel"]

        for group in self.param_groups:
            params = group["params"]
            if not params:
                continue
            first = params[0]
            if first.ndim != 2 or any(
                p.shape != first.shape or p.device != first.device or p.dtype != first.dtype
                for p in params
            ):
                raise ValueError("Each group must contain same-shaped 2D parameters on the same device and dtype.")

            m, n = first.shape
            state = self.state[first]
            state["L"] = first.new_zeros((len(params), m, m))
            state["R"] = first.new_zeros((len(params), n, n))
            state["graft_statistics"] = torch.zeros_like(torch.stack([p.detach() for p in params]))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params = group["params"]
            if not params:
                continue

            active = [i for i, p in enumerate(params) if p.grad is not None]
            if not active:
                continue
            if any(params[i].grad.is_sparse for i in active):
                raise ValueError("Sparse gradients are not supported.")
            if params[0].device.type != "cuda" or params[0].dtype != torch.float32:
                raise ValueError("SCIShampoo requires CUDA float32 parameters.")

            state = self.state[params[0]]
            L, R = state["L"], state["R"]
            grads = torch.stack([
                p.grad if p.grad is not None else torch.zeros_like(p)
                for p in params
            ])
            indices = torch.tensor(active, device=grads.device)
            g = grads[indices]
            beta = group["beta"]

            # Update statistics only for parameters that have gradients.
            next_L = torch.lerp(L[indices], g @ g.mT, 1 - beta)
            next_R = torch.lerp(R[indices], g.mT @ g, 1 - beta)

            if not self.kernel:
                print("no kernel")
                matrix_eps = group.get("matrix_eps", 1e-6)
                left = ComputePower(L[indices], 0.5, ridge_epsilon=matrix_eps)
                right = ComputePower(R[indices], 0.5, ridge_epsilon=matrix_eps)
                left = torch.linalg.inv(torch.linalg.cholesky(left))
                right = torch.linalg.inv(torch.linalg.cholesky(right))
                update = left @ g @ right.mT

            else:
                print("kernel")
                matrix_eps = group.get("matrix_eps", 1e-6)
                iterations = group.get("sci_iterations", 60)
                tolerance = group.get("sci_tolerance", 1e-5)
                extension = _load_sci_extension()
                left = extension.LaunchSCI(next_L.contiguous(), iterations, matrix_eps, tolerance)
                right = extension.LaunchSCI(next_R.contiguous(), iterations, matrix_eps, tolerance)
                update = left @ g @ right.mT

            L[indices] = next_L
            R[indices] = next_R
            graft = AdagradGraft(None, grads, statistics=state["graft_statistics"])
            graft.add_statistics(grads)
            graft_grad = graft.precondition_gradient(grads)[indices]
            graft_norm = torch.linalg.vector_norm(graft_grad, dim=(-2, -1), keepdim=True)
            update_norm = torch.linalg.vector_norm(update, dim=(-2, -1), keepdim=True)
            scaled = update * (graft_norm / update_norm.clamp_min(group.get("eps", 1e-12)))

            for i, delta in zip(active, scaled):
                params[i].add_(delta, alpha=-group["lr"])

        return loss
        
        