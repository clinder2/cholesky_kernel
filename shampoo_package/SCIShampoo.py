import torch
from torch.optim import Optimizer
from functools import lru_cache
from pathlib import Path

if __package__:
    from .Grafting import AdagradGraft
    from .utils import SqrtmNewtonSchulz
else:
    from Grafting import AdagradGraft
    from utils import SqrtmNewtonSchulz


@lru_cache(maxsize=1)
def _load_sci_extension():
    from torch.utils.cpp_extension import load_inline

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
        self.kernel = defaults.get("custom_sci_kernel", False)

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
            if self.kernel and (params[0].device.type != "cuda" or params[0].dtype != torch.float32):
                raise ValueError("Custom SCIShampoo requires CUDA float32 parameters.")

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

            matrix_eps = group.get("matrix_eps", 1e-6)
            if not self.kernel:
                if matrix_eps <= 0:
                    raise ValueError("matrix_eps must be positive.")
                iterations = group.get("sci_iterations", 60)
                tolerance = group.get("sci_tolerance", 1e-5)
                if iterations < 1 or tolerance <= 0:
                    raise ValueError("sci_iterations and sci_tolerance must be positive.")
                left_input = next_L + matrix_eps * torch.eye(
                    next_L.shape[-1], dtype=next_L.dtype, device=next_L.device
                )
                right_input = next_R + matrix_eps * torch.eye(
                    next_R.shape[-1], dtype=next_R.dtype, device=next_R.device
                )
                left = SqrtmNewtonSchulz(left_input, num_iters=iterations, tolerance=tolerance)
                right = SqrtmNewtonSchulz(right_input, num_iters=iterations, tolerance=tolerance)
                for root, matrix in ((left, left_input), (right, right_input)):
                    residual = torch.linalg.matrix_norm(root @ root - matrix, dim=(-2, -1))
                    norm = torch.linalg.matrix_norm(matrix, dim=(-2, -1))
                    if not torch.isfinite(root).all() or torch.any(residual > tolerance * norm):
                        raise RuntimeError("Newton--Schulz square root did not converge.")
                left = (left + left.mT) * 0.5
                right = (right + right.mT) * 0.5
                left = torch.linalg.inv(torch.linalg.cholesky(left))
                right = torch.linalg.inv(torch.linalg.cholesky(right))

            else:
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
        
        