import torch
from torch.optim import Optimizer

if __package__:
    from .utils import ComputePower
    from .Grafting import AdagradGraft
else:
    from utils import ComputePower
    from Grafting import AdagradGraft


class Shampoo(Optimizer):
    def __init__(self, params, defaults):
        super().__init__(params, defaults)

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

            power = group["power"]
            # Accept either the inverse-root degree (4) or the exponent (-0.25).
            degree = -1.0 / power if power < 0 else power
            matrix_eps = group.get("matrix_eps", 1e-6)
            if degree <= 0:
                raise ValueError("power must be nonzero.")
            left = ComputePower(next_L, degree, ridge_epsilon=matrix_eps, relative_epsilon=False)
            right = ComputePower(next_R, degree, ridge_epsilon=matrix_eps, relative_epsilon=False)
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
        