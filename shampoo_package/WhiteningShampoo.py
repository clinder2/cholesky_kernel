import math

import torch
from torch.optim import Optimizer

if __package__:
    from .Grafting import AdagradGraft
    from .whitening_extension import load_whitening_extension
else:
    from Grafting import AdagradGraft
    from whitening_extension import load_whitening_extension


def _whitening_factor(matrix, epsilon, extension):
    eye = torch.eye(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
    if extension is None:
        lower = torch.linalg.cholesky(matrix + epsilon * eye)
        inverse = torch.linalg.inv(lower + epsilon * eye)
        return torch.linalg.cholesky(inverse.T @ inverse + epsilon * eye)
    lower = extension.LaunchChol((matrix + epsilon * eye).unsqueeze(0).contiguous())[0]
    inverse = extension.LaunchTriInv((lower + epsilon * eye).unsqueeze(0).contiguous())[0]
    return extension.LaunchChol((inverse.T @ inverse + epsilon * eye).unsqueeze(0).contiguous())[0]


class WhiteningShampoo(Optimizer):
    """Whitening preconditioning with Adagrad grafting."""

    def __init__(self, groups, defaults):
        super().__init__(groups, defaults)
        self.kernel = defaults.get("custom_whitening_kernel", False)
        self.cache = {}
        self.iter = 0
        self.fails = 0
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError("WhiteningShampoo requires 2D parameters.")
                self.state[p]["graft"] = AdagradGraft(None, p)
                self.state[p]["L"] = torch.eye(p.shape[0], device=p.device, dtype=p.dtype)
                self.state[p]["R"] = torch.eye(p.shape[1], device=p.device, dtype=p.dtype)
                self.cache[p] = {
                    "Lp": torch.eye(p.shape[0], device=p.device, dtype=p.dtype),
                    "Rp": torch.eye(p.shape[1], device=p.device, dtype=p.dtype),
                }

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise ValueError("Sparse gradients are not supported.")
                custom = group.get("custom_whitening_kernel", self.kernel)
                if custom and (p.device.type != "cuda" or p.dtype != torch.float32):
                    raise ValueError("Custom WhiteningShampoo requires CUDA float32 parameters.")
                if custom and (min(p.shape) < 1 or max(p.shape) > 32):
                    raise ValueError("Custom WhiteningShampoo supports dimensions 1..32.")
                epsilon = group.get("epsilon", group.get("matrix_eps", 0.001))
                if not math.isfinite(epsilon) or epsilon <= 0:
                    raise ValueError("epsilon must be positive and finite.")
                extension = None
                if custom:
                    major, minor = torch.cuda.get_device_capability(p.device)
                    extension = load_whitening_extension(major * 100 + minor * 10)

                state = self.state[p]
                beta = group["beta"]
                next_l = torch.lerp(state["L"], grad @ grad.T, 1 - beta)
                next_r = torch.lerp(state["R"], grad.T @ grad, 1 - beta)

                left = _whitening_factor(next_l, epsilon, extension)
                right = _whitening_factor(next_r, epsilon, extension)
                update = left @ grad @ right.T / torch.trace(left)

                state["L"].copy_(next_l)
                state["R"].copy_(next_r)
                graft = state["graft"]
                graft.add_statistics(grad)
                graft_grad = graft.precondition_gradient(grad)
                scaled = update * (torch.linalg.norm(graft_grad) /
                                   (torch.linalg.norm(update) + 1e-8))
                p.add_(scaled, alpha=-group["lr"])
        self.iter += 1
        return loss
