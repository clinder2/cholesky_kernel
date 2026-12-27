import torch
from torch.optim import Optimizer
from functools import lru_cache
from pathlib import Path
import importlib.util
import os
import shlex
from tempfile import TemporaryDirectory

if __package__:
    from .Grafting import AdagradGraft
    from .utils import SqrtmNewtonSchulz
else:
    from Grafting import AdagradGraft
    from utils import SqrtmNewtonSchulz


@lru_cache(maxsize=None)
def _load_sci_extension(sm):
    from setuptools import Distribution
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    root = os.environ.get("MATHDX_ROOT")
    cutlass = os.environ.get("CUTLASS_INCLUDE_DIR")
    if not root or not cutlass:
        raise RuntimeError("Set MATHDX_ROOT and CUTLASS_INCLUDE_DIR to build the SCI extension.")
    root = Path(root).expanduser().resolve()
    cutlass = Path(cutlass).expanduser().resolve()
    library = root / "lib" / "libcusolverdx.a"
    if not (root / "include" / "cusolverdx.hpp").is_file() or not library.is_file():
        raise RuntimeError(f"MATHDX_ROOT must contain include/cusolverdx.hpp and lib/libcusolverdx.a: {root}")
    if not (cutlass / "cutlass" / "cutlass.h").is_file():
        raise RuntimeError(f"CUTLASS_INCLUDE_DIR must contain cutlass/cutlass.h: {cutlass}")
    if not isinstance(sm, int) or sm < 100 or sm % 10:
        raise ValueError(f"Invalid CUDA architecture: {sm}")
    csrc = Path(__file__).resolve().parent.parent / "csrc"
    name = f"sci_shampoo_cuda_sm{sm}"
    arch = sm // 10
    with TemporaryDirectory(prefix="sci_extension_") as build_dir:
        build = Path(build_dir)
        cpp, cuda = build / "bindings.cpp", build / "kernels.cu"
        cpp.write_text(
            "#include <torch/extension.h>\n"
            "torch::Tensor LaunchSCI(torch::Tensor, int64_t, double, double);\n"
            'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("LaunchSCI", &LaunchSCI); }\n'
        )
        cuda.write_text('#include "sci_torch.cuh"\n')
        extension = CUDAExtension(
            name=name,
            sources=[str(cpp), str(cuda)],
            include_dirs=[str(csrc), str(root / "include"), str(cutlass)],
            libraries=["cublas"],
            extra_objects=[str(library)],
            extra_compile_args={
                "cxx": ["-O2"],
                "nvcc": [
                    "-O2", "-rdc=true",
                    "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                    f"-DWHITENING_SM={sm}", f"-gencode=arch=compute_{arch},code=lto_{arch}",
                ],
                "nvcc_dlink": ["-dlink", f"-arch=sm_{arch}", "-dlto",
                               f"-L{library.parent}", "-lcusolverdx"],
            },
        )
        extension.extra_compile_args["nvcc_dlink"] = [
            shlex.quote(arg) for arg in extension.extra_compile_args["nvcc_dlink"]
        ]
        dist = Distribution({"name": name, "ext_modules": [extension],
                             "cmdclass": {"build_ext": BuildExtension}})
        command = dist.get_command_obj("build_ext")
        command.build_lib = str(build / "lib")
        command.build_temp = str(build / "temp")
        command.ensure_finalized()
        command.run()
        module_path = command.get_ext_fullpath(name)
        spec = importlib.util.spec_from_file_location(name, module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load SCI extension from {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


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
                # left_input = next_L + matrix_eps * torch.eye(
                #     next_L.shape[-1], dtype=next_L.dtype, device=next_L.device
                # )
                # right_input = next_R + matrix_eps * torch.eye(
                #     next_R.shape[-1], dtype=next_R.dtype, device=next_R.device
                # )
                left = SqrtmNewtonSchulz(next_L, num_iters=iterations, tolerance=tolerance)
                right = SqrtmNewtonSchulz(next_R, num_iters=iterations, tolerance=tolerance)
                # for root, matrix in ((left, left_input), (right, right_input)):
                #     residual = torch.linalg.matrix_norm(root @ root - matrix, dim=(-2, -1))
                #     norm = torch.linalg.matrix_norm(matrix, dim=(-2, -1))
                #     if not torch.isfinite(root).all(): #or torch.any(residual > tolerance * norm):
                #         raise RuntimeError("Newton--Schulz square root did not converge.")
                left = (left + left.mT) * 0.5 + matrix_eps * torch.eye(
                    left.shape[-1], dtype=left.dtype, device=left.device
                )
                right = (right + right.mT) * 0.5 + matrix_eps * torch.eye(
                    right.shape[-1], dtype=right.dtype, device=right.device
                )
                left = torch.linalg.solve_triangular(torch.linalg.cholesky(left), torch.eye(
                    next_L.shape[-1], dtype=next_L.dtype, device=next_L.device
                ), upper=False)
                right = torch.linalg.solve_triangular(torch.linalg.cholesky(right), torch.eye(
                    next_R.shape[-1], dtype=next_R.dtype, device=next_R.device
                ), upper=False)

            else:
                iterations = group.get("sci_iterations", 60)
                tolerance = group.get("sci_tolerance", 1e-5)
                major, minor = torch.cuda.get_device_capability(next_L.device)
                extension = _load_sci_extension(major * 100 + minor * 10)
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
        
        