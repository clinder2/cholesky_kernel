"""Lazy cuSolverDx extension build with the required CUDA device-link step."""

import importlib.util
import os
import shlex
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory


@lru_cache(maxsize=None)
def load_whitening_extension(sm):
    from setuptools import Distribution
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    root = os.environ.get("MATHDX_ROOT")
    cutlass = os.environ.get("CUTLASS_INCLUDE_DIR")
    if not root or not cutlass:
        raise RuntimeError("Set MATHDX_ROOT and CUTLASS_INCLUDE_DIR to build the whitening extension.")
    root = Path(root).expanduser().resolve()
    cutlass = Path(cutlass).expanduser().resolve()
    include = root / "include"
    lib = root / "lib"
    cusolverdx = lib / "libcusolverdx.a"
    if not (include / "cusolverdx.hpp").is_file() or not cusolverdx.is_file():
        raise RuntimeError(f"MATHDX_ROOT must contain include/cusolverdx.hpp and lib/libcusolverdx.a: {root}")
    if not (cutlass / "cutlass" / "cutlass.h").is_file():
        raise RuntimeError(f"CUTLASS_INCLUDE_DIR must contain cutlass/cutlass.h: {cutlass}")
    if not isinstance(sm, int) or sm < 100 or sm % 10:
        raise ValueError(f"Invalid CUDA architecture: {sm}")

    csrc = Path(__file__).resolve().parent.parent / "csrc"
    name = f"whitening_shampoo_cuda_sm{sm}"
    arch = sm // 10
    compile_arch = f"-gencode=arch=compute_{arch},code=lto_{arch}"
    link_arch = f"-arch=sm_{arch}"
    with TemporaryDirectory(prefix="whitening_extension_") as build_dir:
        build = Path(build_dir)
        cpp = build / "bindings.cpp"
        cuda = build / "kernels.cu"
        cpp.write_text(
            "#include <torch/extension.h>\n"
            "torch::Tensor LaunchChol(torch::Tensor);\n"
            "torch::Tensor LaunchTriInv(torch::Tensor);\n"
            "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n"
            '  m.def("LaunchChol", &LaunchChol);\n'
            '  m.def("LaunchTriInv", &LaunchTriInv);\n'
            "}\n"
        )
        cuda.write_text('#include "whitening_torch.cuh"\n')
        extension = CUDAExtension(
            name=name,
            sources=[str(cpp), str(cuda)],
            include_dirs=[str(csrc), str(include), str(cutlass)],
            extra_objects=[str(cusolverdx)],
            extra_compile_args={
                "cxx": ["-O2"],
                # MathDx's headers use CUDA half/bfloat16 operators and conversions.
                # These follow PyTorch's default -D flags in the nvcc command.
                "nvcc": [
                    "-O2", "-rdc=true",
                    "-U__CUDA_NO_HALF_OPERATORS__",
                    "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_HALF2_OPERATORS__",
                    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                    f"-DWHITENING_SM={sm}", compile_arch,
                ],
                "nvcc_dlink": ["-dlink", link_arch, "-dlto", f"-L{lib}", "-lcusolverdx"],
            },
        )
        # PyTorch's Ninja device-link rule does not quote its argument list.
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
            raise RuntimeError(f"Could not load whitening extension from {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
