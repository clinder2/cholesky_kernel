Development of new cholesky decomposition kernels for use in Shampoo speedups

## Optimizer prototypes

`shampoo_package.Shampoo` and `shampoo_package.SCIShampoo` take a parameter
iterable (or PyTorch parameter groups) and a defaults dictionary. Parameters in
each group must be 2-D tensors of the same shape, dtype, and device. For example:

```python
from shampoo_package.SCIShampoo import SCIShampoo

optimizer = SCIShampoo([model.layer.weight], {  # weight must be CUDA float32
    "lr": 0.01,
    "beta": 0.9,
    "matrix_eps": 1e-6,
    "sci_iterations": 60,
    "sci_tolerance": 1e-5,
})
```

Place differently shaped weights in separate groups; biases and other non-2-D
parameters need a different optimizer. `beta` controls exponential averaging
of the two gradient covariance matrices. `matrix_eps` is an absolute diagonal
damping value, applied before matrix powers. `Shampoo` also requires `power`:
use `4` (inverse fourth-root degree) or `-0.25` (equivalent exponent).
Shampoo converts the exponent to its positive degree before passing it to the
iterative `ComputePower`, which computes the inverse p-th root. Direct calls to
`ComputePower` use an estimated-eigenvalue-relative ridge by default; Shampoo
uses the absolute `matrix_eps` ridge instead. SCIShampoo's default path uses
Newton--Schulz for the positive square root, then Cholesky and inverse.
Both optimizers graft the resulting direction to an Adagrad update norm.
SCIShampoo takes the symmetric square root, then the lower Cholesky factor,
then its inverse; this generally differs from a symmetric inverse fourth root.
SCIShampoo uses the PyTorch implementation by default; set
`custom_sci_kernel=True` to use the CUDA float32 implementation. On its first
active step the custom implementation builds a CUDA extension with cuSolverDx
device linking, requiring CUDA-enabled PyTorch, nvcc, a compatible C++ compiler,
Ninja, and the MathDx and CUTLASS paths described below. Subsequent calls reuse
the extension. The wrapper checks per-matrix status on the host, synchronizing
the current stream. The custom square-root residual checks currently reject
nonfinite results only; `sci_tolerance` is validated but not applied to those
checks.

The final cell of `notebooks/profiling.ipynb` profiles the selected `variants`
of the quadratic workload in `notebooks/profile_quadratic.py`. For each variant
it runs an unprofiled CUDA-event timing pass, then a separate Nsight Compute
capture. Both use the same seed, initialization, and optimizer settings. A
five-step prewarm occurs before each run and the optimizer state is reset.
The cell requires a Colab GPU, Nsight Compute (`ncu`), a mounted Google Drive,
and any prerequisites for selected custom CUDA extensions. It copies the
per-step `<variant>_timings.csv` and `.ncu-rep` files to a timestamped
`MyDrive/cholesky_kernel/traces/nsight_*` directory. The CSV's zero-based
iteration and milliseconds cover `optimizer.step()` only, excluding forward and
backward. Events measure elapsed time on the current CUDA stream, including
stream idle time from host synchronization; they are not sums of kernel times
or full CPU wall time. The timing pass is separate because profiler replay
changes execution time. The Compute report captures only the first 20
optimizer kernels, not a complete step. For a direct timing run, invoke the
worker with `--timings-csv /path/to/timings.csv` outside any profiler.

Run the SCI extension tests from the repository root (CUDA tests are skipped
without a CUDA GPU):

```sh
.venv/bin/python -m unittest discover -s tests -p test_sci_extension.py -v
```

## Standalone SCI CUDA kernel

`csrc/sci_kernel.cuh` provides `sci_launch` for batches of contiguous row-major
FP32 matrices. For each matrix it computes
`inverse(cholesky(sqrt(A + epsilon I)))`. This is a lower-triangular inverse
factor, not the symmetric matrix power `(A + epsilon I)^(-1/4)`. The SCIShampoo
optimizer calls this through the PyTorch wrapper in `csrc/sci_torch.cuh`.

For all sizes the multi-launch pipeline uses batched cuBLAS GEMM for the
Newton--Schulz iterations, 16 x 16 cuSolverDx POTRF diagonal tiles with custom
panel and trailing Cholesky updates, and tiled cuSolverDx TRSM solves with
cuBLAS GEMM updates for the triangular inverse. Partial diagonal tiles are
padded with an identity. Initialization validates each matrix and computes
its damped Frobenius norm with a block-wide double-precision reduction; that
norm scales the Newton--Schulz iteration and its result. It
supports `1 <= N <= 46340` and batches up to 65535, subject to GPU memory and
launch limits. This upper dimension bound is an indexing limit, not a practical
performance recommendation. Positive damping, iteration count and residual
tolerance are required. Input must be finite, symmetric, and positive semidefinite before
damping. For each input, the device `info` array reports `SCI_SUCCESS`,
`SCI_INVALID_INPUT`, `SCI_SQRT_NOT_CONVERGED`, or
`SCI_NOT_POSITIVE_DEFINITE`; failures write NaNs to that output. Check both the
launch return value and the status array after the stream completes. The
iteration checks whether the square-root and inverse-root residuals are finite,
but does not currently enforce the tolerance. This does not guarantee accurate inverse factors for ill-conditioned
inputs; choose damping and validate error for the workload.
Input and output buffers must not overlap. This version prioritizes clarity over
performance and has not been benchmarked.

For every size, allocate `sci_workspace_bytes(N, batch)` bytes of device memory.
Pass a cuBLAS handle configured for the same stream and host pointer mode:

```cpp
size_t bytes = sci_workspace_bytes(n, batch);
void* workspace = nullptr;
cublasHandle_t handle;
// Check each CUDA return value in production.
cublasCreate(&handle);
cublasSetStream(handle, stream);
cudaMalloc(&workspace, bytes);
sci_launch(a, output, info, n, batch, iterations, epsilon, tolerance,
           stream, workspace, bytes, handle);
cudaStreamSynchronize(stream);  // Then check info and release workspace.
cudaFree(workspace);
cublasDestroy(handle);
```

The workspace, input, output and status buffers must not overlap, and must
remain valid until the stream completes. A launch error after an earlier launch
may still leave work running on the stream. The workspace holds five FP32
matrices per batch element plus one float per element of the batch.

With the CUDA toolkit and a CUDA GPU, run the standalone numerical tests:

```sh
nvcc -std=c++17 -O2 -dlto -arch=sm_80 -DWHITENING_SM=800 \
  -I"$MATHDX_ROOT/include" -I"$CUTLASS_INCLUDE_DIR" \
  tests/test_sci_kernel.cu -L"$MATHDX_ROOT/lib" -lcusolverdx -lcublas \
  -o /tmp/test_sci_kernel
/tmp/test_sci_kernel
compute-sanitizer --tool memcheck /tmp/test_sci_kernel
compute-sanitizer --tool racecheck /tmp/test_sci_kernel
```

## cuSolverDx whitening primitives

`csrc/whitening_kernel.cuh` provides a reusable block-collective `tri_inv`
helper and a standalone `launch_tri_inv<SM>()`. It solves `L X = I` with
cuSolverDx 0.2 TRSM for contiguous batches of row-major 32 x 32 FP32 lower
triangular matrices. The GPU architecture is a compile-time parameter, for
example `800` for SM 8.0; the launcher checks it against the current GPU.
This is a building block only, not the complete fused whitening optimizer.

`WhiteningShampoo` defaults to PyTorch operations. Set
`custom_whitening_kernel=True` in its defaults or parameter group to use the
custom Cholesky and triangular-inverse kernels, retaining the PyTorch matrix
multiplications and the same `epsilon` damping at all three stages. If
`epsilon` is not supplied, `matrix_eps` is used, then 0.001. The custom path
requires CUDA float32 parameters with both dimensions between 1 and 32. It
pads smaller matrices to 32 using an identity block. Kernel failures raise an
exception; status checks synchronize the current stream.

The whitening extension is built lazily per GPU architecture. cuSolverDx
requires device LTO linking, which PyTorch's `load_inline` does not expose, so
this extension uses PyTorch's `CUDAExtension` with a device-link step instead.
CUDA source is compiled to architecture-specific LTO IR, then device-linked
with `-dlto` and the target GPU architecture against cuSolverDx. The same
static library is also linked into the host extension to resolve CUDA
registration symbols.
The whitening CUDA compilation also re-enables CUDA half and bfloat16
operators and conversions needed by MathDx headers.
Install cuSolverDx 0.2 and its prerequisites as described below, and set:

```sh
export MATHDX_ROOT=/path/to/nvidia/mathdx/25.06
export CUTLASS_INCLUDE_DIR=/path/to/cutlass/include
python -m unittest discover -s tests -p test_whitening_extension.py -v
```

The builder expects `MATHDX_ROOT/include/cusolverdx.hpp`,
`MATHDX_ROOT/lib/libcusolverdx.a`, and `CUTLASS_INCLUDE_DIR/cutlass/cutlass.h`.
The final profiling notebook cell defaults to the MathDx 26.10 CUDA 13 archive
extracted under `/opt/nvidia` and its bundled CUTLASS headers. Set
`MATHDX_ROOT` and `CUTLASS_INCLUDE_DIR` in the notebook environment to override
those paths. The cell checks the required files before starting Nsight.
It requires Ninja, a compatible CUDA toolkit and an x86-64 Linux MathDx static
library. GPU integration tests run when CUDA and both environment variables
are available.

The same header provides block-collective `chol` and
`launch_chol<SM, N>()` for batched row-major FP32 positive-definite matrices
(`N=32` by default, fixed at compile time). It reads only the lower input
triangle and writes a lower Cholesky factor with a zero upper triangle.
Input, output and `info` must be disjoint and remain alive until stream
completion. For each matrix `info` is 0 on success, a positive 1-based index
of a non-positive-definite leading minor, -1 for a nonfinite lower-triangle
input, and -2 for a nonfinite factor. The output is all NaNs on failure.

The TRSM launch is asynchronous. Keep input, output and `info` device buffers
disjoint and alive until the stream completes; inspect every `info` entry:
0 means success, a positive value is a 1-based zero-diagonal index, -1 means
nonfinite lower-triangle input, and -2 means nonfinite output. Failed matrices
contain NaNs. TRSM itself does not report singularity or check conditioning,
so a successful status is not a guarantee of numerical accuracy.

cuSolverDx 0.2 is part of MathDx 25.06 and requires its headers, commonDx and
CUTLASS dependencies, and device-LTO linking against `libcusolverdx`. For an
x86-64 Linux CUDA machine with MathDx installed, use the actual package paths
and your GPU architecture, for example:

```sh
nvcc -std=c++17 -dlto -arch=sm_80 -DTRI_INV_ARCH=800 \
  -I/path/to/mathdx/include -I/path/to/cutlass/include \
  tests/test_whitening_kernel.cu -L/path/to/mathdx/lib -lcusolverdx \
  -o /tmp/test_whitening_kernel
/tmp/test_whitening_kernel
compute-sanitizer --tool memcheck /tmp/test_whitening_kernel
compute-sanitizer --tool racecheck /tmp/test_whitening_kernel
```

See the [cuSolverDx 0.2 installation guide](https://docs.nvidia.com/cuda/cusolverdx/0.2.0/get_started/installation.html)
for platform-specific library and device-link requirements.