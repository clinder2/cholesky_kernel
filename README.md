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
active step the custom implementation uses `torch.utils.cpp_extension.load_inline`
to build the CUDA extension, requiring a
CUDA-enabled PyTorch installation, CUDA toolkit (nvcc), a compatible host C++
compiler, and Ninja. Subsequent calls reuse the extension. The wrapper checks
the kernel's per-matrix status on the host, synchronizing the current stream;
failed convergence raises an error rather than applying invalid updates.
`sci_iterations` and `sci_tolerance` control Newton-Schulz convergence checks.

The final cell of `notebooks/profiling.ipynb` runs three separate Nsight Systems
profiles of the quadratic workload in `notebooks/profile_quadratic.py`: Shampoo,
SCIShampoo with PyTorch, and SCIShampoo with the custom CUDA kernel. Each uses
the same seed, initialization, and 1,000-step schedule: 10% linear warmup, a
constant rate through 80%, then cosine decay. A separate five-step prewarm
occurs before capture and the optimizer state is reset. It requires a Colab GPU,
Nsight Systems (`nsys`), a mounted Google Drive, and the CUDA extension build
prerequisites. Reports are recorded locally and copied to a timestamped
`MyDrive/cholesky_kernel/traces/nsight_*` directory as `.nsys-rep` files.
Open them in the Nsight Systems desktop UI. The custom wrapper synchronizes to
check errors, so its synchronization overhead is included in its profile.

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

For `N <= 32` the original single-block fused implementation uses four shared
matrix buffers. Larger matrices use a multi-launch pipeline: Newton-Schulz
matrix multiplications and blocked Cholesky updates use 16 x 16 shared-memory
tiles and global workspace. Cholesky's diagonal panels are sequential, and
inversion uses one block per matrix with independent column solves. It
supports `1 <= N <= 46340` and batches up to 65535, subject to GPU memory and
launch limits. This upper dimension bound is an indexing limit, not a practical
performance recommendation. Positive damping, iteration count and residual
tolerance are required. Input must be finite, symmetric, and positive semidefinite before
damping. For each input, the device `info` array reports `SCI_SUCCESS`,
`SCI_INVALID_INPUT`, `SCI_SQRT_NOT_CONVERGED`, or
`SCI_NOT_POSITIVE_DEFINITE`; failures write NaNs to that output. Check both the
launch return value and the status array after the stream completes. The
iteration checks both the square-root residual and the inverse-root consistency
residual. These do not guarantee accurate inverse factors for ill-conditioned
inputs; choose damping and validate error for the workload.
Input and output buffers must not overlap. This version prioritizes clarity over
performance and has not been benchmarked.

For `N > 32`, allocate `sci_workspace_bytes(N, batch)` bytes of device memory
and pass it as the last two arguments to `sci_launch`, after the CUDA stream:

```cpp
size_t bytes = sci_workspace_bytes(n, batch);
void* workspace = nullptr;
// Check each CUDA return value in production.
cudaMalloc(&workspace, bytes);
sci_launch(a, output, info, n, batch, iterations, epsilon, tolerance,
           stream, workspace, bytes);
cudaStreamSynchronize(stream);  // Then check info and release workspace.
cudaFree(workspace);
```

The workspace, input, output and status buffers must not overlap, and must
remain valid until the stream completes. A launch error after an earlier launch
may still leave work running on the stream. The workspace holds five FP32
matrices per batch element plus one float per element of the batch.

With the CUDA toolkit and a CUDA GPU, run the standalone numerical tests:

```sh
nvcc -std=c++14 -O2 tests/test_sci_kernel.cu -o /tmp/test_sci_kernel
/tmp/test_sci_kernel
compute-sanitizer --tool memcheck /tmp/test_sci_kernel
compute-sanitizer --tool racecheck /tmp/test_sci_kernel
```