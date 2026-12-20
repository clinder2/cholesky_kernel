Development of new cholesky decomposition kernels for use in Shampoo speedups

## Optimizer prototypes

`shampoo_package.Shampoo` and `shampoo_package.SCIShampoo` take a parameter
iterable (or PyTorch parameter groups) and a defaults dictionary. Parameters in
each group must be 2-D tensors of the same shape, dtype, and device. For example:

```python
from shampoo_package.SCIShampoo import SCIShampoo

optimizer = SCIShampoo([model.layer.weight], {
    "lr": 0.01,
    "beta": 0.9,
    "matrix_eps": 1e-6,
})
```

Place differently shaped weights in separate groups; biases and other non-2-D
parameters need a different optimizer. `beta` controls exponential averaging
of the two gradient covariance matrices. `matrix_eps` is an absolute diagonal
damping value, applied before matrix powers. `Shampoo` also requires `power`:
use `4` (inverse fourth-root degree) or `-0.25` (equivalent exponent).
Both optimizers graft the resulting direction to an Adagrad update norm.
SCIShampoo takes the symmetric square root, then the lower Cholesky factor,
then its inverse; this generally differs from a symmetric inverse fourth root.
The current matrix-power implementation uses eigendecomposition for correctness,
not the custom CUDA kernel.

Run the CPU correctness tests from the repository root:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

## Standalone SCI CUDA kernel

`csrc/sci_kernel.cuh` provides `sci_launch` for batches of contiguous row-major
FP32 matrices. For each matrix it computes
`inverse(cholesky(sqrt(A + epsilon I)))`. This is a lower-triangular inverse
factor, not the symmetric matrix power `(A + epsilon I)^(-1/4)`. It is not yet
connected to PyTorch.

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