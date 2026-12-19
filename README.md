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