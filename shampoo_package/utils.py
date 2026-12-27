import torch

def SqrtmNewtonSchulz(A, num_iters=10, tolerance=None):
    """
    Computes the matrix square root of a positive semi-definite matrix using
    the Newton-Schulz iterative method in PyTorch.

    Args:
        A (torch.Tensor): A batch of square positive semi-definite matrices
                        of shape (*, n, n).
        num_iters (int): The number of iterations to run the algorithm.

    Returns:
        torch.Tensor: The matrix square root of A.
    """
    
    # Ensure input matrix has at least two dimensions
    if A.dim() < 2:
        raise ValueError(f"Input dimension equals {A.dim()}, expected at least 2")
    
    # Get the batch dimensions and matrix size
    batch_dims = A.shape[:-2]
    n = A.size(-1)
    
    # Check if the matrix is square
    if A.size(-1) != A.size(-2):
        raise ValueError("Input matrices must be square.")
    
    # Scale the matrices by their Frobenius norm for stable convergence
    # Frobenius norm is computed over the last two dimensions
    norm_A = torch.norm(A, p='fro', dim=(-2, -1), keepdim=True)
    
    # Handle the case where norm is close to zero to avoid division issues
    norm_A = torch.where(norm_A < 1e-8, 1e-8 * torch.ones_like(norm_A), norm_A)
    
    # Normalize the matrix and prepare the inverse estimate
    Y = A / norm_A
    I = torch.eye(n, n, dtype=A.dtype, device=A.device).expand(*batch_dims, n, n)
    Z = I.clone()
    
    # Perform Newton-Schulz iterations
    converged = torch.zeros(batch_dims, dtype=torch.bool, device=A.device)
    for _ in range(num_iters):
        T = 0.5 * (3.0 * I - Z@Y)
        next_Y = Y@T
        next_Z = T@Z
        if tolerance is not None:
            Y = torch.where(converged[..., None, None], Y, next_Y)
            Z = torch.where(converged[..., None, None], Z, next_Z)
        else:
            Y, Z = next_Y, next_Z
        if tolerance is not None:
            root_error = torch.linalg.matrix_norm(Y @ Y - A / norm_A, dim=(-2, -1))
            root_norm = torch.linalg.matrix_norm(A / norm_A, dim=(-2, -1))
            inverse_error = torch.linalg.matrix_norm(Z @ Y - I, dim=(-2, -1)) / n**0.5
            converged = (torch.isfinite(root_error) & torch.isfinite(inverse_error)
                         & (root_error <= tolerance * root_norm)
                         & (inverse_error <= tolerance))
            if torch.all(converged):
                break
    # if tolerance is not None and not torch.all(converged):
    #     raise RuntimeError("Newton--Schulz square root did not converge.")
    
    # Apply the final scaling to get the actual square root
    return Y * torch.sqrt(norm_A)

###
# Scalable Shampoo matrix power functions: 
# https://github.com/google-research/google-research/blob/master/scalable_shampoo/pytorch/matrix_functions.py 
###

@torch.no_grad()
def PowerIter(mat_g, error_tolerance=1e-6, num_iters=100):
  """Power iteration.

  Compute the maximum eigenvalue of mat, for scaling.
  v is a random vector with values in (-1, 1).

  Args:
    mat_g: the symmetric PSD matrix or a batch of such matrices.
    error_tolerance: Iterative exit condition.
    num_iters: Number of iterations.

  Returns:
    eigen values, eigen vectors, num_iters
  """
  if mat_g.ndim == 2:
    v = torch.rand(mat_g.shape[1], device=mat_g.device, dtype=mat_g.dtype) * 2 - 1
    singular_val = torch.tensor(0.0, device=mat_g.device, dtype=mat_g.dtype)
    error = torch.tensor(1.0, device=mat_g.device, dtype=mat_g.dtype)
    iters = 0
    while error > error_tolerance and iters < num_iters:
      v = v / torch.norm(v).clamp_min(1e-12)
      mat_v = torch.mv(mat_g, v)
      s_v = torch.dot(v, mat_v)
      error = torch.abs(s_v - singular_val)
      v = mat_v
      singular_val = s_v
      iters += 1
    return singular_val, v / torch.norm(v).clamp_min(1e-12), iters

  batch_size, n, _ = mat_g.shape
  v = torch.rand(batch_size, n, device=mat_g.device, dtype=mat_g.dtype) * 2 - 1
  singular_val = torch.zeros(batch_size, device=mat_g.device, dtype=mat_g.dtype)
  error = torch.tensor(1.0, device=mat_g.device, dtype=mat_g.dtype)
  iters = 0
  #print(v.shape, "v", singular_val.shape, "singular_val")
  while error > error_tolerance and iters < num_iters:
    v = v / torch.norm(v, dim=1, keepdim=True).clamp_min(1e-12)
    mat_v = (mat_g@v.unsqueeze(-1)).squeeze(-1)
    #print(mat_v.shape)
    s_v = (v*mat_v).sum(-1)
    #s_v = torch.sum(torch.bmm(v, mat_v), dim=1)
    ##print(s_v.shape)
    error = torch.max(torch.abs(s_v - singular_val))
    v = mat_v
    singular_val = s_v
    #print(singular_val.shape, "singular_val")
    iters += 1
  #print(singular_val.shape, "sing")
  return singular_val, v / torch.norm(v, dim=1, keepdim=True), iters

@torch.no_grad()
def MatPower(mat_m, p):
  """Computes mat_m^p, for p a positive integer.

  Args:
    mat_m: a square matrix or a batch of square matrices.
    p: a positive integer

  Returns:
    mat_m^p
  """
  if p in [1, 2, 4, 8, 16, 32]:
    p_done = 1
    res = mat_m
    while p_done < p:
      res = torch.matmul(res, res)
      p_done *= 2
    return res

  power = None
  while p > 0:
    if p % 2 == 1:
      power = torch.matmul(mat_m, power) if power is not None else mat_m
    p //= 2
    mat_m = torch.matmul(mat_m, mat_m)
  return power

@torch.no_grad()
def ComputePower(mat_g, p,
                 iter_count=100,
                 error_tolerance=1e-6,
                 ridge_epsilon=1e-6, relative_epsilon=True):
  """Compute a damped inverse p-th root using coupled Newton--Schur iteration.

  p is a positive integer degree, not the resulting exponent. By default the
  ridge is relative to each matrix's estimated largest eigenvalue, with an
  absolute ridge for zero matrices. Set relative_epsilon=False for an absolute
  diagonal ridge. Inputs may be square matrices or batches of square matrices.
  """
  if mat_g.ndim < 2 or mat_g.shape[-1] != mat_g.shape[-2] or mat_g.shape[-1] == 0:
    raise ValueError("Expected nonempty square matrices.")
  if not isinstance(p, (int, float)) or not float(p).is_integer() or p <= 0:
    raise ValueError("p must be a positive integer degree.")
  if iter_count < 1 or error_tolerance <= 0 or ridge_epsilon <= 0:
    raise ValueError("Iteration count, error tolerance and ridge epsilon must be positive.")
  if not torch.isfinite(mat_g).all():
    raise ValueError("Input matrices must be finite.")
  p = int(p)
  n = mat_g.shape[-1]
  identity = torch.eye(n, dtype=mat_g.dtype, device=mat_g.device)
  matrices = mat_g.reshape(-1, n, n)
  if matrices.shape[0] == 0:
    raise ValueError("The matrix batch must not be empty.")
  if relative_epsilon:
    max_ev, _, _ = PowerIter(matrices, num_iters=50)
    ridge = ridge_epsilon * torch.where(max_ev > 0, max_ev, torch.ones_like(max_ev))
    ridge = ridge[:, None, None]
  else:
    ridge = ridge_epsilon
  damped = matrices + ridge * identity
  scale = (1 + p) / (2 * torch.linalg.matrix_norm(damped, ord="fro", dim=(-2, -1), keepdim=True))
  mat_root = identity * scale.pow(1.0 / p)
  mat_m = damped * scale
  error = torch.amax(torch.abs(mat_m - identity), dim=(-2, -1))
  alpha = -1.0 / p
  for _ in range(iter_count):
    if torch.all(error <= error_tolerance):
      break
    active = error > error_tolerance
    correction = (1 - alpha) * identity + alpha * mat_m
    next_root = mat_root @ correction
    next_m = MatPower(correction, p) @ mat_m
    next_error = torch.amax(torch.abs(next_m - identity), dim=(-2, -1))
    if not torch.isfinite(next_error).all() or torch.any(active & (next_error > error * 1.2)):
      raise RuntimeError("Newton--Schur inverse-root iteration diverged.")
    mat_root = torch.where(active[:, None, None], next_root, mat_root)
    mat_m = torch.where(active[:, None, None], next_m, mat_m)
    error = torch.where(active, next_error, error)
  if not torch.all(error <= error_tolerance):
    raise RuntimeError("Newton--Schur inverse-root iteration did not converge.")
  return mat_root.reshape(mat_g.shape)
