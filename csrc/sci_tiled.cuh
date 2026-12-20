#ifndef SCI_TILED_CUH
#define SCI_TILED_CUH

// Included by sci_kernel.cuh after the status definitions and device helpers.
namespace sci_tiled {

constexpr int TILE = 16;

// One block per matrix. This intentionally matches the small path's input
// validation and double-precision norm calculation.
static __global__ void initialize(
    const float* a, float* y, float* z, float* scales, int* info,
    int n, float epsilon) {
    size_t count = static_cast<size_t>(n) * n;
    size_t offset = static_cast<size_t>(blockIdx.x) * count;
    __shared__ float scale;
    __shared__ int status;
    if (threadIdx.x == 0) {
        double sum = 0.0;
        status = SCI_SUCCESS;
        for (size_t index = 0; index < count; ++index) {
            int row = index / n, col = index % n;
            float value = a[offset + index];
            float transposed = a[offset + static_cast<size_t>(col) * n + row];
            if (!isfinite(value) ||
                fabs(static_cast<double>(value) - transposed) >
                    1e-5 * fmax(fabs(static_cast<double>(value)),
                                fabs(static_cast<double>(transposed)))) {
                status = SCI_INVALID_INPUT;
            }
            double damped = static_cast<double>(value) + (row == col ? epsilon : 0.0f);
            sum += damped * damped;
        }
        scale = static_cast<float>(sqrt(sum));
        if (!(scale > 0.0f) || !isfinite(scale)) {
            status = SCI_INVALID_INPUT;
        }
        scales[blockIdx.x] = scale;
        info[blockIdx.x] = status;
    }
    __syncthreads();
    for (size_t index = threadIdx.x; index < count; index += blockDim.x) {
        int row = index / n, col = index % n;
        y[offset + index] = status == SCI_SUCCESS
            ? (a[offset + index] + (row == col ? epsilon : 0.0f)) / scale : 0.0f;
        z[offset + index] = row == col ? 1.0f : 0.0f;
    }
}

// op=1 folds the Newton-Schulz affine transform into the multiply.
static __global__ void matmul(
    const float* a, const float* b, float* out, const int* info, int n, int op) {
    __shared__ float left[TILE][TILE];
    __shared__ float right[TILE][TILE];
    int batch = blockIdx.z;
    if (info[batch] != SCI_SUCCESS) return;
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    size_t offset = static_cast<size_t>(batch) * n * n;
    float sum = 0.0f;
    for (int base = 0; base < n; base += TILE) {
        int ak = base + threadIdx.x;
        int bk = base + threadIdx.y;
        left[threadIdx.y][threadIdx.x] = row < n && ak < n
            ? a[offset + static_cast<size_t>(row) * n + ak] : 0.0f;
        right[threadIdx.y][threadIdx.x] = bk < n && col < n
            ? b[offset + static_cast<size_t>(bk) * n + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            sum = fmaf(left[threadIdx.y][k], right[k][threadIdx.x], sum);
        }
        __syncthreads();
    }
    if (row < n && col < n) {
        out[offset + static_cast<size_t>(row) * n + col] = op
            ? 0.5f * ((row == col ? 3.0f : 0.0f) - sum) : sum;
    }
}

// Both residuals are checked before either workspace is reused.
static __global__ void check_residuals(
    const float* a, const float* yy, const float* zy, const float* scales,
    int* info, int n, float epsilon, float tolerance) {
    int batch = blockIdx.x;
    if (threadIdx.x != 0 || info[batch] != SCI_SUCCESS) return;
    size_t count = static_cast<size_t>(n) * n;
    size_t offset = static_cast<size_t>(batch) * count;
    double root_error = 0.0, reference = 0.0, inverse_error = 0.0;
    for (size_t index = 0; index < count; ++index) {
        int row = index / n, col = index % n;
        float target = (a[offset + index] + (row == col ? epsilon : 0.0f)) / scales[batch];
        double diff = static_cast<double>(yy[offset + index]) - target;
        root_error += diff * diff;
        reference += static_cast<double>(target) * target;
        diff = static_cast<double>(zy[offset + index]) - (row == col ? 1.0 : 0.0);
        inverse_error += diff * diff;
    }
    if (!(reference > 0.0) || !isfinite(root_error) || !isfinite(inverse_error) ||
        sqrt(root_error / reference) > tolerance || sqrt(inverse_error / n) > tolerance) {
        info[batch] = SCI_SQRT_NOT_CONVERGED;
    }
}

static __global__ void prepare_root(
    const float* y, float* work, const float* scales, const int* info, int n) {
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    int batch = blockIdx.z;
    if (row >= n || col >= n || info[batch] != SCI_SUCCESS) return;
    size_t offset = static_cast<size_t>(batch) * n * n;
    work[offset + static_cast<size_t>(row) * n + col] =
        0.5f * (y[offset + static_cast<size_t>(row) * n + col] +
                y[offset + static_cast<size_t>(col) * n + row]) * sqrtf(scales[batch]);
}

// Each panel is already updated by all previous panels.
static __global__ void chol_diagonal(float* matrix, int* info, int n, int base) {
    int batch = blockIdx.x;
    if (threadIdx.x != 0 || info[batch] != SCI_SUCCESS) return;
    float* a = matrix + static_cast<size_t>(batch) * n * n;
    int end = min(base + TILE, n);
    for (int col = base; col < end; ++col) {
        float diagonal = a[col * n + col];
        for (int k = base; k < col; ++k)
            diagonal = fmaf(-a[col * n + k], a[col * n + k], diagonal);
        if (!(diagonal > 0.0f) || !isfinite(diagonal)) {
            info[batch] = SCI_NOT_POSITIVE_DEFINITE;
            return;
        }
        a[col * n + col] = sqrtf(diagonal);
        for (int row = col + 1; row < end; ++row) {
            float value = a[row * n + col];
            for (int k = base; k < col; ++k)
                value = fmaf(-a[row * n + k], a[col * n + k], value);
            a[row * n + col] = value / a[col * n + col];
        }
    }
}

static __global__ void chol_panel(float* matrix, const int* info, int n, int base) {
    int batch = blockIdx.y;
    int row = base + TILE + blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || info[batch] != SCI_SUCCESS) return;
    float* a = matrix + static_cast<size_t>(batch) * n * n;
    int end = min(base + TILE, n);
    for (int col = base; col < end; ++col) {
        float value = a[row * n + col];
        for (int k = base; k < col; ++k)
            value = fmaf(-a[row * n + k], a[col * n + k], value);
        a[row * n + col] = value / a[col * n + col];
    }
}

static __global__ void chol_update(float* matrix, const int* info, int n, int base) {
    __shared__ float left[TILE][TILE];
    __shared__ float right[TILE][TILE];
    int batch = blockIdx.z;
    if (info[batch] != SCI_SUCCESS) return;
    int row = base + TILE + blockIdx.y * TILE + threadIdx.y;
    int col = base + TILE + blockIdx.x * TILE + threadIdx.x;
    float* a = matrix + static_cast<size_t>(batch) * n * n;
    int left_k = base + threadIdx.x;
    int right_k = base + threadIdx.y;
    left[threadIdx.y][threadIdx.x] = row < n && left_k < n
        ? a[row * n + left_k] : 0.0f;
    right[threadIdx.y][threadIdx.x] = col < n && right_k < n
        ? a[col * n + right_k] : 0.0f;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < TILE; ++k)
        sum = fmaf(left[threadIdx.y][k], right[k][threadIdx.x], sum);
    if (row < n && col <= row && col < n) a[row * n + col] -= sum;
}

// Each thread solves independent columns; the triangular row dependency
// remains sequential within each column.
static __global__ void invert(
    const float* work, float* output, int* info, int n) {
    size_t count = static_cast<size_t>(n) * n;
    size_t offset = static_cast<size_t>(blockIdx.x) * count;
    __shared__ int status;
    if (threadIdx.x == 0) status = info[blockIdx.x];
    __syncthreads();
    if (status == SCI_SUCCESS) {
        sci_detail::inv(work + offset, output + offset, n);
        for (size_t index = threadIdx.x; index < count; index += blockDim.x) {
            if (!isfinite(output[offset + index])) {
                atomicExch(&status, SCI_NOT_POSITIVE_DEFINITE);
            }
        }
        __syncthreads();
    }
    if (status != SCI_SUCCESS) {
        for (size_t index = threadIdx.x; index < count; index += blockDim.x) {
            output[offset + index] = nanf("");
        }
    }
    if (threadIdx.x == 0) info[blockIdx.x] = status;
}

}  // namespace sci_tiled

#endif
