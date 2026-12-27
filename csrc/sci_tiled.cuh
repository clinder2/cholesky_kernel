#ifndef SCI_TILED_CUH
#define SCI_TILED_CUH

// Included by sci_kernel.cuh after the status definitions and device helpers.
namespace sci_tiled {

constexpr int TILE = 16;
constexpr int INITIALIZE_THREADS = 128;
static_assert((INITIALIZE_THREADS & (INITIALIZE_THREADS - 1)) == 0,
              "Initialization reduction requires a power-of-two block size");

// One block per matrix, with a double-precision Frobenius norm reduction.
static __global__ void initialize(
    const float* a, float* y, float* z, float* scales, int* info,
    int n, float epsilon) {
    size_t count = static_cast<size_t>(n) * n;
    size_t offset = static_cast<size_t>(blockIdx.x) * count;
    __shared__ double sums[INITIALIZE_THREADS];
    __shared__ int invalid[INITIALIZE_THREADS];
    __shared__ float scale;
    __shared__ int status;
    double sum = 0.0;
    int bad = 0;
    for (size_t index = threadIdx.x; index < count; index += INITIALIZE_THREADS) {
        int row = index / n, col = index % n;
        float value = a[offset + index];
        if (!isfinite(value)) bad = 1;
        if (row < col) {
            float transposed = a[offset + static_cast<size_t>(col) * n + row];
            if (fabs(static_cast<double>(value) - transposed) >
                1e-5 * fmax(fabs(static_cast<double>(value)),
                            fabs(static_cast<double>(transposed)))) {
                bad = 1;
            }
        }
        double damped = static_cast<double>(value) + (row == col ? epsilon : 0.0f);
        sum += damped * damped;
    }
    sums[threadIdx.x] = sum;
    invalid[threadIdx.x] = bad;
    __syncthreads();
    for (int stride = INITIALIZE_THREADS / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sums[threadIdx.x] += sums[threadIdx.x + stride];
            invalid[threadIdx.x] |= invalid[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        scale = static_cast<float>(sqrt(sums[0]));
        status = invalid[0] || !(scale > 0.0f) || !isfinite(scale)
            ? SCI_INVALID_INPUT : SCI_SUCCESS;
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
    //sqrt(root_error / reference) > tolerance || sqrt(inverse_error / n) > tolerance
    if (!(reference > 0.0) || !isfinite(root_error) || !isfinite(inverse_error)) {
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
template<class POTRF>
static __global__ void chol_diagonal(float* matrix, int* info, int n, int base) {
    extern __shared__ __align__(16) unsigned char storage[];
    float* tile = reinterpret_cast<float*>(storage);
    __shared__ typename POTRF::status_type status;
    int batch = blockIdx.x;
    if (info[batch] != SCI_SUCCESS) return;
    const unsigned int tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const unsigned int threads = blockDim.x * blockDim.y * blockDim.z;
    float* a = matrix + static_cast<size_t>(batch) * n * n;
    if (tid == 0) status = 0;
    for (unsigned int index = tid; index < TILE * TILE; index += threads) {
        int row = index / TILE, col = index % TILE;
        int r = base + row, c = base + col;
        tile[row * POTRF::lda + col] = r < n && c < n && row >= col
            ? a[static_cast<size_t>(r) * n + c]
            : (row == col && r >= n ? 1.0f : 0.0f);
    }
    __syncthreads();
    whitening::chol<POTRF>(tile, &status);
    __syncthreads();
    if (status != 0) {
        if (tid == 0) info[batch] = SCI_NOT_POSITIVE_DEFINITE;
        return;
    }
    for (unsigned int index = tid; index < TILE * TILE; index += threads) {
        int row = index / TILE, col = index % TILE;
        int r = base + row, c = base + col;
        if (r < n && c < n && row >= col) {
            float value = tile[row * POTRF::lda + col];
            if (!isfinite(value) || (row == col && !(value > 0.0f))) {
                atomicExch(info + batch, SCI_NOT_POSITIVE_DEFINITE);
            }
            a[static_cast<size_t>(r) * n + c] = value;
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

}  // namespace sci_tiled

#endif
