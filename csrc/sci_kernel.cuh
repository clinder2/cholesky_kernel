#ifndef SCI_KERNEL_CUH
#define SCI_KERNEL_CUH

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "whitening_kernel.cuh"

#ifndef WHITENING_SM
#error "Define WHITENING_SM to match the target GPU."
#endif

constexpr int SCI_MAX_N = 32;

enum SciStatus {
    SCI_SUCCESS = 0,
    SCI_INVALID_INPUT = 1,
    SCI_SQRT_NOT_CONVERGED = 2,
    SCI_NOT_POSITIVE_DEFINITE = 3,
};

#include "sci_tiled.cuh"

namespace sci_detail {
constexpr int SOLVE_TILE = 32;
constexpr int CORRECTION_BLOCK_X = 32;
constexpr int CORRECTION_BLOCK_Y = 8;

static inline dim3 correction_grid(int n, int batch) {
    return dim3((n + CORRECTION_BLOCK_X - 1) / CORRECTION_BLOCK_X,
                (n + CORRECTION_BLOCK_Y - 1) / CORRECTION_BLOCK_Y, batch);
}

static __global__ void correction(float* t, int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int batch = blockIdx.z;

    if (row < n && col < n) {
        const size_t index = (static_cast<size_t>(batch) * n + row) * n + col;
        t[index] = 0.5f * ((row == col ? 3.0f : 0.0f) - t[index]);
    }
}

static __global__ void identity(float* output, int n) {
    size_t count = static_cast<size_t>(n) * n, offset = blockIdx.x * count;
    for (size_t i = threadIdx.x; i < count; i += blockDim.x)
        output[offset + i] = i / n == i % n ? 1.0f : 0.0f;
}

template<class TRSM>
static __global__ void solve_tile(const float* lower, float* output,
                                  const int* info, int n, int base) {
    extern __shared__ __align__(16) unsigned char storage[];
    float* a = reinterpret_cast<float*>(storage);
    constexpr size_t a_elements = (static_cast<size_t>(TRSM::lda) * SOLVE_TILE + 3) & ~size_t(3);
    float* b = a + a_elements;
    const unsigned int tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const unsigned int threads = blockDim.x * blockDim.y * blockDim.z;
    const int batch = blockIdx.y;
    if (info[batch] != SCI_SUCCESS) return;
    const int col_base = blockIdx.x * SOLVE_TILE;
    const size_t offset = static_cast<size_t>(batch) * n * n;
    for (unsigned int index = tid; index < SOLVE_TILE * SOLVE_TILE; index += threads) {
        int row = index / SOLVE_TILE, col = index % SOLVE_TILE;
        int r = base + row, c = base + col, rhs_col = col_base + col;
        a[row * TRSM::lda + col] = r < n && c < n && row >= col
            ? lower[offset + static_cast<size_t>(r) * n + c]
            : (row == col ? 1.0f : 0.0f);
        b[row * TRSM::ldb + col] = r < n && rhs_col < n
            ? output[offset + static_cast<size_t>(r) * n + rhs_col] : 0.0f;
    }
    __syncthreads();
    whitening::tri_inv<TRSM>(a, b);
    __syncthreads();
    for (unsigned int index = tid; index < SOLVE_TILE * SOLVE_TILE; index += threads) {
        int row = base + index / SOLVE_TILE, col = col_base + index % SOLVE_TILE;
        if (row < n && col < n)
            output[offset + static_cast<size_t>(row) * n + col] =
                b[(index / SOLVE_TILE) * TRSM::ldb + index % SOLVE_TILE];
    }
}

static __global__ void check_output(const float* output, int* info, int n) {
    size_t count = static_cast<size_t>(n) * n;
    size_t offset = static_cast<size_t>(blockIdx.x) * count;
    __shared__ int status;
    if (threadIdx.x == 0) status = info[blockIdx.x];
    __syncthreads();
    if (status != SCI_SUCCESS) return;
    for (size_t i = threadIdx.x; i < count; i += blockDim.x)
        if (!isfinite(output[offset + i])) atomicExch(info + blockIdx.x, SCI_NOT_POSITIVE_DEFINITE);
}

static __global__ void failed_output(float* output, const int* info, int n) {
    size_t count = static_cast<size_t>(n) * n;
    size_t offset = static_cast<size_t>(blockIdx.x) * count;
    if (info[blockIdx.x] != SCI_SUCCESS)
        for (size_t i = threadIdx.x; i < count; i += blockDim.x) output[offset + i] = nanf("");
}
}

static inline size_t sci_workspace_bytes(int n, int batch) {
    if (n < 1 || n > 46340 || batch < 1 || batch > 65535) return 0;
    size_t elements = static_cast<size_t>(n) * n;
    if (elements > (SIZE_MAX / sizeof(float) / static_cast<size_t>(batch) - 1) / 5)
        return 0;
    return (5 * elements + 1) * static_cast<size_t>(batch) * sizeof(float);
}

// The caller owns a host-pointer-mode cuBLAS handle on stream and all buffers
// until completion. CUDA failures return their error; cuBLAS failures return
// cudaErrorUnknown. Numerical failures are reported per matrix via info.
static inline cudaError_t sci_launch(
    const float* a, float* output, int* info, int n, int batch,
    int iterations, float epsilon, float tolerance, cudaStream_t stream = nullptr,
    void* workspace = nullptr, size_t workspace_bytes = 0, cublasHandle_t handle = nullptr) {
    size_t required = sci_workspace_bytes(n, batch);
    if (!a || !output || !info || !handle || a == output || !required ||
        !workspace || workspace_bytes < required || workspace == a ||
        workspace == output || workspace == info || iterations < 1 ||
        !(epsilon > 0.0f) || !isfinite(epsilon) ||
        !(tolerance > 0.0f) || !isfinite(tolerance)) return cudaErrorInvalidValue;
    cudaStream_t handle_stream;
    cublasPointerMode_t mode;
    if (cublasGetStream(handle, &handle_stream) != CUBLAS_STATUS_SUCCESS ||
        cublasGetPointerMode(handle, &mode) != CUBLAS_STATUS_SUCCESS)
        return cudaErrorUnknown;
    if (handle_stream != stream || mode != CUBLAS_POINTER_MODE_HOST)
        return cudaErrorInvalidValue;

    int device;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) return error;
    cudaDeviceProp properties;
    if ((error = cudaGetDeviceProperties(&properties, device)) != cudaSuccess) return error;
    if (properties.major * 100 + properties.minor * 10 != WHITENING_SM)
        return cudaErrorInvalidDeviceFunction;
    using TRSM = whitening::TriangularInverse<WHITENING_SM, sci_detail::SOLVE_TILE>;
    using POTRF = whitening::BatchedCholesky<WHITENING_SM, sci_tiled::TILE>;
    constexpr size_t ae = (static_cast<size_t>(TRSM::lda) * sci_detail::SOLVE_TILE + 3) & ~size_t(3);
    constexpr size_t buffers = (ae + static_cast<size_t>(TRSM::ldb) * sci_detail::SOLVE_TILE) * sizeof(float);
    constexpr size_t shared = TRSM::shared_memory_size > buffers ? TRSM::shared_memory_size : buffers;
    constexpr size_t chol_buffer = static_cast<size_t>(POTRF::lda) * sci_tiled::TILE * sizeof(float);
    constexpr size_t chol_shared = POTRF::shared_memory_size > chol_buffer
        ? POTRF::shared_memory_size : chol_buffer;
    if (shared > static_cast<size_t>(properties.sharedMemPerBlock) ||
        chol_shared > static_cast<size_t>(properties.sharedMemPerBlock))
        return cudaErrorInvalidConfiguration;

    size_t elements = static_cast<size_t>(batch) * n * n;
    const long long stride = static_cast<long long>(n) * n;
    float* y = static_cast<float*>(workspace);
    float* z = y + elements;
    float* t = z + elements;
    float* next_y = t + elements;
    float* next_z = next_y + elements;
    float* scales = next_z + elements;
    dim3 threads(sci_tiled::TILE, sci_tiled::TILE);
    dim3 grid((n + sci_tiled::TILE - 1) / sci_tiled::TILE,
              (n + sci_tiled::TILE - 1) / sci_tiled::TILE, batch);
    auto gemm = [&](const float* left, const float* right, float* result) {
        const float alpha = 1.0f, beta = 0.0f;
        return cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            n, n, n, &alpha, right, n, stride, left, n, stride,
            &beta, result, n, stride, batch);
    };
    sci_tiled::initialize<<<batch, sci_tiled::INITIALIZE_THREADS, 0, stream>>>(
        a, y, z, scales, info, n, epsilon);
    if ((error = cudaGetLastError()) != cudaSuccess) return error;
    dim3 correction_block(sci_detail::CORRECTION_BLOCK_X, sci_detail::CORRECTION_BLOCK_Y);
    dim3 correction_grid = sci_detail::correction_grid(n, batch);
    for (int iteration = 0; iteration < iterations; ++iteration) {
        if (gemm(z, y, t) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
        sci_detail::correction<<<correction_grid, correction_block, 0, stream>>>(t, n);
        if ((error = cudaGetLastError()) != cudaSuccess) return error;
        if (gemm(y, t, next_y) != CUBLAS_STATUS_SUCCESS ||
            gemm(t, z, next_z) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
        float* tmp = y; y = next_y; next_y = tmp;
        tmp = z; z = next_z; next_z = tmp;
    }
    if (gemm(y, y, next_y) != CUBLAS_STATUS_SUCCESS ||
        gemm(z, y, next_z) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    sci_tiled::check_residuals<<<batch, 1, 0, stream>>>(
        a, next_y, next_z, scales, info, n, epsilon, tolerance);
    if ((error = cudaGetLastError()) != cudaSuccess) return error;
    sci_tiled::prepare_root<<<grid, threads, 0, stream>>>(y, next_y, scales, info, n);
    if ((error = cudaGetLastError()) != cudaSuccess) return error;
    for (int base = 0; base < n; base += sci_tiled::TILE) {
        sci_tiled::chol_diagonal<POTRF><<<batch, POTRF::block_dim, chol_shared, stream>>>(
            next_y, info, n, base);
        if ((error = cudaGetLastError()) != cudaSuccess) return error;
        int remaining = n - base - sci_tiled::TILE;
        if (remaining > 0) {
            sci_tiled::chol_panel<<<dim3((remaining + 127) / 128, batch), 128, 0, stream>>>(next_y, info, n, base);
            if ((error = cudaGetLastError()) != cudaSuccess) return error;
            int tiles = (remaining + sci_tiled::TILE - 1) / sci_tiled::TILE;
            sci_tiled::chol_update<<<dim3(tiles, tiles, batch), threads, 0, stream>>>(next_y, info, n, base);
            if ((error = cudaGetLastError()) != cudaSuccess) return error;
        }
    }
    sci_detail::identity<<<batch, 256, 0, stream>>>(output, n);
    if ((error = cudaGetLastError()) != cudaSuccess) return error;
    for (int base = 0; base < n; base += sci_detail::SOLVE_TILE) {
        sci_detail::solve_tile<TRSM><<<dim3((n + 31) / 32, batch), TRSM::block_dim, shared, stream>>>(
            next_y, output, info, n, base);
        if ((error = cudaGetLastError()) != cudaSuccess) return error;
        int width = n - base < sci_detail::SOLVE_TILE ? n - base : sci_detail::SOLVE_TILE;
        int remaining = n - base - width;
        if (remaining > 0) {
            const float alpha = -1.0f, beta = 1.0f;
            const float* rhs = output + static_cast<size_t>(base) * n;
            const float* panel = next_y + static_cast<size_t>(base + width) * n + base;
            float* dest = output + static_cast<size_t>(base + width) * n;
            if (cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                n, remaining, width, &alpha, rhs, n, stride, panel, n, stride,
                &beta, dest, n, stride, batch) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
        }
    }
    sci_detail::check_output<<<batch, 128, 0, stream>>>(output, info, n);
    if ((error = cudaGetLastError()) != cudaSuccess) return error;
    sci_detail::failed_output<<<batch, 128, 0, stream>>>(output, info, n);
    return cudaGetLastError();
}

#endif
