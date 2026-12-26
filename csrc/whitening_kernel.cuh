#ifndef WHITENING_KERNEL_CUH
#define WHITENING_KERNEL_CUH

#include <cuda_runtime.h>
#include <cusolverdx.hpp>

#include <climits>
#include <cstddef>
#include <type_traits>
#include <math.h>

namespace whitening {
constexpr int WHITENING_MAX_N = 1e9;

// The descriptor's dimensions are compile-time constants. SM is encoded as
// 800 for compute capability 8.0, 750 for 7.5, and so on.
template<unsigned int SM, unsigned int N = 32>
using TriangularInverse = decltype(
    cusolverdx::Size<N, N, N>()
    + cusolverdx::Precision<float>()
    + cusolverdx::Type<cusolverdx::type::real>()
    + cusolverdx::Function<cusolverdx::function::trsm>()
    + cusolverdx::FillMode<cusolverdx::lower>()
    + cusolverdx::Arrangement<cusolverdx::row_major>()
    + cusolverdx::Side<cusolverdx::side::left>()
    + cusolverdx::Diag<cusolverdx::diag::non_unit>()
    + cusolverdx::SM<SM>()
    + cusolverdx::Block());

template<unsigned int SM, unsigned int N = 32>
using BatchedCholesky = decltype(
    cusolverdx::Size<N>()
    + cusolverdx::Precision<float>()
    + cusolverdx::Type<cusolverdx::type::real>()
    + cusolverdx::Function<cusolverdx::function::potrf>()
    + cusolverdx::FillMode<cusolverdx::lower>()
    + cusolverdx::Arrangement<cusolverdx::row_major>()
    + cusolverdx::SM<SM>()
    + cusolverdx::Block());

// Call collectively with the descriptor's block dimensions. A and inverse
// must be disjoint shared-memory matrices using TRSM::lda and TRSM::ldb.
// The caller initializes inverse to the identity and validates the input.
template<class TRSM>
__device__ inline void tri_inv(const float* a, float* inverse) {
    TRSM().execute(a, inverse);
}

// Called collectively with the descriptor's block dimensions. a is a
// row-major shared-memory matrix; info points to device-accessible status.
template<class POTRF>
__device__ inline void chol(float* a, typename POTRF::status_type* info) {
    POTRF().execute(a, info);
}

// info: 0 success, positive 1-based index of a zero diagonal, -1 nonfinite
// input, -2 nonfinite result. On failure the entire output matrix is NaN.
// Input and output are contiguous batches of row-major N x N FP32 matrices.
template<class TRSM, unsigned int N>
__global__ void tri_inv_kernel(const float* __restrict__ input,
                               float* __restrict__ output,
                               int* __restrict__ info) {
    extern __shared__ __align__(16) unsigned char storage[];
    __shared__ int status;
    float* a = reinterpret_cast<float*>(storage);
    constexpr size_t a_elements = (static_cast<size_t>(TRSM::lda) * N + 3) & ~size_t(3);
    float* inverse = a + a_elements;
    const unsigned int tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const unsigned int threads = blockDim.x * blockDim.y * blockDim.z;
    const size_t offset = static_cast<size_t>(blockIdx.x) * N * N;

    if (tid == 0) status = INT_MAX;
    __syncthreads();
    for (unsigned int index = tid; index < N * N; index += threads) {
        unsigned int row = index / N;
        unsigned int col = index % N;
        float value = row >= col ? input[offset + index] : 0.0f;
        if (row >= col && !isfinite(value)) atomicMin(&status, -1);
        if (row == col && value == 0.0f) atomicMin(&status, static_cast<int>(row + 1));
        a[row * TRSM::lda + col] = value;
        inverse[row * TRSM::ldb + col] = row == col ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (status == INT_MAX) {
        tri_inv<TRSM>(a, inverse);
        __syncthreads();
        for (unsigned int index = tid; index < N * N; index += threads) {
            unsigned int row = index / N;
            unsigned int col = index % N;
            if (!isfinite(inverse[row * TRSM::ldb + col])) atomicMin(&status, -2);
        }
    }
    __syncthreads();
    for (unsigned int index = tid; index < N * N; index += threads) {
        unsigned int row = index / N;
        unsigned int col = index % N;
        output[offset + index] = status == INT_MAX
            ? inverse[row * TRSM::ldb + col] : nanf("");
    }
    if (tid == 0) info[blockIdx.x] = status == INT_MAX ? 0 : status;
}

// Only the lower triangle is read. info is 0 on success, a positive 1-based
// index for a non-positive-definite leading minor, -1 for nonfinite input,
// or -2 for a nonfinite factor. The entire failed output is NaN.
template<class POTRF, unsigned int N>
__global__ void chol_kernel(const float* __restrict__ input,
                            float* __restrict__ output,
                            typename POTRF::status_type* __restrict__ info) {
    extern __shared__ __align__(16) unsigned char storage[];
    __shared__ int status;
    float* a = reinterpret_cast<float*>(storage);
    const unsigned int tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const unsigned int threads = blockDim.x * blockDim.y * blockDim.z;
    const size_t offset = static_cast<size_t>(blockIdx.x) * N * N;

    if (tid == 0) {
        status = 0;
        info[blockIdx.x] = 0;
    }
    __syncthreads();
    for (unsigned int index = tid; index < N * N; index += threads) {
        unsigned int row = index / N;
        unsigned int col = index % N;
        float value = row >= col ? input[offset + index] : 0.0f;
        if (row >= col && !isfinite(value)) atomicMin(&status, -1);
        a[row * POTRF::lda + col] = value;
    }
    __syncthreads();
    if (status == 0) {
        chol<POTRF>(a, &info[blockIdx.x]);
        __syncthreads();
        if (tid == 0) status = info[blockIdx.x];
        __syncthreads();
    }
    if (status == 0) {
        for (unsigned int index = tid; index < N * N; index += threads) {
            unsigned int row = index / N;
            unsigned int col = index % N;
            if (row >= col && !isfinite(a[row * POTRF::lda + col])) atomicMin(&status, -2);
        }
    }
    __syncthreads();
    for (unsigned int index = tid; index < N * N; index += threads) {
        unsigned int row = index / N;
        unsigned int col = index % N;
        output[offset + index] = status != 0 ? nanf("")
            : row >= col ? a[row * POTRF::lda + col] : 0.0f;
    }
    if (tid == 0) info[blockIdx.x] = status;
}

// Asynchronous: input, output and info must remain live until stream completion
// and must not overlap. Inspect each info value after stream synchronization.
template<unsigned int SM, unsigned int N = 32>
inline cudaError_t launch_tri_inv(const float* input, float* output, int* info,
                                 int batch, cudaStream_t stream = nullptr) {
    if (!input || !output || !info || input == output || batch < 1)
        return cudaErrorInvalidValue;
    int device = 0;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) return error;
    cudaDeviceProp properties;
    error = cudaGetDeviceProperties(&properties, device);
    if (error != cudaSuccess) return error;
    if (properties.major * 100 + properties.minor * 10 != SM)
        return cudaErrorInvalidDeviceFunction;

    using TRSM = TriangularInverse<SM, N>;
    constexpr size_t a_elements = (static_cast<size_t>(TRSM::lda) * N + 3) & ~size_t(3);
    constexpr size_t buffers = (a_elements + static_cast<size_t>(TRSM::ldb) * N) * sizeof(float);
    constexpr size_t shared_bytes = TRSM::shared_memory_size > buffers
        ? TRSM::shared_memory_size : buffers;
    if (shared_bytes > static_cast<size_t>(properties.sharedMemPerBlock))
        return cudaErrorInvalidConfiguration;
    tri_inv_kernel<TRSM, N><<<batch, TRSM::block_dim, shared_bytes, stream>>>(
        input, output, info);
    return cudaGetLastError();
}

// Asynchronous: input, output and info must remain live and disjoint until the
// stream completes. Inspect every info value after stream synchronization.
template<unsigned int SM, unsigned int N = 32>
inline cudaError_t launch_chol(const float* input, float* output, int* info,
                              int batch, cudaStream_t stream = nullptr) {
    if (!input || !output || !info || input == output || batch < 1)
        return cudaErrorInvalidValue;
    int device = 0;
    cudaError_t error = cudaGetDevice(&device);
    if (error != cudaSuccess) return error;
    cudaDeviceProp properties;
    error = cudaGetDeviceProperties(&properties, device);
    if (error != cudaSuccess) return error;
    if (properties.major * 100 + properties.minor * 10 != SM)
        return cudaErrorInvalidDeviceFunction;

    using POTRF = BatchedCholesky<SM, N>;
    static_assert(std::is_same<typename POTRF::status_type, int>::value,
                  "launch_chol requires an int cuSolverDx status type");
    constexpr size_t a_elements = (static_cast<size_t>(POTRF::lda) * N + 3) & ~size_t(3);
    constexpr size_t buffers = a_elements * sizeof(float);
    constexpr size_t shared_bytes = POTRF::shared_memory_size > buffers
        ? POTRF::shared_memory_size : buffers;
    if (shared_bytes > static_cast<size_t>(properties.sharedMemPerBlock))
        return cudaErrorInvalidConfiguration;
    chol_kernel<POTRF, N><<<batch, POTRF::block_dim, shared_bytes, stream>>>(
        input, output, info);
    return cudaGetLastError();
}

}  // namespace whitening

#endif
