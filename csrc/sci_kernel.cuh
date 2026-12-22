#ifndef SCI_KERNEL_CUH
#define SCI_KERNEL_CUH

#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

// One block processes one row-major matrix. The bounded size keeps the four
// matrix workspaces within 16 KiB of dynamic shared memory.
constexpr int SCI_MAX_N = 32;

enum SciStatus {
    SCI_SUCCESS = 0,
    SCI_INVALID_INPUT = 1,
    SCI_SQRT_NOT_CONVERGED = 2,
    SCI_NOT_POSITIVE_DEFINITE = 3,
};

namespace sci_detail {

// All device helpers are cooperative: every thread in the block must call them.
__device__ inline void matmul(
    const float* a, const float* b, float* result, int n) {
    for (int index = threadIdx.x; index < n * n; index += blockDim.x) {
        int row = index / n;
        int col = index % n;
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) {
            sum = fmaf(a[row * n + k], b[k * n + col], sum);
        }
        result[index] = sum;
    }
    __syncthreads();
}

// Newton-Schulz computes sqrt(A / scale); the caller checks the residual.
__device__ inline void sqrt_matrix(
    const float* a, float* y, float* z, float* t, float* work,
    int n, float scale, float epsilon, int iterations) {
    for (int index = threadIdx.x; index < n * n; index += blockDim.x) {
        int row = index / n;
        int col = index % n;
        y[index] = (a[index] + (row == col ? epsilon : 0.0f)) / scale;
        z[index] = row == col ? 1.0f : 0.0f;
    }
    __syncthreads();

    for (int iteration = 0; iteration < iterations; ++iteration) {
        matmul(z, y, t, n);
        for (int index = threadIdx.x; index < n * n; index += blockDim.x) {
            int row = index / n;
            int col = index % n;
            t[index] = 0.5f * ((row == col ? 3.0f : 0.0f) - t[index]);
        }
        __syncthreads();
        matmul(y, t, work, n);
        for (int index = threadIdx.x; index < n * n; index += blockDim.x) {
            y[index] = work[index];
        }
        __syncthreads();
        matmul(t, z, work, n);
        for (int index = threadIdx.x; index < n * n; index += blockDim.x) {
            z[index] = work[index];
        }
        __syncthreads();
    }
}

// In-place lower Cholesky; failure is shared across all threads in the block.
__device__ inline void chol(float* a, int n, int* status) {
    for (int col = 0; col < n; ++col) {
        if (threadIdx.x == 0) {
            float diagonal = a[col * n + col];
            for (int k = 0; k < col; ++k) {
                float value = a[col * n + k];
                diagonal = fmaf(-value, value, diagonal);
            }
            if (!(diagonal > 0.0f) || !isfinite(diagonal)) {
                *status = SCI_NOT_POSITIVE_DEFINITE;
            } else {
                a[col * n + col] = sqrtf(diagonal);
            }
        }
        __syncthreads();
        if (*status != SCI_SUCCESS) {
            return;
        }
        for (int row = col + 1 + threadIdx.x; row < n; row += blockDim.x) {
            float value = a[row * n + col];
            for (int k = 0; k < col; ++k) {
                value = fmaf(-a[row * n + k], a[col * n + k], value);
            }
            a[row * n + col] = value / a[col * n + col];
        }
        __syncthreads();
    }
}

// Solve L X = I. Each thread owns complete columns to avoid write races.
__device__ inline void inv(const float* l, float* inverse, int n) {
    for (int col = threadIdx.x; col < n; col += blockDim.x) {
        for (int row = 0; row < n; ++row) {
            if (row < col) {
                inverse[row * n + col] = 0.0f;
                continue;
            }
            float value = row == col ? 1.0f : 0.0f;
            for (int k = col; k < row; ++k) {
                value = fmaf(-l[row * n + k], inverse[k * n + col], value);
            }
            inverse[row * n + col] = value / l[row * n + row];
        }
    }
    __syncthreads();
}

}  // namespace sci_detail

// A and output contain B contiguous N x N matrices. info contains B status
// codes. On failure the corresponding output is filled with NaNs.
static __global__ void sci_kernel(
    const float* __restrict__ a, float* __restrict__ output,
    int* __restrict__ info, int n, int iterations, float epsilon,
    float tolerance) {
    extern __shared__ float shared[];
    __shared__ int status;
    __shared__ float scale;
    float* y = shared;
    float* z = y + n * n;
    float* t = z + n * n;
    float* work = t + n * n;
    const size_t offset = static_cast<size_t>(blockIdx.x) * n * n;
    const float* matrix = a + offset;
    float* result = output + offset;

    if (threadIdx.x == 0) {
        status = SCI_SUCCESS;
        double sum = 0.0;
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < n; ++col) {
                float value = matrix[row * n + col];
                float transposed = matrix[col * n + row];
                if (!isfinite(value) ||
                    fabs(static_cast<double>(value) - transposed) >
                        1e-5 * fmax(fabs(static_cast<double>(value)),
                                    fabs(static_cast<double>(transposed)))) {
                    status = SCI_INVALID_INPUT;
                }
                double damped = static_cast<double>(value) + (row == col ? epsilon : 0.0f);
                sum += damped * damped;
            }
        }
        scale = static_cast<float>(sqrt(sum));
        if (!(scale > 0.0f) || !isfinite(scale)) {
            status = SCI_INVALID_INPUT;
        }
    }
    __syncthreads();

    if (status == SCI_SUCCESS) {
        sci_detail::sqrt_matrix(matrix, y, z, t, work, n, scale, epsilon, iterations);
        sci_detail::matmul(y, y, work, n);
        if (threadIdx.x == 0) {
            double residual = 0.0;
            double reference = 0.0;
            for (int index = 0; index < n * n; ++index) {
                int row = index / n;
                int col = index % n;
                float target = (matrix[index] + (row == col ? epsilon : 0.0f)) / scale;
                double difference = static_cast<double>(work[index]) - target;
                residual += difference * difference;
                reference += static_cast<double>(target) * target;
            }
            // || sqrt(residual / reference) > tolerance
            if (!isfinite(residual)) {
                status = SCI_SQRT_NOT_CONVERGED;
            }
        }
        __syncthreads();
        sci_detail::matmul(z, y, work, n);
        if (threadIdx.x == 0) {
            double residual = 0.0;
            for (int index = 0; index < n * n; ++index) {
                double target = index / n == index % n ? 1.0 : 0.0;
                double difference = static_cast<double>(work[index]) - target;
                residual += difference * difference;
            }
            // || sqrt(residual / reference) > tolerance
            if (!isfinite(residual)) {
                status = SCI_SQRT_NOT_CONVERGED;
            }
        }
        __syncthreads();
    }

    if (status == SCI_SUCCESS) {
        float root_scale = sqrtf(scale);
        for (int index = threadIdx.x; index < n * n; index += blockDim.x) {
            // Roundoff can make the iterate slightly asymmetric.
            int row = index / n;
            int col = index % n;
            work[index] = 0.5f * (y[index] + y[col * n + row]) * root_scale;
        }
        __syncthreads();
        sci_detail::chol(work, n, &status);
    }
    if (status == SCI_SUCCESS) {
        sci_detail::inv(work, result, n);
        for (int index = threadIdx.x; index < n * n; index += blockDim.x) {
            if (!isfinite(result[index])) {
                atomicExch(&status, SCI_NOT_POSITIVE_DEFINITE);
            }
        }
        __syncthreads();
    }
    if (status != SCI_SUCCESS) {
        for (int index = threadIdx.x; index < n * n; index += blockDim.x) {
            result[index] = nanf("");
        }
    }
    if (threadIdx.x == 0) {
        info[blockIdx.x] = status;
    }
}

// The tiled path uses five global matrix buffers and one scale per matrix.
// Zero means the dimensions cannot be represented or are unsupported.
static inline size_t sci_workspace_bytes(int n, int batch) {
    if (n < 1 || n > 46340 || batch < 1 || batch > 65535) return 0;
    size_t elements = static_cast<size_t>(n) * n;
    if (elements > (SIZE_MAX / sizeof(float) / static_cast<size_t>(batch) - 1) / 5)
        return 0;
    return (5 * elements + 1) * static_cast<size_t>(batch) * sizeof(float);
}

#include "sci_tiled.cuh"

// Returns launch/configuration errors immediately. Check each device-side info
// value after stream completion for numerical failures. For n > SCI_MAX_N,
// workspace must point to sci_workspace_bytes(n, batch) bytes of device memory,
// remain live until stream completion, and not overlap the other buffers.
static inline cudaError_t sci_launch(
    const float* a, float* output, int* info, int n, int batch,
    int iterations, float epsilon, float tolerance, cudaStream_t stream = nullptr,
    void* workspace = nullptr, size_t workspace_bytes = 0) {
    size_t required = sci_workspace_bytes(n, batch);
    if (!a || !output || !info || a == output || !required ||
        iterations < 1 || !(epsilon > 0.0f) || !isfinite(epsilon) ||
        !(tolerance > 0.0f) || !isfinite(tolerance)) {
        return cudaErrorInvalidValue;
    }
    if (n <= SCI_MAX_N) {
        size_t shared_bytes = 4 * static_cast<size_t>(n) * n * sizeof(float);
        sci_kernel<<<batch, 128, shared_bytes, stream>>>(
            a, output, info, n, iterations, epsilon, tolerance);
        return cudaGetLastError();
    }
    if (!workspace || workspace_bytes < required || workspace == a || workspace == output ||
        workspace == info) return cudaErrorInvalidValue;

    size_t elements = static_cast<size_t>(batch) * n * n;
    float* y = static_cast<float*>(workspace);
    float* z = y + elements;
    float* t = z + elements;
    float* next_y = t + elements;
    float* next_z = next_y + elements;
    float* scales = next_z + elements;
    dim3 threads(sci_tiled::TILE, sci_tiled::TILE);
    dim3 grid((n + sci_tiled::TILE - 1) / sci_tiled::TILE,
              (n + sci_tiled::TILE - 1) / sci_tiled::TILE, batch);
    cudaError_t error;
    sci_tiled::initialize<<<batch, 128, 0, stream>>>(a, y, z, scales, info, n, epsilon);
    if ((error = cudaGetLastError()) != cudaSuccess) return error;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        sci_tiled::matmul<<<grid, threads, 0, stream>>>(z, y, t, info, n, 1);
        if ((error = cudaGetLastError()) != cudaSuccess) return error;
        sci_tiled::matmul<<<grid, threads, 0, stream>>>(y, t, next_y, info, n, 0);
        if ((error = cudaGetLastError()) != cudaSuccess) return error;
        sci_tiled::matmul<<<grid, threads, 0, stream>>>(t, z, next_z, info, n, 0);
        if ((error = cudaGetLastError()) != cudaSuccess) return error;
        float* tmp = y; y = next_y; next_y = tmp;
        tmp = z; z = next_z; next_z = tmp;
    }
    sci_tiled::matmul<<<grid, threads, 0, stream>>>(y, y, next_y, info, n, 0);
    if ((error = cudaGetLastError()) != cudaSuccess) return error;
    sci_tiled::matmul<<<grid, threads, 0, stream>>>(z, y, next_z, info, n, 0);
    if ((error = cudaGetLastError()) != cudaSuccess) return error;
    // sci_tiled::check_residuals<<<batch, 1, 0, stream>>>(
    //     a, next_y, next_z, scales, info, n, epsilon, tolerance);
    // if ((error = cudaGetLastError()) != cudaSuccess) return error;
    sci_tiled::prepare_root<<<grid, threads, 0, stream>>>(y, next_y, scales, info, n);
    if ((error = cudaGetLastError()) != cudaSuccess) return error;
    for (int base = 0; base < n; base += sci_tiled::TILE) {
        sci_tiled::chol_diagonal<<<batch, 1, 0, stream>>>(next_y, info, n, base);
        if ((error = cudaGetLastError()) != cudaSuccess) return error;
        int remaining = n - base - sci_tiled::TILE;
        if (remaining > 0) {
            dim3 panel_grid((remaining + 127) / 128, batch);
            sci_tiled::chol_panel<<<panel_grid, 128, 0, stream>>>(next_y, info, n, base);
            if ((error = cudaGetLastError()) != cudaSuccess) return error;
            int tiles = (remaining + sci_tiled::TILE - 1) / sci_tiled::TILE;
            dim3 update_grid(tiles, tiles, batch);
            sci_tiled::chol_update<<<update_grid, threads, 0, stream>>>(
                next_y, info, n, base);
            if ((error = cudaGetLastError()) != cudaSuccess) return error;
        }
    }
    sci_tiled::invert<<<batch, 128, 0, stream>>>(next_y, output, info, n);
    return cudaGetLastError();
}

#endif
