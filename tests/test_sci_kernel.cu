#include "../csrc/sci_kernel.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t error = (call); \
    if (error != cudaSuccess) { \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
        std::exit(1); \
    } \
} while (false)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t status = (call); \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        std::fprintf(stderr, "%s:%d: cuBLAS status %d\n", __FILE__, __LINE__, static_cast<int>(status)); \
        std::exit(1); \
    } \
} while (false)

static void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

static void check_initialize(int n) {
    constexpr int batch = 6;
    constexpr float epsilon = 0.25f;
    const size_t count = static_cast<size_t>(n) * n;
    std::vector<float> input(batch * count, 0.0f);
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            const size_t index = static_cast<size_t>(row) * n + col;
            input[index] = row == col ? 2.0f : 0.001f * (row + col + 1);
        }
        input[count + static_cast<size_t>(row) * n + row] = 1e20f;
        input[4 * count + static_cast<size_t>(row) * n + row] = -epsilon;
    }
    if (n > 1) {
        input[count + 1] = 1.0f;
        input[count + n] = 1.000005f;
        input[5 * count + 1] = 1.0f;
    } else {
        input[5 * count] = std::numeric_limits<float>::quiet_NaN();
    }
    input[2 * count + count - 1] = std::numeric_limits<float>::quiet_NaN();
    input[3 * count] = std::numeric_limits<float>::infinity();

    float *device_input, *device_y, *device_z, *device_scales;
    int* device_info;
    const size_t bytes = input.size() * sizeof(float);
    CUDA_CHECK(cudaMalloc(&device_input, bytes));
    CUDA_CHECK(cudaMalloc(&device_y, bytes));
    CUDA_CHECK(cudaMalloc(&device_z, bytes));
    CUDA_CHECK(cudaMalloc(&device_scales, batch * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&device_info, batch * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(device_input, input.data(), bytes, cudaMemcpyHostToDevice));
    sci_tiled::initialize<<<batch, sci_tiled::INITIALIZE_THREADS>>>(
        device_input, device_y, device_z, device_scales, device_info, n, epsilon);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> y(input.size()), z(input.size()), scales(batch);
    std::vector<int> statuses(batch);
    CUDA_CHECK(cudaMemcpy(y.data(), device_y, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(z.data(), device_z, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(scales.data(), device_scales, batch * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(statuses.data(), device_info, batch * sizeof(int),
                          cudaMemcpyDeviceToHost));
    for (int b = 0; b < batch; ++b) {
        check(statuses[b] == (b < 2 ? SCI_SUCCESS : SCI_INVALID_INPUT),
              "initialization reports invalid input per matrix");
        double sum = 0.0;
        if (b < 2) {
            for (size_t i = 0; i < count; ++i) {
                double value = static_cast<double>(input[b * count + i]) +
                    (i / n == i % n ? epsilon : 0.0);
                sum += value * value;
            }
            double expected_scale = std::sqrt(sum);
            check(std::fabs(scales[b] / expected_scale - 1.0) < 1e-6,
                  "parallel norm agrees with the double-precision reference");
        }
        for (size_t i = 0; i < count; ++i) {
            float expected_y = b < 2
                ? (input[b * count + i] + (i / n == i % n ? epsilon : 0.0f)) / scales[b]
                : 0.0f;
            check(std::fabs(y[b * count + i] - expected_y) < 1e-6,
                  "initial Y is normalized or zero for invalid input");
            check(z[b * count + i] == (i / n == i % n ? 1.0f : 0.0f),
                  "initial Z is identity");
        }
    }
    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(device_y));
    CUDA_CHECK(cudaFree(device_z));
    CUDA_CHECK(cudaFree(device_scales));
    CUDA_CHECK(cudaFree(device_info));
}

// Independent double-precision Cholesky and triangular solve on the host.
static std::vector<double> reference_inverse(const std::vector<double>& root, int n) {
    std::vector<double> l(n * n, 0.0), inverse(n * n, 0.0);
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col <= row; ++col) {
            double value = root[row * n + col];
            for (int k = 0; k < col; ++k) {
                value -= l[row * n + k] * l[col * n + k];
            }
            l[row * n + col] = row == col ? std::sqrt(value) : value / l[col * n + col];
        }
    }
    for (int col = 0; col < n; ++col) {
        for (int row = col; row < n; ++row) {
            double value = row == col ? 1.0 : 0.0;
            for (int k = col; k < row; ++k) {
                value -= l[row * n + k] * inverse[k * n + col];
            }
            inverse[row * n + col] = value / l[row * n + row];
        }
    }
    return inverse;
}

static void run_case(int n, int batch, const std::vector<float>& input,
                     int iterations, float epsilon, float tolerance,
                     const std::vector<int>& expected_status,
                     const std::vector<std::vector<double>>& roots) {
    size_t matrix_bytes = input.size() * sizeof(float);
    float *device_input, *device_output;
    int* device_info;
    void* workspace = nullptr;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    size_t workspace_bytes = sci_workspace_bytes(n, batch);
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    CUDA_CHECK(cudaMalloc(&device_input, matrix_bytes));
    CUDA_CHECK(cudaMalloc(&device_output, matrix_bytes));
    CUDA_CHECK(cudaMalloc(&device_info, batch * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&workspace, workspace_bytes));
    CUDA_CHECK(cudaMemcpy(device_input, input.data(), matrix_bytes, cudaMemcpyHostToDevice));
    check(sci_launch(device_input, device_output, device_info, n, batch,
                     iterations, epsilon, tolerance, stream, nullptr, 0, handle)
              == cudaErrorInvalidValue, "matrix requires workspace");
    check(sci_launch(device_input, device_output, device_info, n, batch,
                     iterations, epsilon, tolerance, stream, workspace, workspace_bytes - 1, handle)
              == cudaErrorInvalidValue, "undersized workspace");
    CUBLAS_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));
    check(sci_launch(device_input, device_output, device_info, n, batch,
                     iterations, epsilon, tolerance, stream, workspace, workspace_bytes, handle)
              == cudaErrorInvalidValue, "device pointer mode must be rejected");
    CUBLAS_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
    check(sci_launch(device_input, device_output, device_info, n, batch,
                     iterations, epsilon, tolerance, nullptr, workspace, workspace_bytes, handle)
              == cudaErrorInvalidValue, "mismatched stream must be rejected");
    CUDA_CHECK(sci_launch(device_input, device_output, device_info, n, batch,
                          iterations, epsilon, tolerance, stream, workspace, workspace_bytes, handle));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> output(input.size());
    std::vector<int> info(batch);
    CUDA_CHECK(cudaMemcpy(output.data(), device_output, matrix_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(info.data(), device_info, batch * sizeof(int), cudaMemcpyDeviceToHost));
    for (int b = 0; b < batch; ++b) {
        if (info[b] != expected_status[b]) {
            std::fprintf(stderr, "matrix %d: status %d, expected %d\n",
                         b, info[b], expected_status[b]);
            std::exit(1);
        }
        if (info[b] != SCI_SUCCESS) {
            for (int i = 0; i < n * n; ++i) {
                check(std::isnan(output[b * n * n + i]), "failure output must be NaN");
            }
            continue;
        }
        std::vector<double> expected = reference_inverse(roots[b], n);
        for (int i = 0; i < n * n; ++i) {
            double actual = output[b * n * n + i];
            double limit = 2e-3 * std::fabs(expected[i]) + 2e-4;
            if (!std::isfinite(actual) || std::fabs(actual - expected[i]) > limit) {
                std::fprintf(stderr, "matrix %d element %d: got %.9g, expected %.9g\n",
                             b, i, actual, expected[i]);
                std::exit(1);
            }
        }
    }
    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_info));
    if (workspace) CUDA_CHECK(cudaFree(workspace));
    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

static void run_large_case(int n, float epsilon) {
    std::vector<double> root(n * n, 0.0);
    for (int row = 0; row < n; ++row) {
        root[row * n + row] = 1.0 + row * 0.01;
        if (row + 1 < n) {
            root[row * n + row + 1] = 0.08;
            root[(row + 1) * n + row] = 0.08;
        }
    }
    std::vector<float> matrices(2 * n * n, 0.0f);
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            double value = 0.0;
            for (int k = 0; k < n; ++k)
                value += root[row * n + k] * root[k * n + col];
            matrices[row * n + col] = static_cast<float>(value - (row == col ? epsilon : 0.0));
        }
    }
    // A bad matrix shares a batch with a valid matrix to check status isolation.
    matrices[n * n + 1] = 1.0f;
    run_case(n, 2, matrices, 60, epsilon, 1e-5f,
             {SCI_SUCCESS, SCI_INVALID_INPUT}, {root, {}});
}

static void check_potrf_diagonal_tile(int n, int base) {
    using POTRF = whitening::BatchedCholesky<WHITENING_SM, sci_tiled::TILE>;
    constexpr size_t buffer = static_cast<size_t>(POTRF::lda) * sci_tiled::TILE * sizeof(float);
    constexpr size_t shared = POTRF::shared_memory_size > buffer ? POTRF::shared_memory_size : buffer;
    constexpr int batch = 3;
    const int elements = n * n;
    std::vector<float> input(batch * elements, 0.0f);
    for (int b = 0; b < batch; ++b) {
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < n; ++col)
                input[b * elements + row * n + col] = row == col ? 4.0f : 0.1f;
        }
    }
    input[elements + base * n + base] = -1.0f;
    std::vector<int> statuses = {SCI_SUCCESS, SCI_SUCCESS, SCI_INVALID_INPUT};
    float* device_input;
    int* device_info;
    CUDA_CHECK(cudaMalloc(&device_input, input.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&device_info, statuses.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(device_input, input.data(), input.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_info, statuses.data(), statuses.size() * sizeof(int),
                          cudaMemcpyHostToDevice));
    sci_tiled::chol_diagonal<POTRF><<<batch, POTRF::block_dim, shared>>>(
        device_input, device_info, n, base);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> output(input.size());
    CUDA_CHECK(cudaMemcpy(output.data(), device_input, output.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(statuses.data(), device_info, statuses.size() * sizeof(int),
                          cudaMemcpyDeviceToHost));
    check(statuses[0] == SCI_SUCCESS, "positive definite diagonal tile succeeds");
    check(statuses[1] == SCI_NOT_POSITIVE_DEFINITE, "bad diagonal tile is reported");
    check(statuses[2] == SCI_INVALID_INPUT, "previous batch status is preserved");
    int width = std::min(sci_tiled::TILE, n - base);
    for (int row = 0; row < width; ++row) {
        for (int col = 0; col <= row; ++col) {
            double reconstructed = 0.0;
            for (int k = 0; k <= col; ++k)
                reconstructed += output[(base + row) * n + base + k] *
                                 output[(base + col) * n + base + k];
            check(std::fabs(reconstructed - input[(base + row) * n + base + col]) < 1e-4,
                  "cuSolverDx tile reconstructs the original matrix");
        }
    }
    for (int i = 0; i < elements; ++i)
        check(output[2 * elements + i] == input[2 * elements + i],
              "failed input must not be modified");
    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(device_info));
}

int main() {
    check_initialize(1);
    check_initialize(11);
    check_initialize(128);
    check_initialize(129);
    check_potrf_diagonal_tile(16, 0);
    check_potrf_diagonal_tile(19, 16);
    constexpr int n = 3;
    constexpr float epsilon = 1e-4f;
    const std::vector<double> root = {
        2.0, 0.3, -0.2,
        0.3, 1.5, 0.1,
        -0.2, 0.1, 0.8,
    };
    std::vector<float> matrices(4 * n * n, 0.0f);
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            double value = 0;
            for (int k = 0; k < n; ++k) {
                value += root[row * n + k] * root[k * n + col];
            }
            matrices[row * n + col] = static_cast<float>(value - (row == col ? epsilon : 0.0));
        }
    }
    matrices[n * n] = 4.0f;
    matrices[n * n + 4] = 1.0f;
    std::vector<double> rank_deficient_root = {
        std::sqrt(4.0 + epsilon), 0, 0,
        0, std::sqrt(1.0 + epsilon), 0,
        0, 0, std::sqrt(epsilon),
    };
    matrices[2 * n * n + 1] = 1.0f;  // asymmetric
    matrices[3 * n * n] = -1.0f;     // indefinite
    matrices[3 * n * n + 4] = 1.0f;
    matrices[3 * n * n + 8] = 1.0f;
    run_case(n, 4, matrices, 60, epsilon, 1e-6f,
             {SCI_SUCCESS, SCI_SUCCESS, SCI_INVALID_INPUT, SCI_SQRT_NOT_CONVERGED},
             {root, rank_deficient_root, {}, {}});

    run_case(1, 1, {0.0f}, 60, epsilon, 1e-6f,
             {SCI_SUCCESS}, {{std::sqrt(epsilon)}});

    std::vector<float> max_matrix(SCI_MAX_N * SCI_MAX_N, 0.0f);
    std::vector<double> max_root(SCI_MAX_N * SCI_MAX_N, 0.0);
    for (int i = 0; i < SCI_MAX_N; ++i) {
        max_matrix[i * SCI_MAX_N + i] = 1.0f + i * 0.05f;
        max_root[i * SCI_MAX_N + i] = std::sqrt(max_matrix[i * SCI_MAX_N + i] + epsilon);
    }
    run_case(SCI_MAX_N, 1, max_matrix, 60, epsilon, 1e-6f,
             {SCI_SUCCESS}, {max_root});
    run_large_case(33, epsilon);
    run_large_case(48, epsilon);
    run_large_case(65, epsilon);
    run_large_case(96, epsilon);
    {
        const int size = 33;
        std::vector<float> rank_deficient(size * size, 0.0f);
        std::vector<double> root(size * size, 0.0);
        rank_deficient[0] = 4.0f;
        rank_deficient[size + 1] = 1.0f;
        for (int i = 0; i < size; ++i)
            root[i * size + i] = std::sqrt(rank_deficient[i * size + i] + epsilon);
        run_case(size, 1, rank_deficient, 60, epsilon, 1e-5f, {SCI_SUCCESS}, {root});
    }
    check(sci_workspace_bytes(0, 1) == 0, "invalid workspace dimensions");
    check(sci_launch(nullptr, nullptr, nullptr, 0, 1, 10, epsilon, 1e-6f)
              == cudaErrorInvalidValue, "invalid launch arguments");
    std::puts("SCI CUDA tests passed");
    return 0;
}
