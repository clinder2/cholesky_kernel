#include "../csrc/whitening_kernel.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifndef TRI_INV_ARCH
#error "Define TRI_INV_ARCH to match the GPU (e.g. -DTRI_INV_ARCH=800 for SM 8.0)."
#endif

#define CUDA_CHECK(call) do { \
    cudaError_t error = (call); \
    if (error != cudaSuccess) { \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
        std::exit(1); \
    } \
} while (false)

static void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

template<int n>
static void test_cholesky(cudaStream_t stream) {
    constexpr int batch = 5;
    constexpr int count = n * n;
    std::vector<float> input(batch * count, 0.0f);
    for (int b = 0; b < 2; ++b) {
        std::vector<double> factor(count, 0.0);
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col <= row; ++col) {
                factor[row * n + col] = row == col ? 1.0 + row * 0.01 + b * 0.2
                    : 0.01 * ((row + 2 * col + b) % 7 - 3);
            }
        }
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col <= row; ++col) {
                double value = 0.0;
                for (int k = 0; k <= col; ++k)
                    value += factor[row * n + k] * factor[col * n + k];
                input[b * count + row * n + col] = static_cast<float>(value);
            }
        }
    }
    // Lower-fill POTRF must not read the upper triangle.
    input[1 * count + 1] = std::numeric_limits<float>::quiet_NaN();
    for (int b = 2; b < batch; ++b)
        for (int i = 0; i < n; ++i) input[b * count + i * n + i] = 1.0f;
    input[2 * count + 5 * n + 5] = -1.0f;
    input[3 * count + 7 * n + 2] = std::numeric_limits<float>::infinity();
    input[4 * count + 3 * n + 3] = 0.0f;

    float *device_input = nullptr, *device_output = nullptr;
    int* device_info = nullptr;
    CUDA_CHECK(cudaMalloc(&device_input, input.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&device_output, input.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&device_info, batch * sizeof(int)));
    CUDA_CHECK(cudaMemcpyAsync(device_input, input.data(), input.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    check((whitening::launch_chol<TRI_INV_ARCH, n>(nullptr, device_output, device_info, batch, stream))
              == cudaErrorInvalidValue, "Cholesky null input must fail");
    check((whitening::launch_chol<TRI_INV_ARCH, n>(device_input, device_input, device_info, batch, stream))
              == cudaErrorInvalidValue, "Cholesky in-place launch must fail");
    check((whitening::launch_chol<TRI_INV_ARCH, n>(device_input, device_output, device_info, 0, stream))
              == cudaErrorInvalidValue, "Cholesky empty batch must fail");
    CUDA_CHECK((whitening::launch_chol<TRI_INV_ARCH, n>(
        device_input, device_output, device_info, batch, stream)));
    std::vector<float> output(input.size()), preserved(input.size());
    std::vector<int> info(batch);
    CUDA_CHECK(cudaMemcpyAsync(output.data(), device_output, output.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(preserved.data(), device_input, preserved.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(info.data(), device_info, info.size() * sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check(std::memcmp(input.data(), preserved.data(), input.size() * sizeof(float)) == 0,
          "Cholesky must not modify input");
    check(info[0] == 0 && info[1] == 0 && info[2] == 6 &&
          info[3] == -1 && info[4] == 4, "Cholesky per-matrix status");
    for (int b = 0; b < batch; ++b) {
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < n; ++col) {
                float actual = output[b * count + row * n + col];
                if (info[b] != 0) {
                    check(std::isnan(actual), "failed Cholesky output must be NaN");
                    continue;
                }
                check(std::isfinite(actual), "successful Cholesky output must be finite");
                if (col > row) check(actual == 0.0f, "Cholesky upper triangle must be zero");
                if (row == col) check(actual > 0.0f, "Cholesky diagonal must be positive");
                if (col <= row) {
                    double product = 0.0;
                    for (int k = 0; k <= col; ++k)
                        product += static_cast<double>(output[b * count + row * n + k]) *
                                   output[b * count + col * n + k];
                    check(std::fabs(product - input[b * count + row * n + col]) < 1e-4,
                          "L @ L.T must reconstruct the input lower triangle");
                }
            }
        }
    }
    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_info));
}

int main() {
    constexpr int n = 32;
    constexpr int batch = 5;
    constexpr int count = n * n;
    std::vector<float> input(batch * count, 0.0f);
    for (int b = 0; b < batch; ++b) {
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col <= row; ++col) {
                input[b * count + row * n + col] = row == col
                    ? (b == 1 ? -1.5f : 1.5f + 0.01f * row)
                    : 0.01f * ((row + 2 * col + b) % 7 - 3);
            }
        }
    }
    input[2 * count + 5 * n + 5] = 0.0f;
    input[3 * count + 7 * n + 2] = std::numeric_limits<float>::quiet_NaN();
    // The upper triangle is not part of the input to a lower triangular solve.
    input[4 * count + 2] = std::numeric_limits<float>::quiet_NaN();
    float *device_input = nullptr, *device_output = nullptr;
    int* device_info = nullptr;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    test_cholesky<16>(stream);
    test_cholesky<32>(stream);
    CUDA_CHECK(cudaMalloc(&device_input, input.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&device_output, input.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&device_info, batch * sizeof(int)));
    CUDA_CHECK(cudaMemcpyAsync(device_input, input.data(), input.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    check(whitening::launch_tri_inv<TRI_INV_ARCH>(nullptr, device_output, device_info, batch, stream)
              == cudaErrorInvalidValue, "null input must fail");
    check(whitening::launch_tri_inv<TRI_INV_ARCH>(device_input, device_input, device_info, batch, stream)
              == cudaErrorInvalidValue, "in-place launch must fail");
    check(whitening::launch_tri_inv<TRI_INV_ARCH>(device_input, device_output, device_info, 0, stream)
              == cudaErrorInvalidValue, "empty batch must fail");
    CUDA_CHECK(whitening::launch_tri_inv<TRI_INV_ARCH>(
        device_input, device_output, device_info, batch, stream));
    std::vector<float> output(input.size());
    std::vector<int> info(batch);
    CUDA_CHECK(cudaMemcpyAsync(output.data(), device_output, output.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(info.data(), device_info, info.size() * sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check(info[0] == 0 && info[1] == 0 && info[2] == 6 &&
          info[3] == -1 && info[4] == 0, "per-matrix status");
    for (int b = 0; b < batch; ++b) {
        if (info[b] != 0) {
            for (int i = 0; i < count; ++i)
                check(std::isnan(output[b * count + i]), "failure output must be NaN");
            continue;
        }
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < n; ++col) {
                double product = 0.0;
                for (int k = 0; k <= row; ++k)
                    product += static_cast<double>(input[b * count + row * n + k]) *
                               output[b * count + k * n + col];
                double expected = row == col ? 1.0 : 0.0;
                check(std::isfinite(output[b * count + row * n + col]),
                      "successful output must be finite");
                check(std::fabs(product - expected) < 1e-4, "L @ inverse must equal identity");
            }
        }
    }
    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_info));
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::puts("cuSolverDx triangular inverse tests passed");
    return 0;
}
