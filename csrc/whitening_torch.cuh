#ifndef WHITENING_TORCH_CUH
#define WHITENING_TORCH_CUH

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include "whitening_kernel.cuh"

#ifndef WHITENING_SM
#error "Define WHITENING_SM to match the target GPU architecture."
#endif

namespace {
torch::Tensor launch_whitening(torch::Tensor input, bool cholesky) {
    const char* name = cholesky ? "LaunchChol" : "LaunchTriInv";
    TORCH_CHECK(input.is_cuda(), name, " requires a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, name, " requires float32 input");
    TORCH_CHECK(input.dim() == 3 && input.size(1) == input.size(2),
                name, " expects a batch of square matrices with shape (batch, n, n)");
    TORCH_CHECK(input.is_contiguous(), name, " requires contiguous input");
    TORCH_CHECK(input.size(0) >= 1 && input.size(0) <= 65535 &&
                input.size(1) >= 1 && input.size(1) <= whitening::WHITENING_MAX_N,
                name, " supports batch sizes 1..65535 and dimensions 1..",
                whitening::WHITENING_MAX_N);

    c10::cuda::CUDAGuard guard(input.device());
    const int64_t n = input.size(1);
    const int batch = static_cast<int>(input.size(0));
    auto padded = input;
    if (n != whitening::WHITENING_MAX_N) {
        padded = torch::eye(whitening::WHITENING_MAX_N, input.options())
                     .unsqueeze(0).repeat({batch, 1, 1});
        padded.slice(1, 0, n).slice(2, 0, n).copy_(input);
    }
    auto output = torch::empty_like(padded);
    auto info = torch::empty({batch}, input.options().dtype(torch::kInt32));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.get_device()).stream();
    cudaError_t error = cholesky
        ? whitening::launch_chol<WHITENING_SM>(padded.data_ptr<float>(),
              output.data_ptr<float>(), info.data_ptr<int>(), batch, stream)
        : whitening::launch_tri_inv<WHITENING_SM>(padded.data_ptr<float>(),
              output.data_ptr<float>(), info.data_ptr<int>(), batch, stream);
    C10_CUDA_CHECK(error);

    auto host_info = info.cpu();
    const int* statuses = host_info.data_ptr<int>();
    for (int i = 0; i < batch; ++i) {
        TORCH_CHECK(statuses[i] == 0, name, " failed for batch index ", i,
                    " with status ", statuses[i],
                    " (positive: failing 1-based diagonal, -1: nonfinite input, "
                    "-2: nonfinite output)");
    }
    return n == whitening::WHITENING_MAX_N ? output
        : output.slice(1, 0, n).slice(2, 0, n).contiguous();
}
}

torch::Tensor LaunchTriInv(torch::Tensor input) {
    return launch_whitening(input, false);
}

torch::Tensor LaunchChol(torch::Tensor input) {
    return launch_whitening(input, true);
}

#endif
