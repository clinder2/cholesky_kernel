#ifndef SCI_TORCH_CUH
#define SCI_TORCH_CUH

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cmath>
#include <limits>
#include "sci_kernel.cuh"

torch::Tensor LaunchSCI(torch::Tensor input, int64_t iterations,
                        double epsilon, double tolerance) {
    TORCH_CHECK(input.is_cuda(), "LaunchSCI requires a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32, "LaunchSCI requires float32 input");
    TORCH_CHECK(input.dim() == 3 && input.size(1) == input.size(2),
                "LaunchSCI expects a batch of square matrices with shape (batch, n, n)");
    TORCH_CHECK(input.is_contiguous(), "LaunchSCI requires contiguous input");
    TORCH_CHECK(input.size(0) >= 1 && input.size(0) <= 65535 &&
                input.size(1) >= 1 && input.size(1) <= 46340,
                "LaunchSCI supports batch sizes 1..65535 and dimensions 1..46340");
    TORCH_CHECK(iterations >= 1 && iterations <= std::numeric_limits<int>::max(),
                "LaunchSCI iterations must be a positive int");
    float eps = static_cast<float>(epsilon);
    float tol = static_cast<float>(tolerance);
    TORCH_CHECK(std::isfinite(eps) && eps > 0, "LaunchSCI epsilon must be positive finite float32");
    TORCH_CHECK(std::isfinite(tol) && tol > 0, "LaunchSCI tolerance must be positive finite float32");

    c10::cuda::CUDAGuard guard(input.device());
    int n = static_cast<int>(input.size(1));
    int batch = static_cast<int>(input.size(0));
    size_t bytes = n > SCI_MAX_N ? sci_workspace_bytes(n, batch) : 0;
    TORCH_CHECK(n <= SCI_MAX_N || (bytes > 0 &&
                bytes <= static_cast<size_t>(std::numeric_limits<int64_t>::max())),
                "LaunchSCI workspace size is unsupported");

    auto output = torch::empty_like(input);
    auto info = torch::empty({batch}, input.options().dtype(torch::kInt32));
    auto workspace = torch::empty({static_cast<int64_t>(bytes)}, input.options().dtype(torch::kUInt8));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(input.get_device()).stream();
    C10_CUDA_CHECK(sci_launch(input.data_ptr<float>(), output.data_ptr<float>(),
                             info.data_ptr<int>(), n, batch, static_cast<int>(iterations),
                             eps, tol, stream, bytes ? workspace.data_ptr() : nullptr, bytes));

    // Reading status synchronizes the current stream and keeps workspace alive.
    auto host_info = info.cpu();
    const int* statuses = host_info.data_ptr<int>();
    for (int i = 0; i < batch; ++i) {
        TORCH_CHECK(statuses[i] == SCI_SUCCESS, "LaunchSCI failed for batch index ", i,
                    " with status ", statuses[i],
                    " (1: invalid input, 2: square root did not converge, "
                    "3: Cholesky or inversion failed)");
    }
    return output;
}

#endif
