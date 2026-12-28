#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <algorithm>
#include <cstdint>

#include "common.cuh"

namespace cudalab {

template <typename scalar_t>
__global__ void vector_add_kernel(const scalar_t* __restrict__ a,
                                  const scalar_t* __restrict__ b,
                                  scalar_t* __restrict__ out,
                                  int64_t n) {
  // 用 int64 计算全局下标：元素数超过 2^31 时 int 会溢出
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = a[i] + b[i];
  }
}

__global__ void vector_add_float4_kernel(const float* a, const float* b, float* __restrict__ out,
                                         int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t groups = n / 4;
  if (i < groups) {
    const float4 x = reinterpret_cast<const float4*>(a)[i];
    const float4 y = reinterpret_cast<const float4*>(b)[i];
    reinterpret_cast<float4*>(out)[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
  }
  // 同一次发射中，最前面的 0～3 个线程各补一个尾元素，与四元组不重叠。
  if (i < n % 4) {
    const int64_t j = groups * 4 + i;
    out[j] = a[j] + b[j];
  }
}

template <bool TryFloat4>
at::Tensor vector_add_cuda(const at::Tensor& a, const at::Tensor& b) {
  CHECK_INPUT(a);
  CHECK_INPUT(b);
  TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have the same shape, got ", a.sizes(),
              " and ", b.sizes());
  TORCH_CHECK(a.scalar_type() == b.scalar_type(), "a and b must have the same dtype");
  TORCH_CHECK(a.device() == b.device(), "a and b must be on the same device");

  // 多卡时保证 kernel 发射到输入所在的 GPU
  const c10::cuda::CUDAGuard device_guard(a.device());

  at::Tensor out = at::empty_like(a);
  const int64_t n = a.numel();
  if (n == 0) {
    return out;
  }

  constexpr int kThreadsPerBlock = 256;
  const int64_t num_blocks = ceil_div<int64_t>(n, kThreadsPerBlock);
  // 必须使用 PyTorch 的当前 stream，才能与前后的 torch 算子保持正确的执行顺序
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if constexpr (TryFloat4) {
    if (a.scalar_type() == at::kFloat) {
      const auto* x = a.const_data_ptr<float>();
      const auto* y = b.const_data_ptr<float>();
      auto* z = out.mutable_data_ptr<float>();
      // data_ptr 包含 storage_offset。连续切片的实际首地址仍可能错位。
      const auto addresses = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
                             reinterpret_cast<uintptr_t>(z);
      if (addresses % alignof(float4) == 0) {
        // n=1、2、3 时没有完整四元组，仍需一块来处理尾部。
        const int64_t blocks = std::max<int64_t>(1, ceil_div<int64_t>(n / 4, kThreadsPerBlock));
        vector_add_float4_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(x, y, z, n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
      }
    }
  }

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, a.scalar_type(), "vector_add_cuda", [&] {
    vector_add_kernel<scalar_t><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
        a.const_data_ptr<scalar_t>(), b.const_data_ptr<scalar_t>(),
        out.mutable_data_ptr<scalar_t>(), n);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}

TORCH_LIBRARY_IMPL(cudalab, CUDA, m) {
  m.impl("vector_add", &vector_add_cuda<false>);
  m.impl("vector_add_float4", &vector_add_cuda<true>);
}

}  // namespace cudalab
