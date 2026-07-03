// input, kernel, output are device pointers.
#include <cuda_runtime.h>

__global__ void conv1d(const float* input, const float* kernel, float* output,
                       size_t input_size, size_t kernel_size) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t out_size = input_size - kernel_size + 1;
    if (i < out_size) {
        // TODO: output[i] = sum over k of input[i + k] * kernel[k];
    }
}

extern "C" void solve(const float* input, const float* kernel, float* output,
                      size_t input_size, size_t kernel_size) {
    size_t out_size = input_size - kernel_size + 1;
    int threads = 256;
    int blocks = (int)((out_size + threads - 1) / threads);
    conv1d<<<blocks, threads>>>(input, kernel, output, input_size, kernel_size);
    cudaDeviceSynchronize();
}
