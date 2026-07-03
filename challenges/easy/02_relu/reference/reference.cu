// Reference CUDA solution (answer key).
#include <cuda_runtime.h>

__global__ void relu(const float* input, float* output, size_t N) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < N) {
        float x = input[i];
        output[i] = x > 0.0f ? x : 0.0f;
    }
}

extern "C" void solve(const float* input, float* output, size_t N) {
    int threads = 256;
    int blocks = (int)((N + threads - 1) / threads);
    relu<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}
