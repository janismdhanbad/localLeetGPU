// input, output are device pointers (i.e. pointers to memory on the GPU).
#include <cuda_runtime.h>

__global__ void relu(const float* input, float* output, size_t N) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < N) {
        // TODO: write max(0, input[i]) into output[i].
    }
}

extern "C" void solve(const float* input, float* output, size_t N) {
    int threads = 256;
    int blocks = (int)((N + threads - 1) / threads);
    relu<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}
