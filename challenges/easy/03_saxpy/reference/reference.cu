// Reference CUDA solution (answer key).
#include <cuda_runtime.h>

__global__ void saxpy(const float* X, float* Y, float a, size_t N) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < N) {
        Y[i] = a * X[i] + Y[i];
    }
}

extern "C" void solve(const float* X, float* Y, float a, size_t N) {
    int threads = 256;
    int blocks = (int)((N + threads - 1) / threads);
    saxpy<<<blocks, threads>>>(X, Y, a, N);
    cudaDeviceSynchronize();
}
