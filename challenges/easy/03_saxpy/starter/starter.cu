// X, Y are device pointers (i.e. pointers to memory on the GPU). Y is in/out.
#include <cuda_runtime.h>

__global__ void saxpy(const float* X, float* Y, float a, size_t N) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < N) {
        // TODO: update Y[i] to a*X[i] + Y[i].
    }
}

extern "C" void solve(const float* X, float* Y, float a, size_t N) {
    int threads = 256;
    int blocks = (int)((N + threads - 1) / threads);
    saxpy<<<blocks, threads>>>(X, Y, a, N);
    cudaDeviceSynchronize();
}
