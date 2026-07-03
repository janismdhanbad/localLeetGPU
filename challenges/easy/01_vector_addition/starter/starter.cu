// A, B, C are device pointers (i.e. pointers to memory on the GPU).
#include <cuda_runtime.h>

__global__ void vector_add(const float* A, const float* B, float* C, size_t N) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < N) {
        // TODO: compute C[i] from A[i] and B[i].
    }
}

extern "C" void solve(const float* A, const float* B, float* C, size_t N) {
    int threads = 256;
    int blocks = (int)((N + threads - 1) / threads);
    vector_add<<<blocks, threads>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
