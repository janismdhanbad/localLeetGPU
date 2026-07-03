// Reference CUDA solution (answer key). One thread per element.
#include <cuda_runtime.h>

__global__ void vector_add(const float* A, const float* B, float* C, size_t N) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}

extern "C" void solve(const float* A, const float* B, float* C, size_t N) {
    int threads = 256;
    int blocks = (int)((N + threads - 1) / threads);
    vector_add<<<blocks, threads>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
