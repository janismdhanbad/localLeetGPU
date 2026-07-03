// Reference CUDA solution (answer key). Naive one-thread-per-output kernel.
#include <cuda_runtime.h>

__global__ void matmul(const float* A, const float* B, float* C,
                       size_t M, size_t K, size_t N) {
    size_t row = blockIdx.y * (size_t)blockDim.y + threadIdx.y;
    size_t col = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (size_t p = 0; p < K; ++p) {
            acc += A[row * K + p] * B[p * N + col];
        }
        C[row * N + col] = acc;
    }
}

extern "C" void solve(const float* A, const float* B, float* C,
                      size_t M, size_t K, size_t N) {
    dim3 threads(16, 16);
    dim3 blocks((unsigned)((N + 15) / 16), (unsigned)((M + 15) / 16));
    matmul<<<blocks, threads>>>(A, B, C, M, K, N);
    cudaDeviceSynchronize();
}
