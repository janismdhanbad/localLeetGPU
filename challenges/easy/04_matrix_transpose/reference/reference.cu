// Reference CUDA solution (answer key). Naive (non-tiled) transpose.
#include <cuda_runtime.h>

__global__ void transpose(const float* input, float* output, size_t rows, size_t cols) {
    size_t i = blockIdx.y * (size_t)blockDim.y + threadIdx.y;  // row of input
    size_t j = blockIdx.x * (size_t)blockDim.x + threadIdx.x;  // col of input
    if (i < rows && j < cols) {
        output[j * rows + i] = input[i * cols + j];
    }
}

extern "C" void solve(const float* input, float* output, size_t rows, size_t cols) {
    dim3 threads(16, 16);
    dim3 blocks((unsigned)((cols + 15) / 16), (unsigned)((rows + 15) / 16));
    transpose<<<blocks, threads>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
