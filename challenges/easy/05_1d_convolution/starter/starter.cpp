// input, kernel, output are host pointers (CPU backend).
#include <cstddef>

extern "C" void solve(const float* input, const float* kernel, float* output,
                      size_t input_size, size_t kernel_size) {
    size_t out_size = input_size - kernel_size + 1;
    for (size_t i = 0; i < out_size; ++i) {
        // TODO: output[i] = sum over k of input[i + k] * kernel[k];
    }
}
