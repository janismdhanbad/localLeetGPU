// Reference CPU solution (answer key).
#include <cstddef>

extern "C" void solve(const float* input, const float* kernel, float* output,
                      size_t input_size, size_t kernel_size) {
    size_t out_size = input_size - kernel_size + 1;
    for (size_t i = 0; i < out_size; ++i) {
        float s = 0.0f;
        for (size_t k = 0; k < kernel_size; ++k) {
            s += input[i + k] * kernel[k];
        }
        output[i] = s;
    }
}
