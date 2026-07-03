// input, output are host pointers, row-major (CPU backend).
#include <cstddef>

extern "C" void solve(const float* input, float* output, size_t rows, size_t cols) {
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            // TODO: output[j * rows + i] = input[i * cols + j];
        }
    }
}
