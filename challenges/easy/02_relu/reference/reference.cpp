// Reference CPU solution (answer key).
#include <cstddef>

extern "C" void solve(const float* input, float* output, size_t N) {
    for (size_t i = 0; i < N; ++i) {
        float x = input[i];
        output[i] = x > 0.0f ? x : 0.0f;
    }
}
