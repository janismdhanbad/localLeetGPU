// input, output are host pointers (CPU backend, for GPU-less practice/testing).
#include <cstddef>

extern "C" void solve(const float* input, float* output, size_t N) {
    for (size_t i = 0; i < N; ++i) {
        // TODO: write max(0, input[i]) into output[i].
    }
}
