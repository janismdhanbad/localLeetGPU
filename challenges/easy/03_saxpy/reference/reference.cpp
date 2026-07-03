// Reference CPU solution (answer key).
#include <cstddef>

extern "C" void solve(const float* X, float* Y, float a, size_t N) {
    for (size_t i = 0; i < N; ++i) {
        Y[i] = a * X[i] + Y[i];
    }
}
