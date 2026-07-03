// X, Y are host pointers (CPU backend). Y is in/out.
#include <cstddef>

extern "C" void solve(const float* X, float* Y, float a, size_t N) {
    for (size_t i = 0; i < N; ++i) {
        // TODO: update Y[i] to a*X[i] + Y[i].
    }
}
