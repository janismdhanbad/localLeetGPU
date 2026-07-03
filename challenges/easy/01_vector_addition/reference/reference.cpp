// Reference CPU solution (answer key).
#include <cstddef>

extern "C" void solve(const float* A, const float* B, float* C, size_t N) {
    for (size_t i = 0; i < N; ++i) {
        C[i] = A[i] + B[i];
    }
}
