// A, B, C are host pointers (CPU backend, for GPU-less practice/testing).
#include <cstddef>

extern "C" void solve(const float* A, const float* B, float* C, size_t N) {
    for (size_t i = 0; i < N; ++i) {
        // TODO: compute C[i] from A[i] and B[i].
    }
}
