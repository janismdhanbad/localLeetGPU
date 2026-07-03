// A, B, C are host pointers, row-major (CPU backend).
#include <cstddef>

extern "C" void solve(const float* A, const float* B, float* C,
                      size_t M, size_t K, size_t N) {
    for (size_t row = 0; row < M; ++row) {
        for (size_t col = 0; col < N; ++col) {
            // TODO: C[row * N + col] = sum over p of A[row*K + p] * B[p*N + col];
        }
    }
}
