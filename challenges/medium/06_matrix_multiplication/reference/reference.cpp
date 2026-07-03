// Reference CPU solution (answer key).
#include <cstddef>

extern "C" void solve(const float* A, const float* B, float* C,
                      size_t M, size_t K, size_t N) {
    for (size_t row = 0; row < M; ++row) {
        for (size_t col = 0; col < N; ++col) {
            float acc = 0.0f;
            for (size_t p = 0; p < K; ++p) {
                acc += A[row * K + p] * B[p * N + col];
            }
            C[row * N + col] = acc;
        }
    }
}
