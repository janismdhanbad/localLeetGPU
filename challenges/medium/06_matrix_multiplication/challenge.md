# Matrix Multiplication

Multiply a `M x K` matrix `A` by a `K x N` matrix `B` to produce a `M x N`
matrix `C`, all in row-major order:

```
C[i, j] = sum over p of A[i, p] * B[p, j]
```

## Implementation

```c
extern "C" void solve(const float* A, const float* B, float* C,
                      size_t M, size_t K, size_t N);
```

## Example

```
A (2x2) = [[1, 2],      B (2x2) = [[5, 6],      C (2x2) = [[19, 22],
           [3, 4]]                 [7, 8]]                 [43, 50]]
```

## Constraints

- `1 <= M, K, N <= 4096`
- Comparison tolerance is relaxed (`atol = rtol = 1e-2`) to allow for float32
  accumulation order differing from the reference.
- Performance is measured with `M = K = N = 1024`.
