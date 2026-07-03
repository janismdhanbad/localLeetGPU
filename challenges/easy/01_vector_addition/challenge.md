# Vector Addition

Given two input vectors `A` and `B`, each of length `N`, compute their
element-wise sum into the output vector `C`:

```
C[i] = A[i] + B[i]   for i in 0 .. N-1
```

All vectors hold 32-bit floating-point numbers.

## Implementation

Implement:

```c
extern "C" void solve(const float* A, const float* B, float* C, size_t N);
```

- `A`, `B`, `C` are pointers to device memory (CUDA/Metal) or host memory (CPU
  backend). `C` is write-only.
- `N` is the number of elements.

## Example

```
A = [1, 2, 3, 4]
B = [5, 6, 7, 8]
C = [6, 8, 10, 12]
```

## Constraints

- `1 <= N <= 100,000,000`
- Performance is measured with `N` = 20,000,000.
