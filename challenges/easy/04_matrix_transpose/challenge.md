# Matrix Transpose

Transpose a `rows x cols` matrix stored in row-major order into a `cols x rows`
matrix:

```
output[j, i] = input[i, j]
```

Equivalently, with row-major flat indexing:

```
output[j * rows + i] = input[i * cols + j]
```

## Implementation

```c
extern "C" void solve(const float* input, float* output, size_t rows, size_t cols);
```

## Example

```
input (2x3):        output (3x2):
[[1, 2, 3],         [[1, 4],
 [4, 5, 6]]          [2, 5],
                     [3, 6]]
```

## Constraints

- `1 <= rows, cols <= 8192`
- Performance is measured with `rows = cols = 4096`.
