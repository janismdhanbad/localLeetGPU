# ReLU

Apply the Rectified Linear Unit activation element-wise to an input vector of
length `N`:

```
output[i] = max(0, input[i])
```

## Implementation

```c
extern "C" void solve(const float* input, float* output, size_t N);
```

## Example

```
input  = [-2, -1, 0, 1, 2]
output = [ 0,  0, 0, 1, 2]
```

## Constraints

- `1 <= N <= 100,000,000`
- Performance is measured with `N` = 20,000,000.
