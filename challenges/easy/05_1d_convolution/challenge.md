# 1D Convolution

Slide a `kernel_size`-length filter over an `input_size`-length signal and, at
each valid position, compute the dot product (cross-correlation form, no kernel
flip):

```
output[i] = sum over k of input[i + k] * kernel[k]
```

The output has length `input_size - kernel_size + 1`.

## Implementation

```c
extern "C" void solve(const float* input, const float* kernel, float* output,
                      size_t input_size, size_t kernel_size);
```

## Example

```
input  = [1, 2, 3, 4, 5]
kernel = [1, 0, -1]
output = [1-3, 2-4, 3-5] = [-2, -2, -2]
```

## Constraints

- `1 <= kernel_size <= input_size`
- Performance is measured with `input_size = 10,000,000`, `kernel_size = 15`.
