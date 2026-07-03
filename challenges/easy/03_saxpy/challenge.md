# SAXPY

Compute the single-precision update `Y := a*X + Y` in place, where `a` is a
scalar and `X`, `Y` are vectors of length `N`:

```
Y[i] = a * X[i] + Y[i]   for i in 0 .. N-1
```

`Y` is both an input and an output (it is modified in place).

## Implementation

```c
extern "C" void solve(const float* X, float* Y, float a, size_t N);
```

## Example

```
a = 2
X = [ 1,  2,  3,  4]
Y = [10, 20, 30, 40]   (before)
Y = [12, 24, 36, 48]   (after)
```

## Constraints

- `1 <= N <= 100,000,000`
- Performance is measured with `N` = 20,000,000.
