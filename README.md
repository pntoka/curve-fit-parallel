# curve-fit-parallel

Parallel curve fitting for slow-to-evaluate functions using multiprocessing.

## Installation

```bash
pip install curve-fit-parallel
```

Or with uv:
```bash
uv pip install curve-fit-parallel
```

## Quick Start

```python
import numpy as np
from curve_fit_parallel import curve_fit_parallel

def slow_function(x, a, b, c):
    # Your computationally expensive function
    return a * np.exp(-b * x) + c

xdata = np.linspace(0, 10, 100)
ydata = slow_function(xdata, 2.5, 1.3, 0.5) + 0.2 * np.random.randn(100)

# Parallel fitting with 4 workers
popt, pcov = curve_fit_parallel(
    slow_function, xdata, ydata,
    p0=[1, 1, 1],
    parallel={"max_workers": 4}
)
```

## Features

- Drop-in replacement for `scipy.optimize.curve_fit`
- Shared memory optimization for large datasets
- Automatic parallelization of Jacobian computation
- Support for bounded optimization
- Works with slow-to-evaluate functions

## Performance

For functions that take significant time to evaluate, parallel-curve-fit can provide substantial speedups:

- 3-4x speedup with 4 workers for typical use cases
- Shared memory optimization reduces overhead for large datasets
- Best performance with `jac='2-point'` or `jac='3-point'`

See `examples/slow_function_demo.py` for a complete demonstration.

## License

MIT License