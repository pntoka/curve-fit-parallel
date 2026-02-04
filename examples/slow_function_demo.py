"""
Demonstration of parallel curve fitting speedup with slow functions.
"""
import numpy as np
import time
from curve_fit_parallel import curve_fit_parallel
from scipy.optimize import curve_fit


def gaussian(x, mu, sigma, alpha, time_delay=0.01):
    """Simulated slow function with artificial delay."""
    time.sleep(time_delay)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2 + alpha)


def main():
    # Setup test data
    real_mu = 5.56
    real_sigma = 1.2
    alpha = 0.5
    
    test_x = np.linspace(0, 10, 100)
    real_y = gaussian(test_x, real_mu, real_sigma, alpha, time_delay=0)
    
    # Standard scipy curve_fit
    print("Running standard curve_fit...")
    start_time = time.time()
    result_standard = curve_fit(
        gaussian, test_x, real_y, 
        p0=[3.5, 2.6, 0.1],
        bounds=([0, 0, 0], [10, 10, 10]),
        full_output=True
    )
    time_standard = time.time() - start_time
    
    print(f"Standard result: {result_standard[0]}")
    print(f"Function evaluations: {result_standard[2]['nfev']}")
    print(f"Execution time: {time_standard:.4f} seconds\n")
    
    # Parallel curve_fit
    print("Running parallel curve_fit...")
    start_time = time.time()
    result_parallel = curve_fit_parallel(
        gaussian, test_x, real_y,
        p0=[3.5, 2.6, 0.1],
        bounds=([0, 0, 0], [10, 10, 10]),
        full_output=True,
        parallel={"max_workers": 4, "forward": True},
        ftol=1e-12, xtol=1e-12, gtol=1e-12
    )
    time_parallel = time.time() - start_time
    
    print(f"Parallel result: {result_parallel[0]}")
    print(f"Function evaluations: {result_parallel[2]['nfev']}")
    print(f"Execution time: {time_parallel:.4f} seconds")
    
    speedup = time_standard / time_parallel
    print(f"\nSpeedup: {speedup:.2f}x")


if __name__ == "__main__":
    main()