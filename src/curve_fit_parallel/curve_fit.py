import numpy as np
import warnings
import multiprocessing as mp
import ctypes
from scipy.optimize import OptimizeResult, OptimizeWarning
from scipy.linalg import svd, cholesky, solve_triangular, LinAlgError
from scipy._lib._util import getfullargspec_no_self as _getfullargspec
from scipy.optimize._minimize import Bounds
from scipy.optimize._lsq.least_squares import prepare_bounds
from typing import Callable, Optional, Union, Tuple, Dict, Any
from numpy.typing import ArrayLike
import cloudpickle
import pickle

from .lsq_parallel import least_squares_parallel


class SharedMemoryCurveFitWrapper:
    """Optimized wrapper using shared memory for large datasets."""
    
    def __init__(self, func, xdata, ydata, transform=None):
        self.func = func
        self.xdata = np.asarray(xdata, dtype=np.float64)
        self.ydata = np.asarray(ydata, dtype=np.float64)
        self.transform = transform
        
        # Pre-serialize the function once
        self.func_bytes = cloudpickle.dumps(func)
        
        # Create shared memory buffers
        self.xdata_shape = self.xdata.shape
        self.ydata_shape = self.ydata.shape
        
        self.xdata_buffer = mp.RawArray(ctypes.c_double, self.xdata.size)
        self.ydata_buffer = mp.RawArray(ctypes.c_double, self.ydata.size)
        
        # Copy data to shared memory
        np.frombuffer(self.xdata_buffer, dtype=np.float64)[:] = self.xdata.flat
        np.frombuffer(self.ydata_buffer, dtype=np.float64)[:] = self.ydata.flat
    
    def get_init_args(self):
        """Get initialization arguments for worker processes."""
        return (self.xdata_shape, self.xdata_buffer, 
                self.ydata_shape, self.ydata_buffer,
                self.transform, self.func_bytes)
    
    def __call__(self, params):
        """For single-threaded fallback or direct evaluation."""
        try:
            residuals = self.func(self.xdata, *params) - self.ydata
            
            if self.transform is None:
                return residuals
            elif self.transform.ndim == 1:
                return self.transform * residuals
            else:
                return solve_triangular(self.transform, residuals, lower=True)
        except Exception:
            return np.ones_like(self.ydata) * 1e6

class OptimizedCurveFitWrapper:
    """Optimized wrapper with pre-serialization for smaller datasets."""
    
    def __init__(self, func, xdata, ydata, transform=None):
        # Pre-serialize the function once
        self.func_bytes = cloudpickle.dumps(func)
        self.xdata = np.asarray(xdata, dtype=np.float64)
        self.ydata = np.asarray(ydata, dtype=np.float64)
        self.transform = transform
        self._func_cache = None
    
    def _get_func(self):
        """Lazy deserialization of function."""
        if self._func_cache is None:
            self._func_cache = cloudpickle.loads(self.func_bytes)
        return self._func_cache
    
    def __call__(self, params):
        """Evaluate with minimal serialization overhead."""
        try:
            func = self._get_func()
            residuals = func(self.xdata, *params) - self.ydata
            
            if self.transform is None:
                return residuals
            elif self.transform.ndim == 1:
                return self.transform * residuals
            else:
                return solve_triangular(self.transform, residuals, lower=True)
        except Exception:
            return np.ones_like(self.ydata) * 1e6
    
    def __getstate__(self):
        """Custom pickling to avoid re-serializing."""
        state = self.__dict__.copy()
        state['_func_cache'] = None
        return state

# Keep original wrappers for compatibility
class CurveFitWrapper:
    """Original picklable wrapper for curve fitting functions."""
    
    def __init__(self, func, xdata, ydata, transform=None):
        self.func = func
        self.xdata = xdata
        self.ydata = ydata
        self.transform = transform
    
    def __call__(self, params):
        """Evaluate the wrapped function."""
        try:
            residuals = self.func(self.xdata, *params) - self.ydata
            
            if self.transform is None:
                return residuals
            elif self.transform.ndim == 1:
                return self.transform * residuals
            else:
                return solve_triangular(self.transform, residuals, lower=True)
        except Exception:
            return np.ones_like(self.ydata) * 1e6

class CurveFitJacobianWrapper:
    """Picklable wrapper for curve fitting Jacobian functions."""
    
    def __init__(self, jac, xdata, transform=None):
        self.jac = jac
        self.xdata = xdata
        self.transform = transform
    
    def __call__(self, params):
        """Evaluate the wrapped Jacobian."""
        jac_result = np.asarray(self.jac(self.xdata, *params))
        
        if self.transform is None:
            return jac_result
        elif self.transform.ndim == 1:
            return self.transform[:, np.newaxis] * jac_result
        else:
            return solve_triangular(self.transform, jac_result, lower=True)

def _initialize_feasible_params(lb, ub):
    """Initialize feasible parameter values within bounds."""
    p0 = np.ones_like(lb)
    lb_finite = np.isfinite(lb)
    ub_finite = np.isfinite(ub)

    mask = lb_finite & ub_finite
    p0[mask] = 0.5 * (lb[mask] + ub[mask])

    mask = lb_finite & ~ub_finite
    p0[mask] = lb[mask] + 1

    mask = ~lb_finite & ub_finite
    p0[mask] = ub[mask] - 1

    return p0

def curve_fit_parallel(
    f: Callable,
    xdata: ArrayLike,
    ydata: ArrayLike,
    p0: Optional[ArrayLike] = None,
    sigma: Optional[ArrayLike] = None,
    absolute_sigma: bool = False,
    check_finite: bool = True,
    bounds=(-np.inf, np.inf),
    method: Optional[str] = None,
    jac: Optional[Union[str, Callable]] = None,
    *,
    full_output: bool = False,
    parallel: Optional[Dict] = None,
    **kwargs
):
    """
    Use parallel non-linear least squares to fit a function to data.
    
    Enhanced with shared memory optimization for better performance.
    """
    
    # Determine number of parameters
    if p0 is None:
        sig = _getfullargspec(f)
        args = sig.args
        if len(args) < 2:
            raise ValueError("Unable to determine number of fit parameters.")
        n = len(args) - 1
    else:
        p0 = np.atleast_1d(p0)
        n = p0.size

    # Handle bounds
    if isinstance(bounds, Bounds):
        lb, ub = bounds.lb, bounds.ub
    else:
        lb, ub = prepare_bounds(bounds, n)
        
    if p0 is None:
        p0 = _initialize_feasible_params(lb, ub)

    # Determine method
    bounded_problem = np.any((lb > -np.inf) | (ub < np.inf))
    if method is None:
        if bounded_problem:
            method = 'trf'
        else:
            method = 'lm'

    if method == 'lm' and bounded_problem:
        raise ValueError("Method 'lm' only works for unconstrained problems. "
                         "Use 'trf' or 'dogbox' instead.")

    # Process input data
    if check_finite:
        ydata = np.asarray_chkfinite(ydata, float)
        if isinstance(xdata, (list, tuple, np.ndarray)):
            xdata = np.asarray_chkfinite(xdata, float)
    else:
        ydata = np.asarray(ydata, float)
        if isinstance(xdata, (list, tuple, np.ndarray)):
            xdata = np.asarray(xdata, float)

    if ydata.size == 0:
        raise ValueError("`ydata` must not be empty!")

    # Handle sigma (uncertainty) parameter
    transform = None
    if sigma is not None:
        sigma = np.asarray(sigma)
        
        if sigma.shape == (ydata.size,):
            transform = 1.0 / sigma
        elif sigma.shape == (ydata.size, ydata.size):
            try:
                transform = cholesky(sigma, lower=True)
            except LinAlgError as e:
                raise ValueError("`sigma` must be positive definite.") from e
        else:
            raise ValueError("`sigma` has incorrect shape.")

    # Choose wrapper based on data size and parallel config
    parallel_config = parallel or {}
    use_shared_memory = parallel_config.get('use_shared_memory', True)
    data_size = len(ydata) * (len(np.atleast_1d(xdata)) if hasattr(xdata, '__len__') else 1)
    
    # Remove any executor from parallel_config to avoid pickle issues
    parallel_config = {k: v for k, v in parallel_config.items() if k != 'executor'}
    
    # Use shared memory for larger datasets and when parallel processing is enabled
    if (use_shared_memory and data_size > 1000 and 
        (jac in ['2-point', '3-point'] or jac is None) and method != 'lm'):
        func_wrapped = SharedMemoryCurveFitWrapper(f, xdata, ydata, transform)
        parallel_config['use_shared_memory'] = True
        parallel_config['shared_wrapper'] = func_wrapped
    elif data_size > 500:
        func_wrapped = OptimizedCurveFitWrapper(f, xdata, ydata, transform)
    else:
        func_wrapped = CurveFitWrapper(f, xdata, ydata, transform)
    
    # Wrap Jacobian if provided
    if callable(jac):
        jac_wrapped = CurveFitJacobianWrapper(jac, xdata, transform)
    elif jac is None and method != 'lm':
        jac_wrapped = '2-point'
    else:
        jac_wrapped = jac

    # Check for invalid args in kwargs
    if 'args' in kwargs:
        raise ValueError("'args' is not a supported keyword argument.")

    # Perform the optimization
    if method == 'lm':
        from scipy.optimize import least_squares
        
        if ydata.size != 1 and n > ydata.size:
            raise TypeError(f"The number of func parameters={n} must not "
                           f"exceed the number of data points={ydata.size}")
                           
        res = least_squares(
            func_wrapped, p0, jac=jac_wrapped, bounds=(lb, ub), method=method,
            **kwargs
        )
    else:
        if 'max_nfev' not in kwargs:
            kwargs['max_nfev'] = kwargs.pop('maxfev', None)
            
        res = least_squares_parallel(
            fun=func_wrapped,
            x0=p0,
            jac=jac_wrapped,
            bounds=(lb, ub),
            method=method,
            parallel=parallel_config,  # This no longer contains executor
            **kwargs
        )

    if not res.success:
        raise RuntimeError("Optimal parameters not found: " + res.message)

    # Extract results
    popt = res.x
    ysize = len(res.fun)
    cost = 2 * res.cost

    # Compute covariance matrix
    warn_cov = False
    
    try:
        _, s, VT = svd(res.jac, full_matrices=False)
        threshold = np.finfo(float).eps * max(res.jac.shape) * s[0]
        s = s[s > threshold]
        VT = VT[:s.size]
        pcov = np.dot(VT.T / s**2, VT)
    except (LinAlgError, ValueError):
        pcov = None

    if pcov is None:
        pcov = np.full((len(popt), len(popt)), np.inf, dtype=float)
        warn_cov = True
    elif not absolute_sigma:
        if ysize > p0.size:
            s_sq = cost / (ysize - p0.size)
            pcov = pcov * s_sq
        else:
            pcov.fill(np.inf)
            warn_cov = True

    if warn_cov:
        warnings.warn('Covariance of the parameters could not be estimated',
                      category=OptimizeWarning)

    # Prepare additional outputs for full_output
    if full_output:
        infodict = dict(nfev=res.nfev, fvec=res.fun)
        if hasattr(res, 'njev') and res.njev is not None:
            infodict['njev'] = res.njev
        if hasattr(res, 'fjac'):
            infodict['fjac'] = res.jac
            
        errmsg = res.message
        ier = res.status
        
        return popt, pcov, infodict, errmsg, ier
    else:
        return popt, pcov