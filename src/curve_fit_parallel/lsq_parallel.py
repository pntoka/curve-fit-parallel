import numpy as np
import concurrent.futures
import functools
import itertools
from scipy.optimize import least_squares
from scipy.optimize._numdiff import _compute_absolute_step
from typing import Callable, Any, Union, Optional, Tuple, Dict
from numpy.typing import ArrayLike
import cloudpickle
from scipy.linalg import solve_triangular


# Global variables for shared data
_shared_xdata = None
_shared_ydata = None
_shared_transform = None
_shared_func = None

def _init_worker_shared_memory(xdata_shape, xdata_buffer, ydata_shape, ydata_buffer, 
                               transform_data, func_bytes):
    """Initialize worker process with shared data."""
    global _shared_xdata, _shared_ydata, _shared_transform, _shared_func
    
    # Reconstruct arrays from shared memory
    _shared_xdata = np.frombuffer(xdata_buffer, dtype=np.float64).reshape(xdata_shape)
    _shared_ydata = np.frombuffer(ydata_buffer, dtype=np.float64).reshape(ydata_shape)
    _shared_transform = transform_data
    _shared_func = cloudpickle.loads(func_bytes)

def _evaluate_residual_shared(params):
    """Evaluate residual using shared data."""
    global _shared_xdata, _shared_ydata, _shared_transform, _shared_func
    
    try:
        residuals = _shared_func(_shared_xdata, *params) - _shared_ydata
        
        if _shared_transform is None:
            return residuals
        elif _shared_transform.ndim == 1:
            return _shared_transform * residuals
        else:
            return solve_triangular(_shared_transform, residuals, lower=True)
    except Exception as e:
        # Return large residuals if function fails
        return np.ones_like(_shared_ydata) * 1e6


class EvalParallelLeastSquares:
    def __init__(
        self,
        fun: Callable,
        jac: Optional[Callable] = None,
        args: Tuple[Any, ...] = (),
        eps: Optional[float] = None,
        executor=None,
        forward: bool = True,
        verbose: bool = False,
        x0: Optional[ArrayLike] = None,
        use_shared_memory: bool = False,
        shared_wrapper=None,
    ):
        self.fun_in = fun
        self.jac_in = jac
        self.forward = forward
        self.verbose = verbose
        self.args = args if isinstance(args, tuple) else (args,)
        self.executor = executor
        self.use_shared_memory = use_shared_memory
        self.shared_wrapper = shared_wrapper
        
        # Pre-calculate step sizes once
        if eps is None and x0 is not None:
            x0 = np.atleast_1d(x0)
            if forward:
                self.eps = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x0))
            else:
                self.eps = np.cbrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x0))
        else:
            self.eps = eps if eps is not None else 1e-8
        
        # Cache for avoiding redundant computations
        self.x_val = None
        self.fun_val = None
        self.jac_val = None
        self.np_precision = np.finfo(float).eps

    @staticmethod
    def _eval_residual_args(
        args: Tuple[Any, ...],
        eps_at: int, 
        fun: Callable, 
        x: ArrayLike, 
        eps: Union[float, ArrayLike]
    ):
        """Evaluate residual at perturbed point for Jacobian computation."""
        if eps_at == 0:
            x_ = x
        elif eps_at <= len(x):
            x_ = x.copy()
            step = eps[eps_at - 1] if hasattr(eps, '__len__') else eps
            x_[eps_at - 1] += step
        else:
            x_ = x.copy()
            step = eps[eps_at - 1 - len(x)] if hasattr(eps, '__len__') else eps
            x_[eps_at - 1 - len(x)] -= step
        return fun(x_, *args)

    @staticmethod
    def _eval_residual(eps_at: int, fun: Callable, x: ArrayLike, eps: Union[float, ArrayLike]):
        """Evaluate residual without additional args."""
        if eps_at == 0:
            x_ = x
        elif eps_at <= len(x):
            x_ = x.copy()
            step = eps[eps_at - 1] if hasattr(eps, '__len__') else eps
            x_[eps_at - 1] += step
        else:
            x_ = x.copy()
            step = eps[eps_at - 1 - len(x)] if hasattr(eps, '__len__') else eps
            x_[eps_at - 1 - len(x)] -= step
        return fun(x_)

    @staticmethod
    def _eval_residual_shared_memory(eps_at: int, x: ArrayLike, eps: Union[float, ArrayLike]):
        """Evaluate residual using shared memory function."""
        if eps_at == 0:
            x_ = x
        elif eps_at <= len(x):
            x_ = x.copy()
            step = eps[eps_at - 1] if hasattr(eps, '__len__') else eps
            x_[eps_at - 1] += step
        else:
            x_ = x.copy()
            step = eps[eps_at - 1 - len(x)] if hasattr(eps, '__len__') else eps
            x_[eps_at - 1 - len(x)] -= step
        return _evaluate_residual_shared(x_)

    def eval_parallel(self, x: ArrayLike):
        """Compute residuals and Jacobian in parallel."""
        x = np.array(x)
        
        current_eps = self.eps
        
        if (self.x_val is not None and 
            np.allclose(self.x_val, x, atol=self.np_precision * 2)):
            if self.verbose:
                print("Reusing cached computation")
            return
            
        self.x_val = x.copy()
        n = len(x)
        
        if self.jac_in is None:
            if self.forward:
                eps_at = range(n + 1)
            else:
                eps_at = range(2 * n + 1)

            if self.use_shared_memory and self.shared_wrapper is not None:
                # Use shared memory evaluation
                eval_func = self._eval_residual_shared_memory
                results = self.executor.map(
                    eval_func,
                    eps_at,
                    itertools.repeat(x),
                    itertools.repeat(current_eps),
                )
            elif len(self.args) > 0:
                eval_func = functools.partial(
                    self._eval_residual_args, self.args
                )
                results = self.executor.map(
                    eval_func,
                    eps_at,
                    itertools.repeat(self.fun_in),
                    itertools.repeat(x),
                    itertools.repeat(current_eps),
                )
            else:
                eval_func = self._eval_residual
                results = self.executor.map(
                    eval_func,
                    eps_at,
                    itertools.repeat(self.fun_in),
                    itertools.repeat(x),
                    itertools.repeat(current_eps),
                )
            
            results = list(results)
            
            self.fun_val = np.array(results[0])
            m = len(self.fun_val)
            
            if self.forward:
                self.jac_val = np.zeros((m, n))
                for j in range(n):
                    residual_perturbed = np.array(results[j + 1])
                    step = current_eps[j] if hasattr(current_eps, '__len__') else current_eps
                    self.jac_val[:, j] = (residual_perturbed - self.fun_val) / step
            else:
                self.jac_val = np.zeros((m, n))
                for j in range(n):
                    residual_forward = np.array(results[j + 1])
                    residual_backward = np.array(results[j + 1 + n])
                    step = current_eps[j] if hasattr(current_eps, '__len__') else current_eps
                    self.jac_val[:, j] = (residual_forward - residual_backward) / (2 * step)
        else:
            if len(self.args) > 0:
                fun_result = self.fun_in(x, *self.args)
                jac_result = self.jac_in(x, *self.args)
            else:
                fun_result = self.fun_in(x)
                jac_result = self.jac_in(x)
                
            self.fun_val = np.array(fun_result)
            self.jac_val = np.array(jac_result)

    def fun(self, x: ArrayLike):
        """Get residual vector at x."""
        self.eval_parallel(x)
        if self.verbose:
            print(f"residuals({x}) = {self.fun_val}")
        return self.fun_val

    def jac(self, x: ArrayLike):
        """Get Jacobian matrix at x."""
        self.eval_parallel(x)
        if self.verbose:
            print(f"jacobian({x}) shape = {self.jac_val.shape}")
        return self.jac_val


def least_squares_parallel(
    fun: Callable,
    x0: ArrayLike,
    jac: Union[str, Callable, None] = '2-point',
    bounds=(-np.inf, np.inf),
    method: str = 'trf',
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    gtol: float = 1e-8,
    x_scale=1.0,
    loss: str = 'linear',
    f_scale: float = 1.0,
    diff_step: Optional[float] = None,
    tr_solver: Optional[str] = None,
    tr_options: Optional[Dict] = None,
    jac_sparsity=None,
    max_nfev: Optional[int] = None,
    verbose: int = 0,
    args: Tuple = (),
    kwargs: Optional[Dict] = None,
    parallel: Optional[Dict] = None,
):
    """Parallel version of scipy.optimize.least_squares with shared memory support."""
    
    parallel_config = {
        "max_workers": None,
        "executor": None,  # Always None - we'll create our own
        "forward": True,
        "verbose": False,
        "use_shared_memory": False,
        "shared_wrapper": None,
    }
    if parallel is not None:
        parallel_config.update(parallel)
    
    # Remove executor from config to avoid any pickle issues
    parallel_config.pop('executor', None)
    
    if jac in ['2-point', '3-point'] or jac is None:
        # Always create a new executor
        if parallel_config["use_shared_memory"] and parallel_config["shared_wrapper"]:
            # Create executor with shared memory initialization
            shared_wrapper = parallel_config["shared_wrapper"]
            executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=parallel_config["max_workers"],
                initializer=_init_worker_shared_memory,
                initargs=shared_wrapper.get_init_args()
            )
        else:
            executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=parallel_config["max_workers"]
            )
            
        forward = (jac == '2-point' or jac is None) if jac != '3-point' else False
        if parallel_config.get("forward") is not None:
            forward = parallel_config["forward"]
            
        eps = diff_step
        
        try:
            eval_parallel = EvalParallelLeastSquares(
                fun=fun,
                jac=None,
                args=args,
                eps=eps,
                executor=executor,
                forward=forward,
                verbose=parallel_config["verbose"],
                x0=x0,
                use_shared_memory=parallel_config["use_shared_memory"],
                shared_wrapper=parallel_config["shared_wrapper"],
            )
            
            result = least_squares(
                fun=eval_parallel.fun,
                x0=x0,
                jac=eval_parallel.jac,
                bounds=bounds,
                method=method,
                ftol=ftol,
                xtol=xtol,
                gtol=gtol,
                x_scale=x_scale,
                loss=loss,
                f_scale=f_scale,
                diff_step=None,
                tr_solver=tr_solver,
                tr_options=tr_options or {},
                jac_sparsity=jac_sparsity,
                max_nfev=max_nfev,
                verbose=verbose,
                args=(),
                kwargs=kwargs or {},
            )
        finally:
            executor.shutdown(wait=True)
    else:
        result = least_squares(
            fun=fun, x0=x0, jac=jac, bounds=bounds, method=method,
            ftol=ftol, xtol=xtol, gtol=gtol, x_scale=x_scale,
            loss=loss, f_scale=f_scale, diff_step=diff_step,
            tr_solver=tr_solver, tr_options=tr_options or {},
            jac_sparsity=jac_sparsity, max_nfev=max_nfev,
            verbose=verbose, args=args, kwargs=kwargs or {}
        )
    
    return result