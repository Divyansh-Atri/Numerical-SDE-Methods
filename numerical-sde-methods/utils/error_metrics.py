"""
Error Metrics and Convergence Analysis

This module provides functions for measuring approximation errors
and estimating convergence orders of numerical schemes for SDEs.

Key Concepts:
    - Strong Error: Pathwise error E[|X_T - X̂_T|]
    - Weak Error: Error in expectations |E[g(X_T)] - E[g(X̂_T)]|
    - Convergence Order: Error ~ O(Δt^p), estimate p from log-log plot
"""

import numpy as np
from typing import Tuple, List, Callable


def strong_error_single_path(X_fine: np.ndarray, X_coarse: np.ndarray, 
                             refinement: int) -> float:
    """
    Compute strong error for a single path.
    
    Compares solution at terminal time T on fine and coarse grids.
    
    Parameters:
        X_fine: Solution on fine grid (length N_fine + 1)
        X_coarse: Solution on coarse grid (length N_coarse + 1)
        refinement: Refinement factor (N_fine = refinement * N_coarse)
        
    Returns:
        |X_T^fine - X_T^coarse|
    """
    # Terminal values
    return np.abs(X_fine[-1] - X_coarse[-1])


def strong_error_ensemble(X_fine: np.ndarray, X_coarse: np.ndarray, 
                         refinement: int) -> float:
    """
    Compute strong error averaged over ensemble.
    
    Strong Error: E[|X_T - X̂_T|]
    
    Parameters:
        X_fine: Fine grid solutions (shape: M × (N_fine + 1))
        X_coarse: Coarse grid solutions (shape: M × (N_coarse + 1))
        refinement: Refinement factor
        
    Returns:
        Mean absolute error at terminal time
    """
    M = X_fine.shape[0]
    errors = np.abs(X_fine[:, -1] - X_coarse[:, -1])
    return np.mean(errors)


def rmse_terminal(X_numerical: np.ndarray, X_exact: np.ndarray) -> float:
    """
    Root Mean Square Error at terminal time.
    
    RMSE = sqrt(E[(X_T - X̂_T)²])
    
    Parameters:
        X_numerical: Numerical solutions (shape: M × (N+1))
        X_exact: Exact solutions (shape: M × (N+1))
        
    Returns:
        RMSE at terminal time
    """
    errors_squared = (X_numerical[:, -1] - X_exact[:, -1])**2
    return np.sqrt(np.mean(errors_squared))


def mean_absolute_error_terminal(X_numerical: np.ndarray, X_exact: np.ndarray) -> float:
    """
    Mean Absolute Error at terminal time.
    
    MAE = E[|X_T - X̂_T|]
    
    This is the empirical strong error when exact solution is known.
    """
    errors = np.abs(X_numerical[:, -1] - X_exact[:, -1])
    return np.mean(errors)


def weak_error_moment(X_numerical: np.ndarray, X_exact: np.ndarray, moment: int = 1) -> float:
    """
    Weak error in moments.
    
    Weak Error = |E[X_T^k] - E[X̂_T^k]|
    
    Parameters:
        X_numerical: Numerical solutions (shape: M × (N+1))
        X_exact: Exact solutions (shape: M × (N+1))
        moment: Which moment to compare (1 = mean, 2 = second moment, etc.)
        
    Returns:
        Absolute difference in k-th moment
    """
    numerical_moment = np.mean(X_numerical[:, -1]**moment)
    exact_moment = np.mean(X_exact[:, -1]**moment)
    return np.abs(numerical_moment - exact_moment)


def weak_error_distribution(X_numerical: np.ndarray, analytical_mean: float, 
                           analytical_var: float) -> Tuple[float, float]:
    """
    Weak error in distribution parameters.
    
    Compares empirical mean and variance against analytical values.
    
    Parameters:
        X_numerical: Numerical solutions (shape: M × (N+1))
        analytical_mean: Theoretical E[X_T]
        analytical_var: Theoretical Var[X_T]
        
    Returns:
        (mean_error, variance_error)
    """
    empirical_mean = np.mean(X_numerical[:, -1])
    empirical_var = np.var(X_numerical[:, -1])
    
    mean_error = np.abs(empirical_mean - analytical_mean)
    var_error = np.abs(empirical_var - analytical_var)
    
    return mean_error, var_error


def estimate_convergence_order(dt_values: np.ndarray, errors: np.ndarray) -> Tuple[float, float]:
    """
    Estimate convergence order from log-log regression.
    
    If error ~ C·dt^p, then log(error) = log(C) + p·log(dt)
    
    We fit: log(error) = intercept + slope·log(dt)
    The slope estimates the convergence order p.
    
    Parameters:
        dt_values: Array of time step sizes
        errors: Corresponding errors
        
    Returns:
        (order, intercept): Estimated convergence order and intercept
    """
    # Remove any zero or negative errors (shouldn't happen, but safeguard)
    valid_idx = (errors > 0) & (dt_values > 0)
    dt_valid = dt_values[valid_idx]
    errors_valid = errors[valid_idx]
    
    if len(errors_valid) < 2:
        return np.nan, np.nan
    
    # Log-log linear regression
    log_dt = np.log(dt_valid)
    log_errors = np.log(errors_valid)
    
    # Fit: log(error) = intercept + order * log(dt)
    coeffs = np.polyfit(log_dt, log_errors, deg=1)
    order = coeffs[0]
    intercept = coeffs[1]
    
    return order, intercept


def convergence_study_strong(scheme, sde, T: float, N_values: List[int], 
                            M: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Conduct strong convergence study by refining time step.
    
    Strategy:
        1. Fix reference solution on very fine grid
        2. For each N in N_values, compute M paths with same Brownian motion
        3. Measure strong error against reference solution
        
    Parameters:
        scheme: Numerical scheme object
        sde: SDE object
        T: Terminal time
        N_values: List of discretization sizes to test
        M: Number of sample paths
        seed: Random seed
        
    Returns:
        (dt_values, strong_errors)
    """
    np.random.seed(seed)
    
    # Reference solution on finest grid
    N_ref = max(N_values) * 4  # Extra fine reference
    dt_ref = T / N_ref
    
    # Generate reference paths
    t_ref, X_ref = scheme.simulate_ensemble(T, N_ref, M, seed=seed)
    
    dt_values = []
    strong_errors = []
    
    for N in N_values:
        dt = T / N
        dt_values.append(dt)
        
        # Simulate on current grid with SAME random numbers
        np.random.seed(seed)
        t, X = scheme.simulate_ensemble(T, N, M, seed=seed)
        
        # Compare at terminal time
        error = mean_absolute_error_terminal(X, X_ref)
        strong_errors.append(error)
    
    return np.array(dt_values), np.array(strong_errors)


def convergence_study_weak(scheme, sde, T: float, N_values: List[int], 
                          M: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Conduct weak convergence study.
    
    Strategy:
        1. For each N, simulate M paths with different random numbers
        2. Compare empirical mean against analytical mean
        
    Note: For weak convergence, we use INDEPENDENT samples for each Δt.
    
    Parameters:
        scheme: Numerical scheme object
        sde: SDE object
        T: Terminal time
        N_values: List of discretization sizes
        M: Number of paths for each N
        
    Returns:
        (dt_values, weak_errors)
    """
    dt_values = []
    weak_errors = []
    
    # Analytical mean at time T
    analytical_mean = sde.analytical_mean(T)
    
    for N in N_values:
        dt = T / N
        dt_values.append(dt)
        
        # Independent simulation for weak convergence
        t, X = scheme.simulate_ensemble(T, N, M)
        
        # Weak error in mean
        empirical_mean = np.mean(X[:, -1])
        error = np.abs(empirical_mean - analytical_mean)
        weak_errors.append(error)
    
    return np.array(dt_values), np.array(weak_errors)


def path_stability_measure(X: np.ndarray) -> float:
    """
    Measure numerical stability of paths.
    
    Checks for:
        - Explosive growth (unbounded paths)
        - NaN/Inf values
        
    Returns:
        Fraction of stable paths (between 0 and 1)
    """
    M = X.shape[0]
    
    # Check for invalid values
    has_nan = np.any(np.isnan(X), axis=1)
    has_inf = np.any(np.isinf(X), axis=1)
    
    # Check for explosive growth (arbitrary threshold)
    max_values = np.max(np.abs(X), axis=1)
    is_explosive = max_values > 1e10
    
    # Count stable paths
    is_unstable = has_nan | has_inf | is_explosive
    num_stable = np.sum(~is_unstable)
    
    return num_stable / M


def variance_reduction_ratio(X_control: np.ndarray, X_test: np.ndarray) -> float:
    """
    Compute variance reduction ratio.
    
    Useful for comparing variance of different estimators.
    
    Ratio = Var[X_test] / Var[X_control]
    
    Parameters:
        X_control: Control/reference solutions (shape: M × (N+1))
        X_test: Test solutions (shape: M × (N+1))
        
    Returns:
        Variance ratio (> 1 means test has higher variance)
    """
    var_control = np.var(X_control[:, -1])
    var_test = np.var(X_test[:, -1])
    
    if var_control == 0:
        return np.inf
    
    return var_test / var_control


def compute_confidence_interval(X: np.ndarray, confidence: float = 0.95) -> Tuple[float, float, float]:
    """
    Compute confidence interval for mean at terminal time.
    
    Assumes normal distribution (valid for large M by CLT).
    
    Parameters:
        X: Solutions (shape: M × (N+1))
        confidence: Confidence level (default 95%)
        
    Returns:
        (mean, lower_bound, upper_bound)
    """
    from scipy import stats
    
    terminal_values = X[:, -1]
    mean = np.mean(terminal_values)
    std_error = np.std(terminal_values, ddof=1) / np.sqrt(len(terminal_values))
    
    # Critical value for normal distribution
    alpha = 1 - confidence
    z_critical = stats.norm.ppf(1 - alpha/2)
    
    margin = z_critical * std_error
    lower = mean - margin
    upper = mean + margin
    
    return mean, lower, upper
