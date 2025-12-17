"""
Numerical SDE Methods - Utility Modules

This package contains core implementations for:
- SDE definitions and analytical solutions
- Numerical schemes (Euler-Maruyama, Milstein, etc.)
- Error metrics and convergence analysis
"""

from .sde_definitions import (
    BrownianMotion,
    GeometricBrownianMotion,
    OrnsteinUhlenbeck,
    NonlinearSDE,
    StiffSDE
)

from .numerical_schemes import (
    EulerMaruyama,
    Milstein,
    SemiImplicitEuler,
    RungeKutta2
)

from .error_metrics import (
    strong_error_ensemble,
    weak_error_moment,
    weak_error_distribution,
    mean_absolute_error_terminal,
    rmse_terminal,
    estimate_convergence_order,
    convergence_study_strong,
    convergence_study_weak,
    path_stability_measure,
    compute_confidence_interval
)

__all__ = [
    # SDE definitions
    'BrownianMotion',
    'GeometricBrownianMotion',
    'OrnsteinUhlenbeck',
    'NonlinearSDE',
    'StiffSDE',
    # Numerical schemes
    'EulerMaruyama',
    'Milstein',
    'SemiImplicitEuler',
    'RungeKutta2',
    # Error metrics
    'strong_error_ensemble',
    'weak_error_moment',
    'weak_error_distribution',
    'mean_absolute_error_terminal',
    'rmse_terminal',
    'estimate_convergence_order',
    'convergence_study_strong',
    'convergence_study_weak',
    'path_stability_measure',
    'compute_confidence_interval',
]
