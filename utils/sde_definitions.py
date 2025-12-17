"""
SDE Definitions Module

This module contains analytical solutions and drift/diffusion coefficients
for benchmark stochastic differential equations (SDEs).

Mathematical Background:
    SDEs of the form: dX_t = a(X_t, t) dt + b(X_t, t) dW_t
    where:
        - a(X_t, t) is the drift coefficient
        - b(X_t, t) is the diffusion coefficient
        - W_t is standard Brownian motion
"""

import numpy as np
from typing import Callable, Tuple


class BrownianMotion:
    """
    Standard Brownian Motion (Wiener Process)
    
    SDE: dX_t = dW_t
    Drift: a(X_t, t) = 0
    Diffusion: b(X_t, t) = 1
    
    Analytical Solution: X_t = X_0 + W_t
    """
    
    def __init__(self, x0: float = 0.0):
        self.x0 = x0
        self.name = "Brownian Motion"
        
    def drift(self, x: np.ndarray, t: float) -> np.ndarray:
        """Drift coefficient: a(X_t, t) = 0"""
        return np.zeros_like(x)
    
    def diffusion(self, x: np.ndarray, t: float) -> np.ndarray:
        """Diffusion coefficient: b(X_t, t) = 1"""
        return np.ones_like(x)
    
    def diffusion_derivative(self, x: np.ndarray, t: float) -> np.ndarray:
        """Derivative of diffusion w.r.t. x: ∂b/∂x = 0"""
        return np.zeros_like(x)
    
    def analytical_mean(self, t: float) -> float:
        """E[X_t] = X_0"""
        return self.x0
    
    def analytical_variance(self, t: float) -> float:
        """Var[X_t] = t"""
        return t


class GeometricBrownianMotion:
    """
    Geometric Brownian Motion (GBM)
    
    SDE: dX_t = μ X_t dt + σ X_t dW_t
    Drift: a(X_t, t) = μ X_t
    Diffusion: b(X_t, t) = σ X_t
    
    Analytical Solution: X_t = X_0 exp((μ - σ²/2)t + σ W_t)
    
    This is the fundamental model in financial mathematics (Black-Scholes).
    """
    
    def __init__(self, x0: float = 1.0, mu: float = 0.1, sigma: float = 0.2):
        """
        Parameters:
            x0: Initial value
            mu: Drift parameter (expected return in finance)
            sigma: Volatility parameter
        """
        self.x0 = x0
        self.mu = mu
        self.sigma = sigma
        self.name = f"Geometric Brownian Motion (μ={mu}, σ={sigma})"
        
    def drift(self, x: np.ndarray, t: float) -> np.ndarray:
        """Drift coefficient: a(X_t, t) = μ X_t"""
        return self.mu * x
    
    def diffusion(self, x: np.ndarray, t: float) -> np.ndarray:
        """Diffusion coefficient: b(X_t, t) = σ X_t"""
        return self.sigma * x
    
    def diffusion_derivative(self, x: np.ndarray, t: float) -> np.ndarray:
        """Derivative of diffusion w.r.t. x: ∂b/∂x = σ"""
        return self.sigma * np.ones_like(x)
    
    def analytical_solution(self, t: float, w_t: np.ndarray) -> np.ndarray:
        """
        Exact solution: X_t = X_0 exp((μ - σ²/2)t + σ W_t)
        
        Parameters:
            t: Time
            w_t: Brownian motion values at time t
            
        Returns:
            Exact solution values
        """
        return self.x0 * np.exp((self.mu - 0.5 * self.sigma**2) * t + self.sigma * w_t)
    
    def analytical_mean(self, t: float) -> float:
        """E[X_t] = X_0 exp(μ t)"""
        return self.x0 * np.exp(self.mu * t)
    
    def analytical_variance(self, t: float) -> float:
        """Var[X_t] = X_0² exp(2μt) (exp(σ²t) - 1)"""
        return self.x0**2 * np.exp(2 * self.mu * t) * (np.exp(self.sigma**2 * t) - 1)


class OrnsteinUhlenbeck:
    """
    Ornstein-Uhlenbeck Process (Mean-Reverting Process)
    
    SDE: dX_t = θ(μ - X_t) dt + σ dW_t
    Drift: a(X_t, t) = θ(μ - X_t)
    Diffusion: b(X_t, t) = σ
    
    Parameters:
        θ > 0: Rate of mean reversion
        μ: Long-term mean
        σ > 0: Volatility
    
    Analytical Solution:
        X_t = X_0 e^(-θt) + μ(1 - e^(-θt)) + σ ∫_0^t e^(-θ(t-s)) dW_s
    
    Applications: Interest rates, commodity prices, temperature models
    """
    
    def __init__(self, x0: float = 0.0, theta: float = 1.0, mu: float = 0.0, sigma: float = 0.5):
        """
        Parameters:
            x0: Initial value
            theta: Mean reversion rate
            mu: Long-term mean
            sigma: Volatility
        """
        self.x0 = x0
        self.theta = theta
        self.mu = mu
        self.sigma = sigma
        self.name = f"Ornstein-Uhlenbeck (θ={theta}, μ={mu}, σ={sigma})"
        
    def drift(self, x: np.ndarray, t: float) -> np.ndarray:
        """Drift coefficient: a(X_t, t) = θ(μ - X_t)"""
        return self.theta * (self.mu - x)
    
    def diffusion(self, x: np.ndarray, t: float) -> np.ndarray:
        """Diffusion coefficient: b(X_t, t) = σ"""
        return self.sigma * np.ones_like(x)
    
    def diffusion_derivative(self, x: np.ndarray, t: float) -> np.ndarray:
        """Derivative of diffusion w.r.t. x: ∂b/∂x = 0"""
        return np.zeros_like(x)
    
    def analytical_mean(self, t: float) -> float:
        """E[X_t] = X_0 e^(-θt) + μ(1 - e^(-θt))"""
        return self.x0 * np.exp(-self.theta * t) + self.mu * (1 - np.exp(-self.theta * t))
    
    def analytical_variance(self, t: float) -> float:
        """Var[X_t] = (σ²/2θ)(1 - e^(-2θt))"""
        return (self.sigma**2 / (2 * self.theta)) * (1 - np.exp(-2 * self.theta * t))
    
    def analytical_covariance(self, s: float, t: float) -> float:
        """
        Covariance: Cov[X_s, X_t] for s ≤ t
        = (σ²/2θ) e^(-θ(s+t)) (e^(2θ min(s,t)) - 1)
        """
        min_st = min(s, t)
        return (self.sigma**2 / (2 * self.theta)) * np.exp(-self.theta * (s + t)) * \
               (np.exp(2 * self.theta * min_st) - 1)


class NonlinearSDE:
    """
    Nonlinear SDE with Cubic Drift
    
    SDE: dX_t = -X_t³ dt + σ dW_t
    Drift: a(X_t, t) = -X_t³
    Diffusion: b(X_t, t) = σ
    
    This SDE exhibits:
    - Strong nonlinearity in drift
    - Potential for numerical instability
    - No closed-form analytical solution
    
    Useful for testing numerical stability of schemes.
    """
    
    def __init__(self, x0: float = 1.0, sigma: float = 0.5):
        self.x0 = x0
        self.sigma = sigma
        self.name = f"Nonlinear SDE (cubic drift, σ={sigma})"
        
    def drift(self, x: np.ndarray, t: float) -> np.ndarray:
        """Drift coefficient: a(X_t, t) = -X_t³"""
        return -x**3
    
    def diffusion(self, x: np.ndarray, t: float) -> np.ndarray:
        """Diffusion coefficient: b(X_t, t) = σ"""
        return self.sigma * np.ones_like(x)
    
    def diffusion_derivative(self, x: np.ndarray, t: float) -> np.ndarray:
        """Derivative of diffusion w.r.t. x: ∂b/∂x = 0"""
        return np.zeros_like(x)


class StiffSDE:
    """
    Stiff SDE with Large Negative Drift
    
    SDE: dX_t = -λ(X_t - μ) dt + σ dW_t
    Drift: a(X_t, t) = -λ(X_t - μ)
    Diffusion: b(X_t, t) = σ
    
    For large λ >> 1, this becomes stiff and requires:
    - Small time steps for explicit methods
    - Semi-implicit methods for stability
    
    Similar to Ornstein-Uhlenbeck but with extreme stiffness.
    """
    
    def __init__(self, x0: float = 10.0, lambda_: float = 50.0, mu: float = 0.0, sigma: float = 0.5):
        """
        Parameters:
            x0: Initial value
            lambda_: Stiffness parameter (large => stiff)
            mu: Equilibrium point
            sigma: Volatility
        """
        self.x0 = x0
        self.lambda_ = lambda_
        self.mu = mu
        self.sigma = sigma
        self.name = f"Stiff SDE (λ={lambda_}, μ={mu}, σ={sigma})"
        
    def drift(self, x: np.ndarray, t: float) -> np.ndarray:
        """Drift coefficient: a(X_t, t) = -λ(X_t - μ)"""
        return -self.lambda_ * (x - self.mu)
    
    def diffusion(self, x: np.ndarray, t: float) -> np.ndarray:
        """Diffusion coefficient: b(X_t, t) = σ"""
        return self.sigma * np.ones_like(x)
    
    def diffusion_derivative(self, x: np.ndarray, t: float) -> np.ndarray:
        """Derivative of diffusion w.r.t. x: ∂b/∂x = 0"""
        return np.zeros_like(x)
    
    def analytical_mean(self, t: float) -> float:
        """E[X_t] = X_0 e^(-λt) + μ(1 - e^(-λt))"""
        return self.x0 * np.exp(-self.lambda_ * t) + self.mu * (1 - np.exp(-self.lambda_ * t))
    
    def analytical_variance(self, t: float) -> float:
        """Var[X_t] = (σ²/2λ)(1 - e^(-2λt))"""
        return (self.sigma**2 / (2 * self.lambda_)) * (1 - np.exp(-2 * self.lambda_ * t))
