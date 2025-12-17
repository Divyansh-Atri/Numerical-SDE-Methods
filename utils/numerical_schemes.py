"""
Numerical Schemes for SDEs

This module implements from-scratch numerical methods for solving
stochastic differential equations (SDEs).

All schemes are implemented manually without using black-box solvers.

Mathematical Context:
    For SDE: dX_t = a(X_t, t) dt + b(X_t, t) dW_t
    
    We discretize over [0, T] with time step Δt = T/N
    and approximate the solution at discrete times t_n = n·Δt
"""

import numpy as np
from typing import Callable, Tuple
from .sde_definitions import *


class EulerMaruyama:
    """
    Euler-Maruyama Method (Stochastic Euler Method)
    
    Scheme:
        X_{n+1} = X_n + a(X_n, t_n) Δt + b(X_n, t_n) ΔW_n
        where ΔW_n ~ N(0, Δt)
    
    Properties:
        - Strong order: 0.5
        - Weak order: 1.0
        - Simplest explicit scheme for SDEs
        - Directly extends deterministic Euler method
    
    Convergence:
        E[|X_T - X_T^{Δt}|] = O(√Δt)  (strong convergence)
        |E[g(X_T)] - E[g(X_T^{Δt})]| = O(Δt)  (weak convergence)
    """
    
    def __init__(self, sde):
        """
        Parameters:
            sde: SDE object with drift() and diffusion() methods
        """
        self.sde = sde
        self.name = "Euler-Maruyama"
        
    def simulate_path(self, T: float, N: int, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate a single path of the SDE.
        
        Parameters:
            T: Terminal time
            N: Number of time steps
            seed: Random seed for reproducibility
            
        Returns:
            t: Time grid (length N+1)
            X: Solution path (length N+1)
        """
        if seed is not None:
            np.random.seed(seed)
            
        dt = T / N
        t = np.linspace(0, T, N + 1)
        X = np.zeros(N + 1)
        X[0] = self.sde.x0
        
        # Generate all Brownian increments at once
        dW = np.sqrt(dt) * np.random.randn(N)
        
        # Euler-Maruyama iteration
        for n in range(N):
            drift_term = self.sde.drift(X[n], t[n]) * dt
            diffusion_term = self.sde.diffusion(X[n], t[n]) * dW[n]
            X[n + 1] = X[n] + drift_term + diffusion_term
            
        return t, X
    
    def simulate_ensemble(self, T: float, N: int, M: int, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate M independent paths.
        
        Parameters:
            T: Terminal time
            N: Number of time steps per path
            M: Number of paths
            seed: Random seed
            
        Returns:
            t: Time grid (length N+1)
            X: Solution paths (shape: M × (N+1))
        """
        if seed is not None:
            np.random.seed(seed)
            
        dt = T / N
        t = np.linspace(0, T, N + 1)
        X = np.zeros((M, N + 1))
        X[:, 0] = self.sde.x0
        
        # Vectorized simulation
        for n in range(N):
            dW = np.sqrt(dt) * np.random.randn(M)
            drift_term = self.sde.drift(X[:, n], t[n]) * dt
            diffusion_term = self.sde.diffusion(X[:, n], t[n]) * dW
            X[:, n + 1] = X[:, n] + drift_term + diffusion_term
            
        return t, X


class Milstein:
    """
    Milstein Scheme
    
    Scheme:
        X_{n+1} = X_n + a(X_n, t_n) Δt + b(X_n, t_n) ΔW_n 
                  + (1/2) b(X_n, t_n) b'(X_n, t_n) [(ΔW_n)² - Δt]
    
    where b'(x, t) = ∂b/∂x
    
    Properties:
        - Strong order: 1.0
        - Weak order: 1.0
        - Includes additional correction term (Milstein term)
        - Requires derivative of diffusion coefficient
        - More accurate than Euler-Maruyama for strong convergence
    
    Improvement:
        The Milstein term (1/2) b b' [(ΔW)² - Δt] accounts for the
        Itô correction, improving strong convergence from O(√Δt) to O(Δt).
    
    Limitation:
        Only applicable when diffusion derivative b'(x,t) is tractable.
        For systems with multiple Brownian motions, requires Lévy areas.
    """
    
    def __init__(self, sde):
        self.sde = sde
        self.name = "Milstein"
        
    def simulate_path(self, T: float, N: int, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate a single path using Milstein scheme."""
        if seed is not None:
            np.random.seed(seed)
            
        dt = T / N
        t = np.linspace(0, T, N + 1)
        X = np.zeros(N + 1)
        X[0] = self.sde.x0
        
        dW = np.sqrt(dt) * np.random.randn(N)
        
        for n in range(N):
            # Standard Euler-Maruyama terms
            drift_term = self.sde.drift(X[n], t[n]) * dt
            diffusion_term = self.sde.diffusion(X[n], t[n]) * dW[n]
            
            # Milstein correction term: (1/2) b b' [(ΔW)² - Δt]
            b = self.sde.diffusion(X[n], t[n])
            b_prime = self.sde.diffusion_derivative(X[n], t[n])
            milstein_term = 0.5 * b * b_prime * (dW[n]**2 - dt)
            
            X[n + 1] = X[n] + drift_term + diffusion_term + milstein_term
            
        return t, X
    
    def simulate_ensemble(self, T: float, N: int, M: int, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate M independent paths."""
        if seed is not None:
            np.random.seed(seed)
            
        dt = T / N
        t = np.linspace(0, T, N + 1)
        X = np.zeros((M, N + 1))
        X[:, 0] = self.sde.x0
        
        for n in range(N):
            dW = np.sqrt(dt) * np.random.randn(M)
            
            drift_term = self.sde.drift(X[:, n], t[n]) * dt
            diffusion_term = self.sde.diffusion(X[:, n], t[n]) * dW
            
            b = self.sde.diffusion(X[:, n], t[n])
            b_prime = self.sde.diffusion_derivative(X[:, n], t[n])
            milstein_term = 0.5 * b * b_prime * (dW**2 - dt)
            
            X[:, n + 1] = X[:, n] + drift_term + diffusion_term + milstein_term
            
        return t, X


class SemiImplicitEuler:
    """
    Semi-Implicit Euler Method (Backward Euler for Drift)
    
    Scheme:
        X_{n+1} = X_n + a(X_{n+1}, t_{n+1}) Δt + b(X_n, t_n) ΔW_n
    
    For linear drift a(x, t) = α(t) x + β(t):
        X_{n+1} = [X_n + β(t_{n+1}) Δt + b(X_n, t_n) ΔW_n] / [1 - α(t_{n+1}) Δt]
    
    Properties:
        - Implicit in drift, explicit in diffusion
        - Better stability for stiff SDEs
        - Essential when drift has large negative eigenvalues
        - Allows larger time steps than explicit methods
    
    Application:
        Crucial for mean-reverting processes with strong mean reversion
        (large θ in Ornstein-Uhlenbeck or λ in stiff SDEs).
    """
    
    def __init__(self, sde):
        """
        Note: This implementation assumes linear drift of form a(x,t) = α·x + β
        For nonlinear drift, Newton iteration would be required.
        """
        self.sde = sde
        self.name = "Semi-Implicit Euler"
        
    def simulate_path(self, T: float, N: int, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate using semi-implicit scheme.
        
        For Ornstein-Uhlenbeck: a(x,t) = θ(μ - x) = -θx + θμ
        So α = -θ, β = θμ
        
        For Stiff SDE: a(x,t) = -λ(x - μ) = -λx + λμ
        So α = -λ, β = λμ
        """
        if seed is not None:
            np.random.seed(seed)
            
        dt = T / N
        t = np.linspace(0, T, N + 1)
        X = np.zeros(N + 1)
        X[0] = self.sde.x0
        
        dW = np.sqrt(dt) * np.random.randn(N)
        
        # Extract linear drift parameters
        if isinstance(self.sde, OrnsteinUhlenbeck):
            alpha = -self.sde.theta
            beta = self.sde.theta * self.sde.mu
        elif isinstance(self.sde, StiffSDE):
            alpha = -self.sde.lambda_
            beta = self.sde.lambda_ * self.sde.mu
        else:
            raise ValueError("Semi-implicit method requires linear drift (OU or Stiff SDE)")
        
        for n in range(N):
            diffusion_term = self.sde.diffusion(X[n], t[n]) * dW[n]
            # Implicit update: X_{n+1} = (X_n + β·Δt + b·ΔW) / (1 - α·Δt)
            X[n + 1] = (X[n] + beta * dt + diffusion_term) / (1 - alpha * dt)
            
        return t, X
    
    def simulate_ensemble(self, T: float, N: int, M: int, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate M paths."""
        if seed is not None:
            np.random.seed(seed)
            
        dt = T / N
        t = np.linspace(0, T, N + 1)
        X = np.zeros((M, N + 1))
        X[:, 0] = self.sde.x0
        
        if isinstance(self.sde, OrnsteinUhlenbeck):
            alpha = -self.sde.theta
            beta = self.sde.theta * self.sde.mu
        elif isinstance(self.sde, StiffSDE):
            alpha = -self.sde.lambda_
            beta = self.sde.lambda_ * self.sde.mu
        else:
            raise ValueError("Semi-implicit method requires linear drift")
        
        for n in range(N):
            dW = np.sqrt(dt) * np.random.randn(M)
            diffusion_term = self.sde.diffusion(X[:, n], t[n]) * dW
            X[:, n + 1] = (X[:, n] + beta * dt + diffusion_term) / (1 - alpha * dt)
            
        return t, X


class RungeKutta2:
    """
    Stochastic Runge-Kutta Method (Order 2.0 Weak)
    
    A higher-order weak scheme for improved weak convergence.
    
    Scheme (simplified for additive noise):
        K₁ = a(X_n, t_n)
        K₂ = a(X_n + a(X_n, t_n)Δt + b(X_n, t_n)√Δt, t_n + Δt)
        X_{n+1} = X_n + (K₁ + K₂)/2 · Δt + b(X_n, t_n) ΔW_n
    
    Properties:
        - Weak order: 2.0
        - Better for computing expectations/distributions
        - More expensive per step than Euler-Maruyama
    """
    
    def __init__(self, sde):
        self.sde = sde
        self.name = "Stochastic RK2"
        
    def simulate_path(self, T: float, N: int, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate using stochastic RK2 scheme."""
        if seed is not None:
            np.random.seed(seed)
            
        dt = T / N
        sqrt_dt = np.sqrt(dt)
        t = np.linspace(0, T, N + 1)
        X = np.zeros(N + 1)
        X[0] = self.sde.x0
        
        dW = sqrt_dt * np.random.randn(N)
        
        for n in range(N):
            K1 = self.sde.drift(X[n], t[n])
            
            # Predictor step
            X_pred = X[n] + K1 * dt + self.sde.diffusion(X[n], t[n]) * sqrt_dt
            K2 = self.sde.drift(X_pred, t[n] + dt)
            
            # Corrector step
            drift_term = 0.5 * (K1 + K2) * dt
            diffusion_term = self.sde.diffusion(X[n], t[n]) * dW[n]
            X[n + 1] = X[n] + drift_term + diffusion_term
            
        return t, X
    
    def simulate_ensemble(self, T: float, N: int, M: int, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate M paths."""
        if seed is not None:
            np.random.seed(seed)
            
        dt = T / N
        sqrt_dt = np.sqrt(dt)
        t = np.linspace(0, T, N + 1)
        X = np.zeros((M, N + 1))
        X[:, 0] = self.sde.x0
        
        for n in range(N):
            dW = sqrt_dt * np.random.randn(M)
            
            K1 = self.sde.drift(X[:, n], t[n])
            X_pred = X[:, n] + K1 * dt + self.sde.diffusion(X[:, n], t[n]) * sqrt_dt
            K2 = self.sde.drift(X_pred, t[n] + dt)
            
            drift_term = 0.5 * (K1 + K2) * dt
            diffusion_term = self.sde.diffusion(X[:, n], t[n]) * dW
            X[:, n + 1] = X[:, n] + drift_term + diffusion_term
            
        return t, X
