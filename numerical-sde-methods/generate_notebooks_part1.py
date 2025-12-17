#!/usr/bin/env python3
"""
Generate all Jupyter notebooks for the SDE numerical methods project.

This script creates properly formatted .ipynb files with all content.
"""

import json
import os


def create_notebook(cells):
    """Create a Jupyter notebook structure."""
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }


def markdown_cell(content):
    """Create a markdown cell."""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": content.split('\n')
    }


def code_cell(content):
    """Create a code cell."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": content.split('\n')
    }


def create_notebook_01():
    """Create 01_brownian_motion.ipynb"""
    cells = [
        markdown_cell("""# Notebook 1: Brownian Motion — Foundation of Stochastic Calculus

## Overview

This notebook explores **Brownian motion** (Wiener process), the fundamental building block of stochastic differential equations.

###Mathematical Definition

A stochastic process $W_t$ is called standard Brownian motion if:

1. $W_0 = 0$ (starts at zero)
2. **Independent increments**: $W_t - W_s$ is independent of $\\mathcal{F}_s$ for $t > s$
3. **Stationary increments**: $W_t - W_s \\sim \\mathcal{N}(0, t-s)$ (i.e., normally distributed)
4. **Continuous paths**: $t \\mapsto W_t$ is continuous almost surely

### Key Properties

- **Mean**: $\\mathbb{E}[W_t] = 0$
- **Variance**: $\\text{Var}[W_t] = t$
- **Covariance**: $\\text{Cov}[W_s, W_t] = \\min(s,t)$
- **Quadratic variation**: $[W]_t = t$ (not differentiable!)

### Objectives

1. Simulate Brownian motion paths
2. Verify statistical properties (mean, variance, normality)
3. Visualize quadratic variation
4. Demonstrate path roughness (nowhere differentiable)"""),
        
        code_cell("""# Imports and setup
import sys
import os
sys.path.append('..')

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Create plots directory
os.makedirs('../plots', exist_ok=True)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
np.random.seed(42)

print("Setup complete!")"""),
        
        markdown_cell("""## 1. Simulating Brownian Motion

Brownian motion over $[0, T]$ can be constructed via:

$$W_t = W_0 + \\sum_{i=1}^{n} \\Delta W_i$$

where $\\Delta W_i \\sim \\mathcal{N}(0, \\Delta t)$ are independent increments."""),
        
        code_cell("""def simulate_brownian_motion(T, N, num_paths=1, seed=None):
    \"\"\"
    Simulate Brownian motion paths.
    
    Parameters:
        T: Terminal time
        N: Number of time steps
        num_paths: Number of paths to simulate
        seed: Random seed for reproducibility
        
    Returns:
        t: Time grid (N+1 points)
        W: Brownian paths (num_paths × (N+1))
    \"\"\"
    if seed is not None:
        np.random.seed(seed)
    
    dt = T / N
    t = np.linspace(0, T, N+1)
    
    # Generate increments: ΔW ~ N(0, √Δt)
    dW = np.sqrt(dt) * np.random.randn(num_paths, N)
    
    # Cumulative sum to get Brownian paths (starting at 0)
    W = np.zeros((num_paths, N+1))
    W[:, 1:] = np.cumsum(dW, axis=1)
    
    return t, W


# Simulate 5 sample paths
T = 1.0
N = 1000
t, W = simulate_brownian_motion(T, N, num_paths=5, seed=42)

# Visualize
fig, ax = plt.subplots(figsize=(12, 6))
for i in range(5):
    ax.plot(t, W[i], alpha=0.7, label=f'Path {i+1}')

ax.set_xlabel('Time t', fontsize=12)
ax.set_ylabel('$W_t$', fontsize=12)
ax.set_title('Sample Paths of Brownian Motion', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('../plots/01_brownian_paths.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Simulated {len(W)} paths over [0, {T}] with {N} steps")"""),
        
        markdown_cell("""## 2. Statistical Properties Verification

### Property 1: Mean is Zero

For any $t$, we should have $\\mathbb{E}[W_t] = 0$."""),
        
code_cell("""# Simulate large ensemble to verify mean
M = 10000  # Number of paths
t, W_ensemble = simulate_brownian_motion(T, N, num_paths=M, seed=123)

# Compute empirical mean at each time point
mean_path = np.mean(W_ensemble, axis=0)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(t, mean_path, 'r-', linewidth=2, label='Empirical Mean')
ax.axhline(0, color='k', linestyle='--', alpha=0.5, label='Theoretical Mean (0)')
ax.fill_between(t, -0.02, 0.02, alpha=0.2, color='gray', label='±0.02 band')
ax.set_xlabel('Time t', fontsize=12)
ax.set_ylabel('$\\mathbb{E}[W_t]$', fontsize=12)
ax.set_title(f'Mean of Brownian Motion (M={M} paths)', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('../plots/01_brownian_mean.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Mean at T={T}: {mean_path[-1]:.6f} (expected: 0)")
print(f"Standard error: {1/np.sqrt(M):.6f}")"""),
        
        markdown_cell("""### Property 2: Variance Grows Linearly

Variance should satisfy: $\\text{Var}[W_t] = t$"""),
        
        code_cell("""# Compute empirical variance at each time point
var_path = np.var(W_ensemble, axis=0)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(t, var_path, 'b-', linewidth=2, label='Empirical Variance')
ax.plot(t, t, 'r--', linewidth=2, label='Theoretical Variance (t)')
ax.set_xlabel('Time t', fontsize=12)
ax.set_ylabel('$\\text{Var}[W_t]$', fontsize=12)
ax.set_title(f'Variance of Brownian Motion (M={M} paths)', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('../plots/01_brownian_variance.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Variance at T={T}: {var_path[-1]:.6f} (expected: {T})")
print(f"Relative error: {abs(var_path[-1] - T)/T * 100:.2f}%")"""),
        
        markdown_cell("""### Property 3: Normal Distribution

At any fixed time $t$, the distribution of $W_t$ should be $\\mathcal{N}(0, t)$."""),
        
        code_cell("""# Test normality at T=1.0
W_T = W_ensemble[:, -1]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram with theoretical density
ax = axes[0]
ax.hist(W_T, bins=50, density=True, alpha=0.7, color='skyblue', edgecolor='black', label='Empirical')
x = np.linspace(W_T.min(), W_T.max(), 200)
theoretical_pdf = stats.norm.pdf(x, loc=0, scale=np.sqrt(T))
ax.plot(x, theoretical_pdf, 'r-', linewidth=2, label=f'$\\mathcal{{N}}(0, {T})$')
ax.set_xlabel('$W_T$', fontsize=12)
ax.set_ylabel('Probability Density', fontsize=12)
ax.set_title('Distribution at Terminal Time', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# Q-Q plot
ax = axes[1]
stats.probplot(W_T, dist="norm", plot=ax)
ax.set_title('Q-Q Plot (Normality Check)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../plots/01_brownian_normality.png', dpi=300, bbox_inches='tight')
plt.show()

# Kolmogorov-Smirnov test
ks_stat, p_value = stats.kstest(W_T, lambda x: stats.norm.cdf(x, 0, np.sqrt(T)))
print(f"Kolmogorov-Smirnov test:")
print(f"  KS statistic: {ks_stat:.6f}")
print(f"  p-value: {p_value:.4f}")
print(f"  Result: {'Accept normality' if p_value > 0.05 else 'Reject normality'} (α=0.05)")"""),
        
        markdown_cell("""## 3. Quadratic Variation

A key property of Brownian motion is its **quadratic variation**:

$$[W]_t = \\lim_{\\|\\Pi\\| \\to 0} \\sum_{i=1}^{n} (W_{t_i} - W_{t_{i-1}})^2 = t$$

This is in stark contrast to differentiable functions, which have zero quadratic variation.

**Implication**: Brownian paths are continuous but nowhere differentiable."""),
        
        code_cell("""def compute_quadratic_variation(t, W):
    \"\"\"
    Compute realized quadratic variation: sum of squared increments.
    
    Returns:
        Cumulative quadratic variation at each time point
    \"\"\"
    dW = np.diff(W)
    qv = np.cumsum(dW**2)
    return np.concatenate([[0], qv])


# Simulate and compute QV
t, W = simulate_brownian_motion(T=1.0, N=1000, num_paths=1, seed=42)
qv = compute_quadratic_variation(t, W[0])

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(t, qv, 'b-', linewidth=2, label='Realized Quadratic Variation')
ax.plot(t, t, 'r--', linewidth=2, label='Theoretical QV (t)')
ax.set_xlabel('Time t', fontsize=12)
ax.set_ylabel('[W]_t', fontsize=12)
ax.set_title('Quadratic Variation of Brownian Motion', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('../plots/01_quadratic_variation.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Quadratic variation at T={T}: {qv[-1]:.6f} (expected: {T})")"""),
        
        markdown_cell("""## 4. Path Roughness: Non-differentiability

Brownian motion is continuous everywhere but differentiable nowhere. We can visualize this by zooming into a small interval."""),
        
        code_cell("""# Zoom into progressively smaller intervals
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

zoom_intervals = [
    (0.0, 1.0, 1000),
    (0.4, 0.6, 1000),
    (0.49, 0.51, 1000),
    (0.499, 0.501, 2000)
]

for idx, (t_start, t_end, N_zoom) in enumerate(zoom_intervals):
    ax = axes[idx // 2, idx % 2]
    
    T_zoom = t_end - t_start
    t_zoom, W_zoom = simulate_brownian_motion(T_zoom, N_zoom, num_paths=1, seed=42+idx)
    t_zoom += t_start  # Shift to correct interval
    
    ax.plot(t_zoom, W_zoom[0], 'b-', linewidth=1.5)
    ax.set_xlabel('Time t', fontsize=10)
    ax.set_ylabel('$W_t$', fontsize=10)
    ax.set_title(f'Interval [{t_start}, {t_end}]', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)

plt.suptitle('Path Roughness: Zooming Into Brownian Motion', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../plots/01_path_roughness.png', dpi=300, bbox_inches='tight')
plt.show()

print("Notice: No matter how much we zoom, the path remains irregular!")
print("This demonstrates the nowhere-differentiable nature of Brownian motion.")"""),
        
        markdown_cell("""## Summary

### What We Learned

1. **Construction**: Brownian motion is built from independent Gaussian increments
2. **Mean**: $\\mathbb{E}[W_t] = 0$ (verified empirically)
3. **Variance**: $\\text{Var}[W_t] = t$ (linear growth verified)
4. **Normality**: $W_t \\sim \\mathcal{N}(0, t)$ (confirmed via K-S test and Q-Q plot)
5. **Quadratic Variation**: $[W]_t = t$ (fundamental non-differentiability indicator)
6. **Path Properties**: Continuous but nowhere differentiable

### Why This Matters for SDEs

- Brownian motion is the "noise term" $dW_t$ in SDEs
- Quadratic variation $[W]_t = t$ leads to Itô's lemma and stochastic calculus
- Non-differentiability necessitates special numerical methods (can't use standard ODE solvers)

### Next Steps

In the next notebook, we will implement the **Euler-Maruyama method**, the fundamental numerical scheme for approximating SDEs driven by Brownian motion."""),
    ]
    
    return create_notebook(cells)


def create_notebook_02():
    """Create 02_euler_maruyama.ipynb"""
    cells = [
        markdown_cell("""# Notebook 2: Euler-Maruyama Method

## Overview

The **Euler-Maruyama (EM) method** is the most fundamental numerical scheme for stochastic differential equations (SDEs). It is the stochastic analog of the classical Euler method for ODEs.

### SDE Formulation

Consider the SDE:

$$dX_t = a(X_t, t) \\, dt + b(X_t, t) \\, dW_t$$

where:
- $a(X_t, t)$ is the drift coefficient (deterministic component)
- $b(X_t, t)$ is the diffusion coefficient (stochastic component)
- $W_t$ is standard Brownian motion

### Euler-Maruyama Discretization

Discretize time: $t_n = n \\Delta t$ for $n = 0, 1, \\ldots, N$ where $\\Delta t = T/N$.

The EM scheme is:

$$X_{n+1} = X_n + a(X_n, t_n) \\Delta t + b(X_n, t_n) \\Delta W_n$$

where $\\Delta W_n = W_{t_{n+1}} - W_{t_n} \\sim \\mathcal{N}(0, \\Delta t)$.

### Convergence Properties

- **Strong order**: 0.5 → $\\mathbb{E}[|X_T - X_T^{\\Delta t}|] = \\mathcal{O}(\\sqrt{\\Delta t})$
- **Weak order**: 1.0 → $|\\mathbb{E}[g(X_T)] - \\mathbb{E}[g(X_T^{\\Delta t})]| = \\mathcal{O}(\\Delta t)$

### Objectives

1. Implement Euler-Maruyama from scratch
2. Apply to Geometric Brownian Motion (GBM)
3. Compare numerical solution with analytical solution
4. Visualize convergence behavior"""),
        
        code_cell("""# Setup
import sys
import os
sys.path.append('..')

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from utils import GeometricBrownianMotion, EulerMaruyama

os.makedirs('../plots', exist_ok=True)
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
np.random.seed(42)

print("Euler-Maruyama notebook ready!")"""),
        
        markdown_cell("""## 1. Geometric Brownian Motion (GBM)

GBM is the fundamental model in quantitative finance (Black-Scholes model for stock prices).

### SDE:
$$dX_t = \\mu X_t \\, dt + \\sigma X_t \\, dW_t$$

where:
- $\\mu$ is the drift (expected return)
- $\\sigma$ is the volatility
- $X_0$ is the initial value

### Analytical Solution:
$$X_t = X_0 \\exp\\left(\\left(\\mu - \\frac{\\sigma^2}{2}\\right)t + \\sigma W_t\\right)$$

This is a rare case where we have a closed-form solution, making it perfect for validation!"""),
        
        code_cell("""# Define GBM
X0 = 100.0    # Initial stock price
mu = 0.05     # Drift (5% annual return)
sigma = 0.2   # Volatility (20% vol)

gbm = GeometricBrownianMotion(x0=X0, mu=mu, sigma=sigma)

print(f"GBM Parameters:")
print(f"  X_0 = {X0}")
print(f"  μ = {mu} (drift)")
print(f"  σ = {sigma} (volatility)")
print(f"\\nDrift function: a(x,t) = μ·x = {mu}·x")
print(f"Diffusion function: b(x,t) = σ·x = {sigma}·x")"""),
        
        markdown_cell("""## 2. Single Path Simulation

Let's simulate one path using Euler-Maruyama and compare with the analytical solution."""),
        
        code_cell("""# Simulation parameters
T = 1.0
N = 1000
dt = T / N

# Euler-Maruyama scheme
em = EulerMaruyama(gbm)
t, X_em = em.simulate_path(T, N, seed=42)

# Analytical solution on same Brownian path
np.random.seed(42)
dW = np.sqrt(dt) * np.random.randn(N)
W = np.concatenate([[0], np.cumsum(dW)])
X_exact = gbm.analytical_solution(t, W)

# Plot comparison
fig, axes = plt.subplots(2, 1, figsize=(12, 10))

# Path comparison
ax = axes[0]
ax.plot(t, X_exact, 'r-', linewidth=2, label='Analytical Solution', alpha=0.8)
ax.plot(t, X_em, 'b--', linewidth=1.5, label='Euler-Maruyama', alpha=0.8)
ax.set_xlabel('Time t', fontsize=12)
ax.set_ylabel('$X_t$', fontsize=12)
ax.set_title('GBM: Euler-Maruyama vs Analytical Solution', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Error over time
ax = axes[1]
error = np.abs(X_em - X_exact)
ax.plot(t, error, 'g-', linewidth=2)
ax.set_xlabel('Time t', fontsize=12)
ax.set_ylabel('Absolute Error |X - X̂|', fontsize=12)
ax.set_title('Pointwise Error', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../plots/02_em_single_path.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Terminal value (Analytical): {X_exact[-1]:.4f}")
print(f"Terminal value (EM): {X_em[-1]:.4f}")
print(f"Absolute error: {np.abs(X_em[-1] - X_exact[-1]):.4f}")
print(f"Max error over path: {error.max():.4f}")"""),
        
        markdown_cell("""## 3. Ensemble Simulation

To properly assess the method, we need to simulate many paths and measure statistical errors."""),
        
        code_cell("""# Simulate ensemble
M = 5000  # Number of paths
t, X_em_ensemble = em.simulate_ensemble(T, N, M, seed=123)

# Compute analytical solutions
np.random.seed(123)
W_ensemble = np.zeros((M, N+1))
for i in range(M):
    dW = np.sqrt(dt) * np.random.randn(N)
    W_ensemble[i, 1:] = np.cumsum(dW)

X_exact_ensemble = np.zeros((M, N+1))
for i in range(M):
    X_exact_ensemble[i] = gbm.analytical_solution(t, W_ensemble[i])

print(f"Simulated {M} paths with {N} time steps")

# Visualize sample paths
fig, ax = plt.subplots(figsize=(12, 6))

# Plot sample of EM paths
num_sample = 100
for i in range(num_sample):
    ax.plot(t, X_em_ensemble[i], 'b-', alpha=0.05, linewidth=0.5)

# Plot mean
mean_em = np.mean(X_em_ensemble, axis=0)
mean_exact = np.mean(X_exact_ensemble, axis=0)
ax.plot(t, mean_em, 'b-', linewidth=3, label='EM Mean', alpha=0.9)
ax.plot(t, mean_exact, 'r--', linewidth=3, label='Analytical Mean', alpha=0.9)

# Theoretical mean
theoretical_mean = gbm.analytical_mean(t)
ax.plot(t, theoretical_mean, 'k:', linewidth=2, label='Theoretical Mean', alpha=0.8)

ax.set_xlabel('Time t', fontsize=12)
ax.set_ylabel('$X_t$', fontsize=12)
ax.set_title(f'GBM Ensemble: {M} Paths', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('../plots/02_em_ensemble.png', dpi=300, bbox_inches='tight')
plt.show()"""),
        
        markdown_cell("""## 4. Error Analysis

### Strong Error

The strong error measures pathwise approximation:

$$\\text{Strong Error} = \\mathbb{E}[|X_T - \\hat{X}_T|]$$

For Euler-Maruyama, theory predicts $\\mathcal{O}(\\sqrt{\\Delta t})$."""),
        
        code_cell("""from utils import mean_absolute_error_terminal, rmse_terminal

# Compute errors
mae = mean_absolute_error_terminal(X_em_ensemble, X_exact_ensemble)
rmse = rmse_terminal(X_em_ensemble, X_exact_ensemble)

print(f"Error Metrics at T={T}:")
print(f"  Mean Absolute Error (Strong): {mae:.6f}")
print(f"  Root Mean Square Error: {rmse:.6f}")
print(f"  Time step Δt: {dt:.6f}")
print(f"  Theoretical strong error: O(√Δt) ≈ {np.sqrt(dt):.6f}")

# Distribution comparison at terminal time
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
ax = axes[0]
ax.hist(X_exact_ensemble[:, -1], bins=50, density=True, alpha=0.5, 
        color='red', label='Analytical', edgecolor='black')
ax.hist(X_em_ensemble[:, -1], bins=50, density=True, alpha=0.5, 
        color='blue', label='Euler-Maruyama', edgecolor='black')
ax.set_xlabel('$X_T$', fontsize=12)
ax.set_ylabel('Probability Density', fontsize=12)
ax.set_title('Distribution at Terminal Time', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

# Q-Q plot
ax = axes[1]
quantiles_exact = np.sort(X_exact_ensemble[:, -1])
quantiles_em = np.sort(X_em_ensemble[:, -1])
ax.scatter(quantiles_exact, quantiles_em, alpha=0.3, s=5)
ax.plot([quantiles_exact.min(), quantiles_exact.max()], 
        [quantiles_exact.min(), quantiles_exact.max()], 
        'r--', linewidth=2, label='Perfect Match')
ax.set_xlabel('Analytical Quantiles', fontsize=12)
ax.set_ylabel('EM Quantiles', fontsize=12)
ax.set_title('Q-Q Plot: EM vs Analytical', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../plots/02_em_distribution.png', dpi=300, bbox_inches='tight')
plt.show()"""),
        
        markdown_cell("""### Weak Error

Weak error measures the error in expectations:

$$\\text{Weak Error (Mean)} = |\\mathbb{E}[X_T] - \\mathbb{E}[\\hat{X}_T]|$$

For Euler-Maruyama, theory predicts $\\mathcal{O}(\\Delta t)$ (better than strong!)."""),
        
        code_cell("""# Weak error in mean
empirical_mean_em = np.mean(X_em_ensemble[:, -1])
theoretical_mean = gbm.analytical_mean(T)

weak_error_mean = np.abs(empirical_mean_em - theoretical_mean)

print(f"Weak Error Analysis:")
print(f"  Empirical mean (EM): {empirical_mean_em:.6f}")
print(f"  Theoretical mean: {theoretical_mean:.6f}")
print(f"  Weak error (mean): {weak_error_mean:.6f}")
print(f"  Theoretical weak error: O(Δt) ≈ {dt:.6f}")

# Weak error in variance
empirical_var_em = np.var(X_em_ensemble[:, -1])
theoretical_var = gbm.analytical_variance(T)

weak_error_var = np.abs(empirical_var_em - theoretical_var)

print(f"\\nVariance comparison:")
print(f"  Empirical variance (EM): {empirical_var_em:.6f}")
print(f"  Theoretical variance: {theoretical_var:.6f}")
print(f"  Error in variance: {weak_error_var:.6f}")"""),
        
        markdown_cell("""## 5. Effect of Time Step

Let's visualize how the error changes with different time steps."""),
        
        code_cell("""# Test different time steps
N_values = [50, 100, 200, 500, 1000, 2000]
dt_values = T / np.array(N_values)
strong_errors = []
weak_errors = []

M_test = 2000
np.random.seed(42)

for N in N_values:
    print(f"Testing N = {N}...")
    
    dt_test = T / N
    
    # Generate reference Brownian motions
    W_test = np.zeros((M_test, N+1))
    for i in range(M_test):
        dW = np.sqrt(dt_test) * np.random.randn(N)
        W_test[i, 1:] = np.cumsum(dW)
    
    # Analytical solutions
    t_test = np.linspace(0, T, N+1)
    X_exact_test = np.array([gbm.analytical_solution(t_test, W_test[i]) for i in range(M_test)])
    
    # EM solutions (reuse same Brownian motions)
    em_test = EulerMaruyama(gbm)
    # Manually simulate with same random numbers
    X_em_test = np.zeros((M_test, N+1))
    X_em_test[:, 0] = gbm.x0
    for i in range(M_test):
        for n in range(N):
            dW_n = W_test[i, n+1] - W_test[i, n]
            drift = gbm.drift(X_em_test[i, n], t_test[n]) * dt_test
            diffusion = gbm.diffusion(X_em_test[i, n], t_test[n]) * dW_n
            X_em_test[i, n+1] = X_em_test[i, n] + drift + diffusion
    
    # Compute errors
    strong_err = mean_absolute_error_terminal(X_em_test, X_exact_test)
    weak_err = np.abs(np.mean(X_em_test[:, -1]) - theoretical_mean)
    
    strong_errors.append(strong_err)
    weak_errors.append(weak_err)

strong_errors = np.array(strong_errors)
weak_errors = np.array(weak_errors)

print("\\nError analysis complete!")"""),
        
        code_cell("""# Plot errors vs time step
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Strong convergence
ax = axes[0]
ax.loglog(dt_values, strong_errors, 'bo-', linewidth=2, markersize=8, label='Empirical')
ax.loglog(dt_values, np.sqrt(dt_values) * strong_errors[0] / np.sqrt(dt_values[0]), 
          'r--', linewidth=2, label='O(√Δt) reference')
ax.set_xlabel('Time Step Δt', fontsize=12)
ax.set_ylabel('Strong Error', fontsize=12)
ax.set_title('Strong Convergence', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, which='both', alpha=0.3)

# Weak convergence
ax = axes[1]
ax.loglog(dt_values, weak_errors, 'go-', linewidth=2, markersize=8, label='Empirical')
ax.loglog(dt_values, dt_values * weak_errors[0] / dt_values[0], 
          'r--', linewidth=2, label='O(Δt) reference')
ax.set_xlabel('Time Step Δt', fontsize=12)
ax.set_ylabel('Weak Error (Mean)', fontsize=12)
ax.set_title('Weak Convergence', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, which='both', alpha=0.3)

plt.tight_layout()
plt.savefig('../plots/02_em_convergence.png', dpi=300, bbox_inches='tight')
plt.show()

print("Convergence plots generated!")"""),
        
        markdown_cell("""## Summary

### Key Findings

1. **Implementation**: Euler-Maruyama is simple: just add drift and diffusion increments
2. **Accuracy**: EM tracks analytical solution well for GBM
3. **Strong Error**: Empirically confirms $\\mathcal{O}(\\sqrt{\\Delta t})$ convergence
4. **Weak Error**: Better than strong—empirically confirms $\\mathcal{O}(\\Delta t)$
5. **Distributions**: EM accurately captures the distribution of the solution

### When to Use Euler-Maruyama

**Advantages:**
- Simple to implement
- General purpose (works for any SDE with Lipschitz coefficients)
- Good weak convergence for computing expectations

**Limitations:**
- Slow strong convergence (order 0.5 requires very small $\\Delta t$ for accuracy)
- Can be unstable for stiff SDEs
- No correction for Itô integral (Milstein improves this)

### Next Steps

In the next notebook, we'll implement the **Milstein scheme**, which improves strong convergence to order 1.0 by including an additional correction term."""),
    ]
    
    return create_notebook(cells)


print("Creating notebooks...")

# Create notebooks directory
os.makedirs('notebooks', exist_ok=True)

# Generate notebook 01
nb01 = create_notebook_01()
with open('notebooks/01_brownian_motion.ipynb', 'w') as f:
    json.dump(nb01, f, indent=2)
print("✓ Created 01_brownian_motion.ipynb")

# Generate notebook 02
nb02 = create_notebook_02()
with open('notebooks/02_euler_maruyama.ipynb', 'w') as f:
    json.dump(nb02, f, indent=2)
print("✓ Created 02_euler_maruyama.ipynb")

print("\\nNotebooks 01 and 02 created successfully!")
print("Continuing with remaining notebooks...")
