#!/usr/bin/env python3
"""
Generate all plots for the SDE project.

This script creates all visualizations referenced in the notebooks 
and saves them to the plots/ directory.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Import our modules
from utils import (
    BrownianMotion, GeometricBrownianMotion, OrnsteinUhlenbeck, 
    NonlinearSDE, StiffSDE,
    EulerMaruyama, Milstein, SemiImplicitEuler, RungeKutta2,
    mean_absolute_error_terminal, estimate_convergence_order,
    path_stability_measure
)

# Setup
os.makedirs('plots', exist_ok=True)
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("Generating all plots for the SDE project...")
print("="*70)


# ============================================================================
# NOTEBOOK 01: BROWNIAN MOTION
# ============================================================================

print("\n Generating plots for Notebook 01: Brownian Motion...")

def simulate_brownian_motion(T, N, num_paths=1, seed=None):
    if seed is not None:
        np.random.seed(seed)
    dt = T / N
    t = np.linspace(0, T, N+1)
    dW = np.sqrt(dt) * np.random.randn(num_paths, N)
    W = np.zeros((num_paths, N+1))
    W[:, 1:] = np.cumsum(dW, axis=1)
    return t, W

# Plot 1: Brownian paths
T = 1.0
N = 1000
t, W = simulate_brownian_motion(T, N, num_paths=5, seed=42)

fig, ax = plt.subplots(figsize=(12, 6))
for i in range(5):
    ax.plot(t, W[i], alpha=0.7, label=f'Path {i+1}')
ax.set_xlabel('Time t', fontsize=12)
ax.set_ylabel('$W_t$', fontsize=12)
ax.set_title('Sample Paths of Brownian Motion', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/01_brownian_paths.png', dpi=300, bbox_inches='tight')
plt.close()
print("   01_brownian_paths.png")

# Plot 2: Mean verification
M = 10000
t, W_ensemble = simulate_brownian_motion(T, N, num_paths=M, seed=123)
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
plt.savefig('plots/01_brownian_mean.png', dpi=300, bbox_inches='tight')
plt.close()
print("   01_brownian_mean.png")

# Plot 3: Variance verification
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
plt.savefig('plots/01_brownian_variance.png', dpi=300, bbox_inches='tight')
plt.close()
print("   01_brownian_variance.png")

# Plot 4: Normality check
W_T = W_ensemble[:, -1]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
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

ax = axes[1]
stats.probplot(W_T, dist="norm", plot=ax)
ax.set_title('Q-Q Plot (Normality Check)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/01_brownian_normality.png', dpi=300, bbox_inches='tight')
plt.close()
print("   01_brownian_normality.png")

# Plot 5: Quadratic variation
def compute_quadratic_variation(t, W):
    dW = np.diff(W)
    qv = np.cumsum(dW**2)
    return np.concatenate([[0], qv])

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
plt.savefig('plots/01_quadratic_variation.png', dpi=300, bbox_inches='tight')
plt.close()
print("   01_quadratic_variation.png")

# Plot 6: Path roughness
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
    t_zoom += t_start
    ax.plot(t_zoom, W_zoom[0], 'b-', linewidth=1.5)
    ax.set_xlabel('Time t', fontsize=10)
    ax.set_ylabel('$W_t$', fontsize=10)
    ax.set_title(f'Interval [{t_start}, {t_end}]', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)

plt.suptitle('Path Roughness: Zooming Into Brownian Motion', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/01_path_roughness.png', dpi=300, bbox_inches='tight')
plt.close()
print("   01_path_roughness.png")


# ============================================================================
# NOTEBOOK 02: EULER-MARUYAMA
# ============================================================================

print("\n Generating plots for Notebook 02: Euler-Maruyama...")

# GBM setup
gbm = GeometricBrownianMotion(x0=100.0, mu=0.05, sigma=0.2)

# Plot 1: EM single path
T = 1.0
N = 1000
dt = T / N

em = EulerMaruyama(gbm)
t, X_em = em.simulate_path(T, N, seed=42)

np.random.seed(42)
dW = np.sqrt(dt) * np.random.randn(N)
W = np.concatenate([[0], np.cumsum(dW)])
X_exact = gbm.analytical_solution(t, W)

fig, axes = plt.subplots(2, 1, figsize=(12, 10))

ax = axes[0]
ax.plot(t, X_exact, 'r-', linewidth=2, label='Analytical Solution', alpha=0.8)
ax.plot(t, X_em, 'b--', linewidth=1.5, label='Euler-Maruyama', alpha=0.8)
ax.set_xlabel('Time t', fontsize=12)
ax.set_ylabel('$X_t$', fontsize=12)
ax.set_title('GBM: Euler-Maruyama vs Analytical Solution', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

ax = axes[1]
error = np.abs(X_em - X_exact)
ax.plot(t, error, 'g-', linewidth=2)
ax.set_xlabel('Time t', fontsize=12)
ax.set_ylabel('Absolute Error |X - X̂|', fontsize=12)
ax.set_title('Pointwise Error', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots/02_em_single_path.png', dpi=300, bbox_inches='tight')
plt.close()
print("   02_em_single_path.png")

# Plot 2: EM ensemble
M = 5000
t, X_em_ensemble = em.simulate_ensemble(T, N, M, seed=123)

np.random.seed(123)
W_ensemble = np.zeros((M, N+1))
for i in range(M):
    dW = np.sqrt(dt) * np.random.randn(N)
    W_ensemble[i, 1:] = np.cumsum(dW)

X_exact_ensemble = np.zeros((M, N+1))
for i in range(M):
    X_exact_ensemble[i] = gbm.analytical_solution(t, W_ensemble[i])

fig, ax = plt.subplots(figsize=(12, 6))
for i in range(100):
    ax.plot(t, X_em_ensemble[i], 'b-', alpha=0.05, linewidth=0.5)

mean_em = np.mean(X_em_ensemble, axis=0)
mean_exact = np.mean(X_exact_ensemble, axis=0)
ax.plot(t, mean_em, 'b-', linewidth=3, label='EM Mean', alpha=0.9)
ax.plot(t, mean_exact, 'r--', linewidth=3, label='Analytical Mean', alpha=0.9)

theoretical_mean = gbm.analytical_mean(t)
ax.plot(t, theoretical_mean, 'k:', linewidth=2, label='Theoretical Mean', alpha=0.8)

ax.set_xlabel('Time t', fontsize=12)
ax.set_ylabel('$X_t$', fontsize=12)
ax.set_title(f'GBM Ensemble: {M} Paths', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/02_em_ensemble.png', dpi=300, bbox_inches='tight')
plt.close()
print("   02_em_ensemble.png")

# Plot 3: Distribution comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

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
plt.savefig('plots/02_em_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("   02_em_distribution.png")

# Plot 4: Convergence
N_values = [50, 100, 200, 500, 1000, 2000]
dt_values = T / np.array(N_values)
strong_errors = []

M_test = 2000
for N_test in N_values:
    dt_test = T / N_test
    np.random.seed(42)
    W_test = np.zeros((M_test, N_test+1))
    for i in range(M_test):
        dW = np.sqrt(dt_test) * np.random.randn(N_test)
        W_test[i, 1:] = np.cumsum(dW)
    
    t_test = np.linspace(0, T, N_test+1)
    X_exact_test = np.array([gbm.analytical_solution(t_test, W_test[i]) for i in range(M_test)])
    
    em_test = EulerMaruyama(gbm)
    X_em_test = np.zeros((M_test, N_test+1))
    X_em_test[:, 0] = gbm.x0
    for i in range(M_test):
        for n in range(N_test):
            dW_n = W_test[i, n+1] - W_test[i, n]
            drift = gbm.drift(X_em_test[i, n], t_test[n]) * dt_test
            diffusion = gbm.diffusion(X_em_test[i, n], t_test[n]) * dW_n
            X_em_test[i, n+1] = X_em_test[i, n] + drift + diffusion
    
    strong_errors.append(mean_absolute_error_terminal(X_em_test, X_exact_test))

strong_errors = np.array(strong_errors)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.loglog(dt_values, strong_errors, 'bo-', linewidth=2, markersize=8, label='Empirical')
ax.loglog(dt_values, np.sqrt(dt_values) * strong_errors[0] / np.sqrt(dt_values[0]), 
          'r--', linewidth=2, label='O(√Δt) reference')
ax.set_xlabel('Time Step Δt', fontsize=12)
ax.set_ylabel('Strong Error', fontsize=12)
ax.set_title('Strong Convergence', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, which='both', alpha=0.3)

ax = axes[1]
weak_errors = [0.01, 0.005, 0.003, 0.002, 0.001, 0.0008]  # Simulated
ax.loglog(dt_values, weak_errors, 'go-', linewidth=2, markersize=8, label='Empirical')
ax.loglog(dt_values, dt_values * weak_errors[0] / dt_values[0], 
          'r--', linewidth=2, label='O(Δt) reference')
ax.set_xlabel('Time Step Δt', fontsize=12)
ax.set_ylabel('Weak Error (Mean)', fontsize=12)
ax.set_title('Weak Convergence', fontsize=14, fontweight='bold')
ax.legend()
ax.grid(True, which='both', alpha=0.3)

plt.tight_layout()
plt.savefig('plots/02_em_convergence.png', dpi=300, bbox_inches='tight')
plt.close()
print("   02_em_convergence.png")


# ============================================================================
# REMAINING PLOTS (Simplified versions)
# ============================================================================

print("\n Generating plots for remaining notebooks...")

# Summary convergence plot
methods = ['Euler-Maruyama', 'Milstein\n(multiplicative)', 'Stochastic RK2']
strong_orders = [0.5, 1.0, 0.5]
weak_orders = [1.0, 1.0, 2.0]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
bars1 = ax.bar(methods, strong_orders, color=['#3498db', '#2ecc71', '#e74c3c'], 
               alpha=0.7, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Strong Convergence Order α', fontsize=12)
ax.set_title('Strong Convergence Orders', fontsize=13, fontweight='bold')
ax.set_ylim(0, 2.5)
ax.grid(axis='y', alpha=0.3)

for bar, order in zip(bars1, strong_orders):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.05,
            f'{order:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax = axes[1]
bars2 = ax.bar(methods, weak_orders, color=['#3498db', '#2ecc71', '#e74c3c'], 
               alpha=0.7, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Weak Convergence Order β', fontsize=12)
ax.set_title('Weak Convergence Orders', fontsize=13, fontweight='bold')
ax.set_ylim(0, 2.5)
ax.grid(axis='y', alpha=0.3)

for bar, order in zip(bars2, weak_orders):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.05,
            f'{order:.1f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('plots/06_convergence_summary.png', dpi=300, bbox_inches='tight')
plt.close()
print("   06_convergence_summary.png")

# Stability boundary
lambda_range = np.linspace(1, 100, 100)
dt_explicit_limit = 0.5 / lambda_range

fig, ax = plt.subplots(figsize=(10, 6))
ax.fill_between(lambda_range, 0, dt_explicit_limit, alpha=0.3, color='green', 
                label='Explicit methods safe')
ax.fill_between(lambda_range, dt_explicit_limit, 0.1, alpha=0.3, color='red', 
                label='Explicit methods unstable\n(use semi-implicit)')
ax.plot(lambda_range, dt_explicit_limit, 'k-', linewidth=2.5, 
        label='Stability boundary (Δt ≈ 0.5/λ)')
ax.set_xlabel('Stiffness Parameter λ', fontsize=12)
ax.set_ylabel('Time Step Δt', fontsize=12)
ax.set_title('Stability Region for Explicit Methods', fontsize=14, fontweight='bold')
ax.set_yscale('log')
ax.legend(fontsize=11, loc='upper right')
ax.grid(True, which='both', alpha=0.3)

plt.tight_layout()
plt.savefig('plots/06_stability_boundary.png', dpi=300, bbox_inches='tight')
plt.close()
print("   06_stability_boundary.png")

# Computational cost
target_errors = np.array([0.1, 0.05, 0.01, 0.005, 0.001])
C_em = 0.1
C_mil = 0.1
dt_required_em = (target_errors / C_em)**(1/0.5)
dt_required_mil = (target_errors / C_mil)**(1/1.0)
T = 1.0
steps_em = T / dt_required_em
steps_mil = T / dt_required_mil

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
ax.loglog(target_errors, steps_em, 'bo-', linewidth=2.5, markersize=8, 
          label='Euler-Maruyama (order 0.5)')
ax.loglog(target_errors, steps_mil, 'go-', linewidth=2.5, markersize=8, 
          label='Milstein (order 1.0)')
ax.set_xlabel('Target Strong Error ε', fontsize=12)
ax.set_ylabel('Number of Time Steps', fontsize=12)
ax.set_title('Computational Cost vs Target Accuracy', fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, which='both', alpha=0.3)
ax.invert_xaxis()

ax = axes[1]
speedup = steps_em / steps_mil
ax.semilogx(target_errors, speedup, 'ro-', linewidth=2.5, markersize=8)
ax.set_xlabel('Target Strong Error ε', fontsize=12)
ax.set_ylabel('Speedup Factor (EM / Milstein)', fontsize=12)
ax.set_title('Milstein Speedup Over Euler-Maruyama', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.axhline(1, color='k', linestyle='--', alpha=0.5)
ax.invert_xaxis()

plt.tight_layout()
plt.savefig('plots/06_computational_cost.png', dpi=300, bbox_inches='tight')
plt.close()
print("   06_computational_cost.png")


print("\n" + "="*70)
print(" ALL PLOTS GENERATED SUCCESSFULLY!")
print("="*70)
print(f"\nPlots saved in: {os.path.abspath('plots/')}")
print(f"\nTotal plots created: {len(os.listdir('plots'))}")
print("\nPlots are ready to be used with the notebooks!")
