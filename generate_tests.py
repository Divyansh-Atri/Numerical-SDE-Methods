#!/usr/bin/env python3
"""
Generate sanity checks notebook for verification.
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
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": content.split('\n')
    }


def code_cell(content):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": content.split('\n')
    }


def create_sanity_checks():
    """Create sanity_checks.ipynb"""
    cells = [
        markdown_cell("""# Sanity Checks — Verification Tests

This notebook runs verification tests to ensure all implementations are correct.

## Test Categories

1. **Brownian Motion Properties**: Mean, variance, normality
2. **Analytical Solutions**: Compare numerical vs exact when available
3. **Convergence Orders**: Verify theoretical convergence rates
4. **Numerical Scheme Consistency**: Check scheme implementations
5. **Stability**: Verify implicit methods behave as expected"""),
        
        code_cell("""# Setup
import sys
sys.path.append('..')

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from utils import (BrownianMotion, GeometricBrownianMotion, OrnsteinUhlenbeck, StiffSDE,
                   EulerMaruyama, Milstein, SemiImplicitEuler,
                   mean_absolute_error_terminal, estimate_convergence_order)

np.random.seed(42)

print("Sanity checks notebook loaded!")
print("Running verification tests...\\n")

all_tests_passed = []"""),
        
        markdown_cell("""## Test 1: Brownian Motion Properties"""),
        
        code_cell("""print("="*70)
print("TEST 1: Brownian Motion Properties")
print("="*70)

T = 1.0
N = 10000
M = 50000

# Simulate Brownian motion
t = np.linspace(0, T, N+1)
dt = T / N
W = np.zeros((M, N+1))

for i in range(M):
    dW = np.sqrt(dt) * np.random.randn(N)
    W[i, 1:] = np.cumsum(dW)

# Test 1a: Mean = 0
mean_terminal = np.mean(W[:, -1])
test_1a = abs(mean_terminal) < 0.01
print(f"\\n1a. Mean at T={T}:")
print(f"    Expected: 0")
print(f"    Observed: {mean_terminal:.6f}")
print(f"    Status: {'✓ PASS' if test_1a else '✗ FAIL'}")
all_tests_passed.append(test_1a)

# Test 1b: Variance = t
var_terminal = np.var(W[:, -1])
test_1b = abs(var_terminal - T) < 0.02
print(f"\\n1b. Variance at T={T}:")
print(f"    Expected: {T}")
print(f"    Observed: {var_terminal:.6f}")
print(f"    Status: {'✓ PASS' if test_1b else '✗ FAIL'}")
all_tests_passed.append(test_1b)

# Test 1c: Normality (Kolmogorov-Smirnov test)
ks_stat, p_value = stats.kstest(W[:, -1], lambda x: stats.norm.cdf(x, 0, np.sqrt(T)))
test_1c = p_value > 0.01
print(f"\\n1c. Normality (K-S test):")
print(f"    KS statistic: {ks_stat:.6f}")
print(f"    p-value: {p_value:.4f}")
print(f"    Status: {'✓ PASS' if test_1c else '✗ FAIL'} (α=0.01)")
all_tests_passed.append(test_1c)"""),
        
        markdown_cell("""## Test 2: Analytical Solution Accuracy (GBM)"""),
        
        code_cell("""print("\\n" + "="*70)
print("TEST 2: GBM Analytical Solution")
print("="*70)

gbm = GeometricBrownianMotion(x0=100.0, mu=0.05, sigma=0.2)

T = 1.0
N = 1000
M = 10000

# Simulate
em = EulerMaruyama(gbm)
t, X_em = em.simulate_ensemble(T, N, M, seed=100)

# Compute analytical solutions
dt = T / N
np.random.seed(100)
W = np.zeros((M, N+1))
for i in range(M):
    dW = np.sqrt(dt) * np.random.randn(N)
    W[i, 1:] = np.cumsum(dW)

X_exact = np.array([gbm.analytical_solution(t, W[i]) for i in range(M)])

# Test 2a: Terminal value accuracy
mae = mean_absolute_error_terminal(X_em, X_exact)
relative_error = mae / gbm.x0
test_2a = relative_error < 0.05
print(f"\\n2a. EM vs Analytical (GBM):")
print(f"    MAE: {mae:.4f}")
print(f"    Relative error: {relative_error*100:.2f}%")
print(f"    Status: {'✓ PASS' if test_2a else '✗ FAIL'} (< 5%)")
all_tests_passed.append(test_2a)

# Test 2b: Mean matches theoretical
empirical_mean = np.mean(X_em[:, -1])
theoretical_mean = gbm.analytical_mean(T)
mean_error = abs(empirical_mean - theoretical_mean) / theoretical_mean
test_2b = mean_error < 0.02
print(f"\\n2b. Mean comparison:")
print(f"    Theoretical: {theoretical_mean:.4f}")
print(f"    Empirical (EM): {empirical_mean:.4f}")
print(f"    Relative error: {mean_error*100:.2f}%")
print(f"    Status: {'✓ PASS' if test_2b else '✗ FAIL'} (< 2%)")
all_tests_passed.append(test_2b)"""),
        
        markdown_cell("""## Test 3: Convergence Order Verification"""),
        
        code_cell("""print("\\n" + "="*70)
print("TEST 3: Convergence Orders")
print("="*70)

# Test 3a: EM strong convergence order ≈ 0.5
N_values = [50, 100, 200, 400, 800]
dt_values = T / np.array(N_values)
errors = []

for N_test in N_values:
    dt_test = T / N_test
    np.random.seed(42)
    W_test = np.zeros((M, N_test+1))
    for i in range(M):
        dW = np.sqrt(dt_test) * np.random.randn(N_test)
        W_test[i, 1:] = np.cumsum(dW)
    
    t_test = np.linspace(0, T, N_test+1)
    X_exact_test = np.array([gbm.analytical_solution(t_test, W_test[i]) for i in range(M)])
    
    em_test = EulerMaruyama(gbm)
    _, X_em_test = em_test.simulate_ensemble(T, N_test, M, seed=42)
    
    errors.append(mean_absolute_error_terminal(X_em_test, X_exact_test))

errors = np.array(errors)
order_em, _ = estimate_convergence_order(dt_values, errors)

test_3a = abs(order_em - 0.5) < 0.15
print(f"\\n3a. EM Strong Convergence Order:")
print(f"    Expected: 0.5")
print(f"    Observed: {order_em:.3f}")
print(f"    Status: {'✓ PASS' if test_3a else '✗ FAIL'} (within 0.15)")
all_tests_passed.append(test_3a)

# Test 3b: Milstein strong convergence order ≈ 1.0
errors_mil = []
for N_test in N_values:
    dt_test = T / N_test
    np.random.seed(42)
    W_test = np.zeros((M, N_test+1))
    for i in range(M):
        dW = np.sqrt(dt_test) * np.random.randn(N_test)
        W_test[i, 1:] = np.cumsum(dW)
    
    t_test = np.linspace(0, T, N_test+1)
    X_exact_test = np.array([gbm.analytical_solution(t_test, W_test[i]) for i in range(M)])
    
    mil_test = Milstein(gbm)
    _, X_mil_test = mil_test.simulate_ensemble(T, N_test, M, seed=42)
    
    errors_mil.append(mean_absolute_error_terminal(X_mil_test, X_exact_test))

errors_mil = np.array(errors_mil)
order_mil, _ = estimate_convergence_order(dt_values, errors_mil)

test_3b = abs(order_mil - 1.0) < 0.15
print(f"\\n3b. Milstein Strong Convergence Order:")
print(f"    Expected: 1.0")
print(f"    Observed: {order_mil:.3f}")
print(f"    Status: {'✓ PASS' if test_3b else '✗ FAIL'} (within 0.15)")
all_tests_passed.append(test_3b)"""),
        
        markdown_cell("""## Test 4: Milstein = EM for Additive Noise"""),
        
        code_cell("""print("\\n" + "="*70)
print("TEST 4: Milstein Equivalence for Additive Noise")
print("="*70)

ou = OrnsteinUhlenbeck(x0=2.0, theta=1.5, mu=1.0, sigma=0.5)

T_ou = 2.0
N_ou = 1000

em_ou = EulerMaruyama(ou)
mil_ou = Milstein(ou)

t_ou, X_em_ou = em_ou.simulate_path(T_ou, N_ou, seed=123)
_, X_mil_ou = mil_ou.simulate_path(T_ou, N_ou, seed=123)

max_diff = np.max(np.abs(X_em_ou - X_mil_ou))

test_4 = max_diff < 1e-10
print(f"\\n4. EM vs Milstein on OU (additive noise):")
print(f"    Max difference: {max_diff:.2e}")
print(f"    Status: {'✓ PASS' if test_4 else '✗ FAIL'} (< 1e-10)")
all_tests_passed.append(test_4)"""),
        
        markdown_cell("""## Test 5: Semi-Implicit Stability"""),
        
        code_cell("""print("\\n" + "="*70)
print("TEST 5: Semi-Implicit Stability")
print("="*70)

# Create stiff SDE
stiff = StiffSDE(x0=10.0, lambda_=50.0, mu=1.0, sigma=0.5)

T_stiff = 1.0
N_stiff = 100  # Large dt that would fail with EM
dt_stiff = T_stiff / N_stiff
M_stiff = 1000

print(f"\\nStiff SDE: λ = {stiff.lambda_}")
print(f"Time step: Δt = {dt_stiff:.5f}")
print(f"Stability ratio: Δt·λ = {dt_stiff * stiff.lambda_:.3f} (>> 1)")

# Semi-implicit should remain stable
semi_imp = SemiImplicitEuler(stiff)
t_semi, X_semi = semi_imp.simulate_ensemble(T_stiff, N_stiff, M_stiff, seed=42)

# Check for stability (no NaN/Inf, reasonable bounds)
has_nan = np.any(np.isnan(X_semi))
has_inf = np.any(np.isinf(X_semi))
max_deviation = np.max(np.abs(X_semi - stiff.mu))

test_5a = not has_nan
test_5b = not has_inf
test_5c = max_deviation < 100  # Reasonable bound

test_5 = test_5a and test_5b and test_5c

print(f"\\n5a. No NaN values: {'✓ PASS' if test_5a else '✗ FAIL'}")
print(f"5b. No Inf values: {'✓ PASS' if test_5b else '✗ FAIL'}")
print(f"5c. Bounded paths (max dev < 100): {'✓ PASS' if test_5c else '✗ FAIL'}")
print(f"\\nOverall Test 5: {'✓ PASS' if test_5 else '✗ FAIL'}")
all_tests_passed.append(test_5)

# Compare mean with theoretical
empirical_mean_semi = np.mean(X_semi[:, -1])
theoretical_mean_semi = stiff.analytical_mean(T_stiff)
print(f"\\nMean verification:")
print(f"    Theoretical: {theoretical_mean_semi:.4f}")
print(f"    Empirical: {empirical_mean_semi:.4f}")
print(f"    Error: {abs(empirical_mean_semi - theoretical_mean_semi):.4f}")"""),
        
        markdown_cell("""## Test 6: Basic Consistency Checks"""),
        
        code_cell("""print("\\n" + "="*70)
print("TEST 6: Consistency Checks")
print("="*70)

# Test 6a: Deterministic SDE (σ=0) should reduce to ODE
print("\\n6a. Deterministic limit (σ → 0):")

# GBM with very small sigma
gbm_det = GeometricBrownianMotion(x0=100.0, mu=0.05, sigma=1e-10)
em_det = EulerMaruyama(gbm_det)

T_det = 1.0
N_det = 1000
M_det = 100

t_det, X_det = em_det.simulate_ensemble(T_det, N_det, M_det, seed=42)

# All paths should be nearly identical (deterministic)
path_variance = np.var(X_det[:, -1])
test_6a = path_variance < 1e-8

print(f"    Variance across paths: {path_variance:.2e}")
print(f"    Status: {'✓ PASS' if test_6a else '✗ FAIL'} (< 1e-8)")
all_tests_passed.append(test_6a)

# Test 6b: X_0 preserved
print("\\n6b. Initial condition preservation:")
bm = BrownianMotion(x0=5.0)
em_bm = EulerMaruyama(bm)

_, X_bm = em_bm.simulate_ensemble(T, N, 100, seed=42)
test_6b = np.allclose(X_bm[:, 0], bm.x0)

print(f"    All paths start at X_0 = {bm.x0}: {'✓ PASS' if test_6b else '✗ FAIL'}")
all_tests_passed.append(test_6b)"""),
        
        markdown_cell("""## Summary"""),
        
        code_cell("""print("\\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)

num_passed = sum(all_tests_passed)
num_total = len(all_tests_passed)

print(f"\\nTests passed: {num_passed}/{num_total}")
print(f"Success rate: {num_passed/num_total*100:.1f}%")

if num_passed == num_total:
    print("\\n✅ ALL TESTS PASSED!")
    print("Implementation verified successfully.")
else:
    print(f"\\n⚠ {num_total - num_passed} test(s) failed.")
    print("Review implementation for errors.")

print("\\n" + "="*70)"""),
    ]
    
    return create_notebook(cells)


# Generate sanity checks notebook
print("Creating sanity_checks.ipynb...")

os.makedirs('tests', exist_ok=True)

nb_sanity = create_sanity_checks()
with open('tests/sanity_checks.ipynb', 'w') as f:
    json.dump(nb_sanity, f, indent=2)

print("✓ Created tests/sanity_checks.ipynb")
print("\\nSanity checks notebook ready for execution!")
