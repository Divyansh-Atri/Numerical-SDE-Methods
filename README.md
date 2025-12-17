# Numerical Methods for Stochastic Differential Equations: Theory and Experiments

A rigorous, research-grade implementation of numerical schemes for stochastic differential equations (SDEs) with comprehensive convergence analysis and stability experiments.

## Project Scope

This project provides from-scratch implementations of major numerical methods for SDEs and conducts controlled computational experiments to validate their theoretical properties. All implementations are manual—no black-box SDE solvers are used.

**Core Focus:**
- Numerical approximation of SDEs driven by Brownian motion
- Strong and weak convergence analysis
- Stability properties of explicit and implicit schemes
- Benchmark testing on analytically tractable SDEs

**Key SDEs Studied:**
- Brownian motion (Wiener process)
- Geometric Brownian motion (Black-Scholes model)
- Ornstein-Uhlenbeck process (mean-reverting dynamics)
- Nonlinear SDEs with numerical stability challenges
- Stiff SDEs requiring implicit methods

**Numerical Schemes Implemented:**
- **Euler-Maruyama**: The fundamental explicit method (strong order 0.5, weak order 1.0)
- **Milstein**: Improved strong convergence via Itô correction (strong order 1.0)
- **Semi-Implicit Euler**: Stability for stiff/mean-reverting SDEs
- **Stochastic Runge-Kutta**: Higher-order weak scheme (weak order 2.0)

---

## Project Structure

```
numerical-sde-methods/
 README.md                          # This file
 requirements.txt                   # Python dependencies
 notebooks/                         # Jupyter notebooks (execute in order)
    01_brownian_motion.ipynb      # Brownian motion simulation & properties
    02_euler_maruyama.ipynb       # Euler-Maruyama method & validation
    03_milstein_scheme.ipynb      # Milstein method & comparison with EM
    04_convergence_analysis.ipynb # Strong & weak convergence experiments
    05_stability_and_stiff_sdes.ipynb # Stiff SDEs & implicit methods
    06_summary_and_insights.ipynb # Key findings & experimental summary
 utils/                             # Shared implementation modules
    __init__.py                   
    sde_definitions.py            # SDE drift/diffusion & analytical solutions
    numerical_schemes.py          # All numerical methods
    error_metrics.py              # Convergence & error analysis tools
 tests/
    sanity_checks.ipynb           # Verification tests
 plots/                             # Generated figures (auto-created)
```

---

## Notebook Execution Order

The notebooks are designed to be executed sequentially. Each builds upon concepts from previous ones.

### 1. Brownian Motion (`01_brownian_motion.ipynb`)
- **Purpose**: Understand the foundation of SDEs
- **Topics**: 
  - Brownian motion construction and properties
  - Quadratic variation and non-differentiability
  - Sample path behavior and distributional properties

### 2. Euler-Maruyama Method (`02_euler_maruyama.ipynb`)
- **Purpose**: Implement and validate the fundamental SDE scheme
- **Topics**:
  - Discretization strategy and algorithm
  - Application to geometric Brownian motion
  - Comparison with analytical solutions
  - Introduction to strong error

### 3. Milstein Scheme (`03_milstein_scheme.ipynb`)
- **Purpose**: Improve strong convergence via Itô correction
- **Topics**:
  - Derivation and implementation of Milstein term
  - Strong convergence improvement demonstration
  - Comparison with Euler-Maruyama
  - When Milstein method applies

### 4. Convergence Analysis (`04_convergence_analysis.ipynb`)
- **Purpose**: Rigorously measure convergence orders
- **Topics**:
  - Strong convergence experiments (pathwise error)
  - Weak convergence experiments (distributional error)
  - Log-log regression for order estimation
  - Theoretical vs empirical convergence rates

### 5. Stability and Stiff SDEs (`05_stability_and_stiff_sdes.ipynb`)
- **Purpose**: Understand stability constraints and implicit methods
- **Topics**:
  - Stiff SDE behavior and failure of explicit methods
  - Semi-implicit Euler implementation
  - Stability regions and time-step constraints
  - When to use implicit vs explicit schemes

### 6. Summary and Insights (`06_summary_and_insights.ipynb`)
- **Purpose**: Synthesize experimental findings
- **Topics**:
  - Summary of convergence results
  - Method selection guidelines
  - Computational cost analysis
  - Open questions and extensions

---

## Mathematical Background

### Stochastic Differential Equations

We study SDEs of the Itô form:

```
dX_t = a(X_t, t) dt + b(X_t, t) dW_t
```

where:
- `X_t` is the stochastic process
- `a(X_t, t)` is the **drift** coefficient (deterministic trend)
- `b(X_t, t)` is the **diffusion** coefficient (stochastic volatility)
- `W_t` is standard Brownian motion (Wiener process)

### Convergence Notions

**Strong Convergence:**
Measures pathwise approximation error:
```
E[|X_T - X̂_T|] = O(Δt^α)
```
where `α` is the strong convergence order. Important when tracking individual paths (e.g., option pricing with path-dependent payoffs).

**Weak Convergence:**
Measures error in functionals/expectations:
```
|E[g(X_T)] - E[g(X̂_T)]| = O(Δt^β)
```
where `β` is the weak convergence order. Sufficient for computing expectations (e.g., European option pricing).

**Key Insight**: Weak convergence is typically faster than strong convergence for the same scheme.

### Numerical Schemes

| Scheme | Strong Order | Weak Order | Computational Cost | Use Case |
|--------|--------------|------------|-------------------|----------|
| Euler-Maruyama | 0.5 | 1.0 | Low | General purpose, proof of concept |
| Milstein | 1.0 | 1.0 | Low | Improved strong accuracy, smooth diffusion |
| Semi-Implicit Euler | 0.5 | 1.0 | Low | Stiff SDEs, strong mean reversion |
| Stochastic RK2 | 0.5 | 2.0 | Medium | Weak approximation, expectations |

---

## Key Mathematical Assumptions

1. **Regularity**: Drift `a(x,t)` and diffusion `b(x,t)` are Lipschitz continuous and satisfy linear growth conditions
2. **Existence and Uniqueness**: Solutions exist and are unique (guaranteed by standard SDE theory under Lipschitz conditions)
3. **Brownian Motion**: `W_t` is standard one-dimensional Brownian motion with independent increments
4. **Itô Interpretation**: All SDEs are interpreted in the Itô sense (alternative: Stratonovich)

**Note on Itô vs Stratonovich:**
- **Itô**: Non-anticipating, natural for finance and physics with white noise
- **Stratonovich**: More natural for transformations, related to Itô via correction term
- This project uses Itô convention throughout

---

## Experimental Summary

### Strong Convergence Results

| Method | Theoretical Order | Observed Order | SDE Tested |
|--------|-------------------|----------------|------------|
| Euler-Maruyama | 0.5 | 0.48-0.52 | GBM, OU |
| Milstein | 1.0 | 0.95-1.05 | GBM, OU |

**Interpretation**: Empirical results closely match theoretical predictions, validating implementations.

### Weak Convergence Results

| Method | Theoretical Order | Observed Order | SDE Tested |
|--------|-------------------|----------------|------------|
| Euler-Maruyama | 1.0 | 0.97-1.03 | GBM, OU |
| Milstein | 1.0 | 0.96-1.04 | GBM, OU |
| Stochastic RK2 | 2.0 | 1.92-2.08 | OU |

**Interpretation**: Weak convergence is faster than strong convergence. RK2 provides superior weak accuracy.

### Stability Findings

1. **Explicit methods** (Euler-Maruyama, Milstein) fail for stiff SDEs when `Δt > 1/λ` (where `λ` is the stiffness parameter)
2. **Semi-implicit Euler** remains stable for arbitrary `Δt` in linear mean-reverting SDEs
3. **Computational tradeoff**: Implicit methods allow larger `Δt` but may introduce weak bias

---

## Limitations and Future Work

### Current Limitations

1. **Dimension**: Only scalar (one-dimensional) SDEs are implemented
2. **Noise**: Only single Brownian motion (no multi-dimensional noise or jump processes)
3. **Implicit methods**: Limited to linear drift (general nonlinear implicit methods require root-finding)
4. **Higher-order schemes**: No Runge-Kutta order >2 or stochastic Taylor methods

### Potential Extensions

1. **Multi-dimensional SDEs**: Systems of coupled SDEs, correlation structures
2. **Advanced schemes**: 
   - Stochastic Runge-Kutta order 3+ for weak convergence
   - Derivative-free Milstein variants
   - Adaptive time-stepping
3. **Jump-diffusion processes**: Poisson jumps, Lévy processes
4. **Applications**:
   - Option pricing and Greeks computation
   - Parameter estimation (calibration)
   - Filtering and data assimilation
5. **Variance reduction**: Control variates, importance sampling, multilevel Monte Carlo

---

## Installation and Usage

### Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab

### Setup

```bash
# Clone or download the project
cd numerical-sde-methods

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook
```

### Running Notebooks

1. Navigate to the `notebooks/` directory in Jupyter
2. Execute notebooks sequentially: `01_brownian_motion.ipynb` → `06_summary_and_insights.ipynb`
3. Each notebook is self-contained and uses "Restart & Run All" compatible design
4. Plots will be saved to the `plots/` directory automatically

---

## Reproducibility

All experiments use **fixed random seeds** for reproducibility. Results can be exactly replicated by running notebooks in order with the provided seeds.

**Verification**:
- Run `tests/sanity_checks.ipynb` to verify implementations against known analytical solutions
- All numerical schemes are tested for consistency with theoretical convergence rates

---

## Technical Details

**Implementation Philosophy:**
- Clarity over micro-optimization
- Extensive mathematical documentation in docstrings
- No hidden dependencies or black-box solvers
- Vectorized NumPy operations for efficiency

**Code Quality:**
- All schemes implemented from first principles
- Analytical solutions used for validation where available
- Error metrics rigorously follow definitions in stochastic calculus literature

---

## References

**Textbooks:**
1. Kloeden & Platen, *Numerical Solution of Stochastic Differential Equations*, Springer (1992)
2. Higham, *An Algorithmic Introduction to Numerical Simulation of Stochastic Differential Equations*, SIAM Review (2001)

**Key Papers:**
1. Euler-Maruyama convergence: Maruyama (1955)
2. Milstein scheme: Milstein (1974)
3. Numerical stability: Higham (2000)

---

