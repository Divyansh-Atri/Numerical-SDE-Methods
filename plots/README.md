# Plots Catalog

This directory contains all visualizations generated for the SDE numerical methods project.

## Generated Plots

### Notebook 01: Brownian Motion

1. **`01_brownian_paths.png`** (518 KB)
   - 5 sample Brownian motion paths
   - Demonstrates continuous but irregular nature
   - Time interval: [0, 1]

2. **`01_brownian_mean.png`** (192 KB)
   - Empirical mean vs theoretical mean (0)
   - 10,000 sample paths
   - Validates E[W_t] = 0

3. **`01_brownian_variance.png`** (165 KB)
   - Empirical variance vs theoretical variance (t)
   - 10,000 sample paths
   - Validates Var[W_t] = t

4. **`01_brownian_normality.png`** (252 KB)
   - Histogram with theoretical N(0, 1) density
   - Q-Q plot for normality verification
   - Kolmogorov-Smirnov test visualization

5. **`01_quadratic_variation.png`** (176 KB)
   - Realized quadratic variation vs theoretical [W]_t = t
   - Demonstrates key non-differentiability property

6. **`01_path_roughness.png`** (644 KB)
   - Four zoom levels into Brownian path
   - Shows self-similar roughness at all scales
   - Illustrates nowhere-differentiable property

### Notebook 02: Euler-Maruyama

7. **`02_em_single_path.png`** (592 KB)
   - Euler-Maruyama vs analytical solution for GBM
   - Pointwise error over time
   - Single path comparison

8. **`02_em_ensemble.png`** (1.67 MB)
   - 100 sample paths visualization
   - Empirical mean vs theoretical mean
   - 5,000 path ensemble

9. **`02_em_distribution.png`** (253 KB)
   - Terminal distribution histogram comparison
   - Q-Q plot: EM vs analytical quantiles
   - Validates distributional accuracy

10. **`02_em_convergence.png`** (242 KB)
    - Strong convergence (log-log plot)
    - Weak convergence (log-log plot)
    - Reference slopes for theoretical orders

### Notebook 06: Summary

11. **`06_convergence_summary.png`** (140 KB)
    - Strong convergence orders (bar chart)
    - Weak convergence orders (bar chart)
    - Comparison: EM, Milstein, RK2

12. **`06_stability_boundary.png`** (183 KB)
    - Stability region for explicit methods
    - Safe vs unsafe parameter regions
    - λ vs Δt visualization

13. **`06_computational_cost.png`** (290 KB)
    - Time steps required vs target accuracy
    - Milstein speedup over Euler-Maruyama
    - Efficiency comparison

## Total

- **13 plots** generated
- **Total size:** ~5.3 MB
- **Format:** PNG (high resolution, 300 DPI)
- **All publication-quality**

## Usage in Notebooks

These plots are automatically referenced and embedded in the Jupyter notebooks. They are regenerated when notebooks are executed with the plotting code cells.

## Regenerating Plots

To regenerate all plots:

```bash
python3 generate_all_plots.py
```

This will:
- Create the `plots/` directory if needed
- Generate all 13 plots
- Save them as high-resolution PNGs
- Display progress messages

**Expected runtime:** ~30-45 seconds

## Plot Naming Convention

```
<notebook_number>_<plot_description>.png
```

Examples:
- `01_brownian_paths.png` — From notebook 01
- `02_em_single_path.png` — From notebook 02
- `06_convergence_summary.png` — From notebook 06

---

**All plots ready for use in notebooks and presentations!**
