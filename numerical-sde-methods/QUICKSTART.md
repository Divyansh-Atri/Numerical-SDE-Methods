# Quick Start Guide

## Installation

### 1. Prerequisites

- Python 3.8 or higher
- pip package manager

### 2. Setup Virtual Environment (Recommended)

```bash
# Navigate to project directory
cd numerical-sde-methods

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- NumPy (numerical computing)
- SciPy (scientific computing)
- Matplotlib (plotting)
- Seaborn (enhanced visualization)
- Jupyter (notebook interface)

### 4. Launch Jupyter

```bash
jupyter notebook
```

This will open Jupyter in your browser at `http://localhost:8888`

---

## Running the Notebooks

### Execution Order

Execute notebooks in sequence:

1. **`01_brownian_motion.ipynb`** — Foundation of stochastic calculus
2. **`02_euler_maruyama.ipynb`** — Basic SDE numerical method
3. **`03_milstein_scheme.ipynb`** — Improved strong convergence
4. **`04_convergence_analysis.ipynb`** — Rigorous convergence experiments
5. **`05_stability_and_stiff_sdes.ipynb`** — Stability and implicit methods
6. **`06_summary_and_insights.ipynb`** — Comprehensive summary

### Notebook Usage

Each notebook:
- Is self-contained (imports its own dependencies)
- Uses "Restart & Run All" compatible design
- Generates plots in the `plots/` directory
- Uses fixed random seeds for reproducibility

**Best Practice**: Select `Kernel → Restart & Run All` to ensure clean execution.

---

## Verification

### Run Sanity Checks

Before exploring the main notebooks, verify implementations:

```bash
# In Jupyter, open:
tests/sanity_checks.ipynb

# Or run from command line:
jupyter nbconvert --to notebook --execute tests/sanity_checks.ipynb
```

This tests:
- Brownian motion properties
- Analytical solution accuracy
- Convergence order verification
- Numerical stability

**Expected Result**: All tests should pass 

---

## Project Structure

```
numerical-sde-methods/

 README.md                          # Comprehensive project documentation
 QUICKSTART.md                      # This file
 requirements.txt                   # Python dependencies
 LICENSE                            # Usage license

 notebooks/                         # Main Jupyter notebooks (run in order)
    01_brownian_motion.ipynb
    02_euler_maruyama.ipynb
    03_milstein_scheme.ipynb
    04_convergence_analysis.ipynb
    05_stability_and_stiff_sdes.ipynb
    06_summary_and_insights.ipynb

 utils/                             # Shared Python modules
    __init__.py
    sde_definitions.py            # SDE drift/diffusion coefficients
    numerical_schemes.py          # Numerical methods implementations
    error_metrics.py              # Convergence analysis tools

 tests/
    sanity_checks.ipynb           # Verification tests

 plots/                             # Generated figures (auto-created)
```

---

## Common Issues & Solutions

### Issue: ModuleNotFoundError

**Solution**: Ensure you're in the project directory and virtual environment is activated:
```bash
cd numerical-sde-methods
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### Issue: Plots not saving

**Solution**: The `plots/` directory is created automatically. If issues persist:
```bash
mkdir -p plots
chmod 755 plots
```

### Issue: Jupyter kernel not found

**Solution**: Install IPython kernel in virtual environment:
```bash
pip install ipykernel
python -m ipykernel install --user --name=sde-env
```

Then select `sde-env` as kernel in Jupyter.

---

## Expected Runtime

Approximate execution time for each notebook (on modern laptop):

| Notebook | Runtime |
|----------|---------|
| 01_brownian_motion.ipynb | ~30 seconds |
| 02_euler_maruyama.ipynb | ~1 minute |
| 03_milstein_scheme.ipynb | ~2 minutes |
| 04_convergence_analysis.ipynb | ~5 minutes |
| 05_stability_and_stiff_sdes.ipynb | ~3 minutes |
| 06_summary_and_insights.ipynb | ~1 minute |
| **Total** | **~12 minutes** |

Note: Convergence analysis (notebook 04) is most computationally intensive due to ensemble simulations.

---

## Tips for Best Experience

1. **Run notebooks in order** — Each builds on previous concepts
2. **Read markdown cells carefully** — Mathematical explanations are detailed
3. **Experiment with parameters** — Modify SDE parameters to explore behavior
4. **Check plots directory** — All figures are saved for later reference
5. **Use "Restart & Run All"** — Ensures no hidden state between cells

---

## Next Steps After Completing Notebooks

### Explore Further

- Modify SDE parameters (μ, σ, θ, λ) to see different behaviors
- Implement additional SDEs (CIR, Heston, CEV models)
- Test higher-order schemes (Runge-Kutta order 3+)
- Apply to real financial data

### Read Theory

See `README.md` for recommended textbooks and papers

### Contribute

- Add new SDE models
- Implement additional numerical schemes
- Improve visualizations
- Extend to multi-dimensional SDEs

---

## Getting Help

If you encounter issues:

1. Check this QUICKSTART guide
2. Review notebook markdown cells for explanations
3. Consult `README.md` for theoretical background
4. Verify with `tests/sanity_checks.ipynb`

---

## Citation

If you use this work in research or publications:

```bibtex
@misc{atri2025sde,
  author = {Atri, Divyansh},
  title = {Numerical Methods for Stochastic Differential Equations: Theory and Experiments},
  year = {2025},
  url = {[Your repository URL]}
}
```

---

**Enjoy exploring numerical methods for SDEs! **
