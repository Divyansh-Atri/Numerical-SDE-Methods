#!/usr/bin/env python3
"""
Master script to generate all Jupyter notebooks for the SDE project.
"""

import subprocess
import sys

def run_script(script_name):
    """Run a Python script and handle errors."""
    print(f"\n{'='*70}")
    print(f"Running {script_name}...")
    print('='*70)
    
    try:
        result = subprocess.run([sys.executable, script_name], 
                              check=True, 
                              capture_output=True, 
                              text=True)
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"ERROR in {script_name}:")
        print(e.stderr)
        return False


def main():
    """Generate all notebooks."""
    print("""

  Numerical Methods for SDEs - Notebook Generator                
  Creating comprehensive Jupyter notebooks...                     

    """)
    
    scripts = [
        'generate_notebooks_part1.py',
        'generate_notebooks_part2.py',
        'generate_notebooks_part3.py',
        'generate_tests.py'
    ]
    
    success_count = 0
    for script in scripts:
        if run_script(script):
            success_count += 1
        else:
            print(f"\n Failed to run {script}")
            return 1
    
    if success_count == len(scripts):
        print(f"""
\n{'='*70}
 SUCCESS! All notebooks generated successfully!
{'='*70}

Created notebooks:
   notebooks/01_brownian_motion.ipynb
   notebooks/02_euler_maruyama.ipynb
   notebooks/03_milstein_scheme.ipynb
   notebooks/04_convergence_analysis.ipynb
   notebooks/05_stability_and_stiff_sdes.ipynb
   notebooks/06_summary_and_insights.ipynb
   tests/sanity_checks.ipynb

Next steps:
  1. Install dependencies: pip install -r requirements.txt
  2. Launch Jupyter: jupyter notebook
  3. Navigate to notebooks/ and run in sequence
  4. Verify with tests/sanity_checks.ipynb

{'='*70}
        """)
        return 0
    else:
        print(f"\n Some scripts failed. Check errors above.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
