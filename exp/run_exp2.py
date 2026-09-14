"""
Run Experiment 2: Finite-State Counterexample I — Non-Martingale Posterior.

Executes the full exact rational arithmetic verification, saves plots to results/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.exp2_finite_state_1 import run_experiment, plot_results

if __name__ == "__main__":
    results = run_experiment()
    plot_results(results, output_dir=Path("results"))
