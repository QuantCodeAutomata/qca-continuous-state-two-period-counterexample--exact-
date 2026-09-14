"""
Run Experiment 1: Continuous-State Two-Period Dynamic Arbitrage Counterexample.

Executes the full symbolic and numerical verification, saves plots to results/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.exp1_continuous_state import run_experiment, plot_results

if __name__ == "__main__":
    results = run_experiment()
    plot_results(results, output_dir=Path("results"))
