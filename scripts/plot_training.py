# re-plot training run from training_metrics.csv and episode_metrics.csv without re-training.

# usage: python scripts/plot_training.py --run-dir results/training/ppo/20260217_110800_pmf-check
#       python scripts/plot_training.py --run-dir results/training/lstm/20260217_110800_pmf-check
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_utils import load_results
from scripts.plot_utils import plot_all, plot_path_quality_ratio_heatmap


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-plot training run from training_metrics.csv")
    parser.add_argument("--run-dir", help="Path to training run directory")
    parser.add_argument(
        "run_dir_positional", nargs="?", metavar="RUN_DIR",
        help="Path to training run directory",
    )
    args = parser.parse_args()

    if (args.run_dir is None) == (args.run_dir_positional is None):
        parser.error("Specify the run directory exactly once, as --run-dir=RUN_DIR or RUN_DIR.")

    if args.run_dir is None:
        args.run_dir = args.run_dir_positional

    run_dir = Path(args.run_dir).expanduser().resolve()
    if not run_dir.exists():
        print(f"Error: Run directory does not exist: {run_dir}")
        return 1
    if not run_dir.is_dir():
        print(f"Error: Not a directory: {run_dir}")
        return 1

    print(f"[plot_training] Generating plots for run dir: {run_dir}")
    plot_all(run_dir)
    # results = load_results(run_dir)
    # plot_path_quality_ratio_heatmap(results.step_metrics, "tmp2.png")
    
    print("[plot_training] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
