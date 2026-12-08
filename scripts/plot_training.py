# re-plot training run from training_metrics.csv and episode_metrics.csv without re-training.

# usage: python scripts/plot_training.py --run-dir results/training/ppo/20260217_110800_pmf-check
#       python scripts/plot_training.py --run-dir results/training/lstm/20260217_110800_pmf-check


from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.plot_utils import plot_all


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-plot training run from training_metrics.csv")
    parser.add_argument("--run-dir", required=True, help="Path to training run directory")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    if not run_dir.exists():
        print(f"Error: Run directory does not exist: {run_dir}")
        return 1
    if not run_dir.is_dir():
        print(f"Error: Not a directory: {run_dir}")
        return 1

    print(f"[plot_training] Generating plots for run dir: {run_dir}")
    plot_all(run_dir)
    print("[plot_training] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
