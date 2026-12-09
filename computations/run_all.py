#!/usr/bin/env python3
"""Run the complete reproducible computation pipeline."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "01_scalar_baseline.py",
    "02_two_community.py",
    "03_cusp_scaling.py",
    "04_multicommunity.py",
    "05_cusp_genericity.py",
    "06_equitable_reduction.py",
    "07_symbolic_asymptotics.py",
    "08_weak_coupling_check.py",
    "10_nearly_decomposable.py",
    "11_hysteresis.py",
    "12_asymmetric_cusps.py",
    "13_multistart_counts.py",
    "04_multicommunity.py",
    "14_stability_criteria.py",
    "15_sweep_robustness.py",
    "16_plateau_states.py",
    "17_cusp_acceptance.py",
    "18_cusp_highprecision.py",
]


def main() -> None:
    for script in SCRIPTS:
        path = ROOT / "scripts" / script
        print(f"\n=== Running {script} ===", flush=True)
        subprocess.run([sys.executable, str(path)], cwd=ROOT.parent, check=True)
    print("\nAll computations completed successfully.")


if __name__ == "__main__":
    main()
