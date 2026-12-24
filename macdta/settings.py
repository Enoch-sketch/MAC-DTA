"""Shared defaults for the benchmark and case studies."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 123


def run_dir(run):
    return ROOT / "outputs" / run / f"seed{SEED}"


def model_stem(run):
    return f"checkpoint_davis_seed{SEED}_{run}_s{SEED}"
