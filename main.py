#!/usr/bin/env python3
"""Single public entry point for MAC-DTA checks, training, and testing."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
MAIN_CONFIG = ROOT / "configs" / "mac_dta.json"
PATH_ARGUMENTS = {"csv_path", "teacher_pred_file", "train_pair_csv", "eval_pair_csv"}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def verify_repository(verbose: bool = True) -> list[str]:
    required = [
        "configs/mac_dta.json",
        "evaluate_pairs.py",
        "macdta/audited_multisites.json",
        "macdta/network.py",
        "macdta/checkpoint.py",
        "macdta/validation.py",
        "macdta/pool.py",
        "macdta/build_vocab.py",
        "macdta/macdta_multisite.py",
        "macdta/protein_token_alignment.py",
        "macdta/utils.py",
        "data/davis/quantitative_test_pairs.csv",
        "macdta/main_warm_kan.py",
        "macdta/model.py",
        "macdta/dataset.py",
        "macdta/mut_local.py",
        "macdta/cliff_loss.py",
        "macdta/cliff_eval.py",
        "data/davis/observations.csv",
        "data/davis/mutation_info.csv",
        "data/davis/cliff_pairs.csv",
        "data/davis/ranking_pairs.csv",
        "data/davis/unimol_compounds_davis_512.pt",
        "data/davis/teacher_predictions.npy",
        "data/davis/Vocab/smiles_vocab.pkl",
        "data/davis/Vocab/protein_vocab.pkl",
    ]
    errors = [f"missing: {item}" for item in required if not (ROOT / item).is_file()]

    graph_dir = ROOT / "data" / "davis" / "graphs_davis"
    graph_count = len(list(graph_dir.glob("*.pt"))) if graph_dir.is_dir() else 0
    if graph_count != 379:
        errors.append(f"expected 379 protein graph files, found {graph_count}")

    dataset_path = ROOT / "data" / "davis" / "observations.csv"
    if not errors:
        try:
            import numpy as np
            import pandas as pd

            from macdta.validation import validate_pairs

            data = dataset_path.parent
            frame = pd.read_csv(dataset_path)
            expected = {"train": 24077, "val": 2985, "test": 2994}
            if frame.split.value_counts(dropna=False).to_dict() != expected:
                errors.append("Unexpected Davis split counts")
            config = load_json(ROOT / "configs/mac_dta.json")
            if "seed" not in config or "arguments" not in config:
                errors.append("Invalid training configuration")
            if set(frame.uniprot) != {p.stem for p in graph_dir.glob("*.pt")}:
                errors.append("Protein graph names differ from observation accessions")
            if np.load(data / "teacher_predictions.npy", mmap_mode="r").shape != (len(frame),):
                errors.append("Invalid teacher prediction shape")
            for name, split in [
                ("ranking_pairs", "train"),
                ("quantitative_test_pairs", "test"),
                ("cliff_pairs", "test"),
            ]:
                pairs = pd.read_csv(data / f"{name}.csv")
                count = {"ranking_pairs": 647, "quantitative_test_pairs": 116, "cliff_pairs": 46}[
                    name
                ]
                if len(pairs) != count:
                    errors.append(f"Expected {count} rows in {name}")
                validate_pairs(frame, pairs, split)
                if split == "train" and len(set(pairs.wt_idx) | set(pairs.mut_idx)) != 866:
                    errors.append("Expected 866 training pair endpoints")
        except (ImportError, ValueError, KeyError, AttributeError, OSError) as exc:
            errors.append(str(exc))
    if verbose:
        status = "OK" if not errors else "FAILED"
        print(f"[repository check] {status}")
        for error in errors:
            print(f"  ERROR: {error}")
    return errors


def print_environment() -> None:
    package_names = (
        "torch",
        "torch-geometric",
        "numpy",
        "pandas",
        "scipy",
        "tqdm",
        "networkx",
        "xlrd",
    )
    print(f"Python: {sys.version.split()[0]} (repository target: 3.10)")
    for distribution in package_names:
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = "NOT INSTALLED"
        print(f"{distribution}: {version}")


def select_device(value: str) -> int:
    if value == "cpu":
        return -1
    if value != "auto":
        return int(value)
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed. See Requirements in README.md.") from exc
    return 0 if torch.cuda.is_available() else -1


def resolve_argument(key: str, value: Any) -> Any:
    if key in PATH_ARGUMENTS and value is not None:
        path = Path(str(value))
        return str(path if path.is_absolute() else (ROOT / path).resolve())
    return value


def build_command(
    config: dict[str, Any],
    experiment: str,
    seed: int,
    mode: str,
    device: int,
    checkpoint: Path | None,
    output_dir: Path | None,
    epochs: int | None,
    batch_size: int | None,
    num_workers: int | None,
    max_train_batches: int | None,
) -> list[str]:
    arguments = dict(config.get("arguments", {}))
    if epochs is not None:
        arguments["epochs"] = epochs
    if batch_size is not None:
        arguments["batch_size"] = batch_size
    if num_workers is not None:
        arguments["num_workers"] = num_workers
    if max_train_batches is not None:
        arguments["max_train_batches"] = max_train_batches

    command = [sys.executable, "-u", str(ROOT / "macdta" / "main_warm_kan.py")]
    command.extend(["--seed", str(seed), "--cuda_device", str(device)])
    command.extend(["--exp_name", f"{experiment}_s{seed}"])

    for key, raw_value in arguments.items():
        value = resolve_argument(key, raw_value)
        if value is None or value is False:
            continue
        flag = f"--{key}"
        if value is True:
            command.append(flag)
        else:
            command.extend([flag, str(value)])

    for flag in config.get("flags", []):
        command.append(flag if str(flag).startswith("--") else f"--{flag}")

    if mode == "test":
        if checkpoint is None:
            raise ValueError("--checkpoint is required for --mode test")
        checkpoint = checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        destination = (output_dir or checkpoint.parent).expanduser().resolve()
        command.extend(
            ["--eval_only", "--checkpoint", str(checkpoint), "--output_dir", str(destination)]
        )
    else:
        run_output = output_dir or (ROOT / "outputs" / experiment / f"seed{seed}")
        run_output = run_output.expanduser().resolve()
        command.extend(["--output_dir", str(run_output)])

    return command


def run_command(command: list[str], dry_run: bool) -> int:
    print(f"[command] {shlex.join(command)}")
    if dry_run:
        return 0
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check, train, or test MAC-DTA.")
    parser.add_argument(
        "--mode",
        choices=["check", "train", "test"],
        default="train",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a visible device index")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--num-workers", type=int, default=None if sys.platform.startswith("linux") else 0
    )
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show-environment", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.show_environment:
        print_environment()
    if args.mode == "check":
        return 1 if verify_repository(verbose=True) else 0

    config = load_json(MAIN_CONFIG)
    if args.checkpoint and args.mode != "test":
        raise ValueError("--checkpoint requires --mode test")
    device = select_device(args.device)
    command = build_command(
        config=config,
        experiment="mac_dta",
        seed=args.seed if args.seed is not None else config["seed"],
        mode=args.mode,
        device=device,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_train_batches=args.max_train_batches,
    )
    return run_command(command, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
