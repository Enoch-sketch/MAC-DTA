import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from macdta.settings import ROOT, SEED, model_stem, run_dir
from macdta.validation import validate_pairs

DATA = ROOT / "data/davis"


def read_predictions(d, file):
    pred = pd.read_csv(file)
    ix = np.flatnonzero(d.split.eq("test"))
    test = d.iloc[ix].reset_index(drop=True)
    if not np.array_equal(d.row_id, np.arange(len(d))) or len(pred) != len(test) or not len(test):
        raise ValueError("Observation order or prediction count mismatch")
    for col in ["compound_iso_smiles", "target_key", "split"]:
        if not pred[col].equals(test[col]):
            raise ValueError(f"Prediction rows do not match {col}")
    if "row_id" in pred and not pred.row_id.equals(test.row_id):
        raise ValueError("Prediction row_id mismatch")
    if "seed" not in pred or not pred.seed.eq(SEED).all():
        raise ValueError(f"Prediction seed does not match {SEED}")
    if not np.allclose(pred.affinity, test.affinity) or not np.isfinite(pred.prediction).all():
        raise ValueError("Invalid prediction labels or values")
    print(f"Evaluating {file} (seed {pred.seed.iloc[0]})")
    values = np.full(len(d), np.nan)
    values[ix] = pred.prediction
    return values


def metrics(name, y, delta):
    err = delta - y
    hit = 100 * np.sum(delta * y > 0) / np.sum(y != 0)
    print(
        name,
        dict(
            n=len(y),
            MAE=np.mean(abs(err)),
            RMSE=np.sqrt(np.mean(err**2)),
            Pearson=pearsonr(y, delta)[0],
            Spearman=spearmanr(y, delta)[0],
            direction_n=np.sum(y != 0),
            direction_percent=hit,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate paired predictions from one Davis run.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--output-dir", type=Path)
    source.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    path = args.predictions
    if path is None:
        folder = args.output_dir or run_dir("mac_dta")
        path = folder / (model_stem("mac_dta") + "_test_predictions.csv")
    d = pd.read_csv(DATA / "observations.csv")
    pred = read_predictions(d, path)
    truth = d.affinity.to_numpy()
    for name in ["quantitative_test_pairs", "cliff_pairs"]:
        pairs = pd.read_csv(DATA / (name + ".csv"))
        validate_pairs(d, pairs, "test")
        wi, mi = pairs.wt_idx.to_numpy(), pairs.mut_idx.to_numpy()
        y = truth[mi] - truth[wi]
        delta = pred[mi] - pred[wi]
        metrics(name, y, delta)


if __name__ == "__main__":
    main()
