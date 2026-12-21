"""Evaluate cliff endpoint errors and the direction of affinity changes."""

from math import sqrt

import numpy as np
import pandas as pd
from scipy import stats
from validation import validate_pairs


def evaluate_cliff(all_labels, all_preds, dataset_df, cliff_csv_path, split="test"):
    """Map observation IDs to prediction positions within the requested split."""
    cliff_df = pd.read_csv(cliff_csv_path)
    pairs = cliff_df[cliff_df["pair_split"] == split]

    validate_pairs(dataset_df, pairs, split)
    split_indices = np.flatnonzero(dataset_df.split.eq(split))
    if len(split_indices) != len(all_labels) or len(all_labels) != len(all_preds):
        raise ValueError(f"Wrong number of predictions for {split}")
    if (
        not np.allclose(all_labels, dataset_df.affinity.iloc[split_indices])
        or not np.isfinite(all_preds).all()
    ):
        raise ValueError(f"Misaligned labels or invalid predictions for {split}")
    positions = np.full(len(dataset_df), -1, dtype=int)
    positions[split_indices] = np.arange(len(split_indices))
    wt = positions[pairs.wt_idx.to_numpy()]
    mut = positions[pairs.mut_idx.to_numpy()]
    pred_wt, pred_mut = all_preds[wt], all_preds[mut]
    label_wt, label_mut = all_labels[wt], all_labels[mut]
    valid_pairs = len(pairs)

    cliff_preds = np.concatenate([pred_wt, pred_mut])
    cliff_labels = np.concatenate([label_wt, label_mut])
    cliff_rmse = sqrt(((cliff_labels - cliff_preds) ** 2).mean())

    all_rmse = sqrt(((all_labels - all_preds) ** 2).mean())

    delta_label = label_mut - label_wt
    delta_pred = pred_mut - pred_wt
    hits = int(np.sum(np.sign(delta_label) == np.sign(delta_pred)))
    hit_rate = hits / valid_pairs
    if np.std(delta_pred) > 1e-8:
        delta_corr = np.corrcoef(delta_label, delta_pred)[0, 1]
        delta_spearman = stats.spearmanr(delta_label, delta_pred)[0]
    else:
        delta_corr = 0.0
        delta_spearman = 0.0

    results = {
        "split": split,
        "n_cliff_pairs": valid_pairs,
        "general_rmse": all_rmse,
        "cliff_rmse": cliff_rmse,
        "rmse_gap": cliff_rmse - all_rmse,
        "cliff_hit_rate": hit_rate,
        "cliff_delta_pearson": delta_corr,
        "cliff_delta_spearman": delta_spearman,
    }

    print(f"\n{'=' * 50}")
    print(f"Cliff Evaluation ({split}, {valid_pairs} pairs)")
    print(f"{'=' * 50}")
    print(f"  General RMSE:        {all_rmse:.4f}")
    print(f"  Cliff RMSE:          {cliff_rmse:.4f}  (gap: {cliff_rmse - all_rmse:+.4f})")
    print(f"  Cliff Hit Rate:      {hit_rate:.4f}  ({hits}/{valid_pairs})")
    print(f"  Cliff ΔPred Pearson: {delta_corr:.4f}")
    print(f"  Cliff ΔPred Spearman:{delta_spearman:.4f}")
    print(f"{'=' * 50}\n")

    return results
