"""Validate observation references before using them as positional indices."""

import numpy as np
import pandas as pd


def validate_pairs(frame, pairs, split):
    if not np.array_equal(frame.row_id, np.arange(len(frame))):
        raise ValueError("Observation row_id must match CSV order")
    if pairs.empty or not pairs.pair_split.eq(split).all():
        raise ValueError(f"Expected nonempty {split} pairs")
    for side in ("wt", "mut"):
        idx = pairs[side + "_idx"]
        if not pd.api.types.is_integer_dtype(idx) or not idx.between(0, len(frame) - 1).all():
            raise ValueError(f"Invalid {side} observation index")
        rows = frame.iloc[idx.to_numpy()]
        if not rows.split.eq(split).all():
            raise ValueError(f"{side} endpoint outside {split} split")
        for column, key in (
            ("target_key", side + "_target_key"),
            ("compound_iso_smiles", "drug_smiles"),
        ):
            if key in pairs and not np.array_equal(rows[column], pairs[key]):
                raise ValueError(f"Pair {key} differs from observations")
        if not np.allclose(rows.affinity, pairs[side + "_affinity"]):
            raise ValueError(f"{side} labels differ from observations")
    if "delta_true" in pairs and not np.allclose(
        pairs.mut_affinity - pairs.wt_affinity, pairs.delta_true
    ):
        raise ValueError("Expected mutant minus WT for delta_true")
