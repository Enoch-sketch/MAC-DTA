"""Matched endpoints and labels for pairwise ranking."""

import pandas as pd
import torch
from validation import validate_pairs


class CliffPairDataset:
    """Select pairs from one split and retain the global observation indices."""

    def __init__(self, cliff_csv_path, main_dataset, split="train"):
        cliff_df = pd.read_csv(cliff_csv_path)
        self.pairs = cliff_df[cliff_df["pair_split"] == split].reset_index(drop=True)
        validate_pairs(main_dataset.frame, self.pairs, split)
        self.main_dataset = main_dataset
        print(f"CliffPairDataset ({split}): {len(self.pairs)} pairs loaded")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        row = self.pairs.iloc[idx]
        wt_idx = int(row["wt_idx"])
        mut_idx = int(row["mut_idx"])

        wt_data, wt_drug, wt_prot = self.main_dataset[wt_idx]
        mut_data, mut_drug, mut_prot = self.main_dataset[mut_idx]

        sign = 1.0 if row["wt_affinity"] > row["mut_affinity"] else -1.0
        target_sign = torch.FloatTensor([sign])

        return (wt_data, wt_drug, wt_prot, mut_data, mut_drug, mut_prot, target_sign)
