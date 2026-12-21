"""Evaluate the two paired panels and the individual inhibitor queries."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "macdta"))
from checkpoint import read_checkpoint
from dataset import DTADataset
from network import PMHGT
from torch_geometric.loader import DataLoader
from utils import predicting

from evaluate_pairs import metrics, read_predictions

inputs = root / "data/case_inputs"
out = root / "outputs/cases"


def summarize_panel(gene, frame, ck):
    pred = read_predictions(frame, ck.with_name(ck.stem + "_test_predictions.csv"), seed=123)
    panel = pd.read_csv(inputs / f"{gene}_pairs.csv")
    wi, mi = panel.wt_idx.to_numpy(), panel.mut_idx.to_numpy()
    wt, mt = frame.iloc[wi], frame.iloc[mi]
    if not np.array_equal(wt.reference_drug, mt.reference_drug):
        raise ValueError(f"{gene} panel contains mismatched drugs")
    if not (wt.split.eq("test").all() and mt.split.eq("test").all()):
        raise ValueError(f"{gene} panel contains a non-test endpoint")
    panel["reference_drug"] = wt.reference_drug.to_numpy()
    panel["wt_target"] = wt.target_key.to_numpy()
    panel["mut_target"] = mt.target_key.to_numpy()
    panel["wt_assay_limit"] = wt.assay_limit.to_numpy()
    panel["mut_assay_limit"] = mt.assay_limit.to_numpy()
    quantitative = ~(panel.wt_assay_limit | panel.mut_assay_limit)
    panel["observed_delta_pKd"] = mt.affinity.to_numpy() - wt.affinity.to_numpy()
    panel.loc[~quantitative, "observed_delta_pKd"] = np.nan
    panel["predicted_WT_pKd"] = pred[wi]
    panel["predicted_mutant_pKd"] = pred[mi]
    panel["predicted_delta_pKd"] = pred[mi] - pred[wi]
    quant = panel.loc[quantitative]
    if (len(panel), len(quant)) != {"ABL1": (56, 37), "FLT3": (40, 30)}[gene]:
        raise ValueError(f"Unexpected {gene} panel size")
    panel.to_csv(out / f"{gene}_pairs.csv", index=False)
    groups = {gene: quant, gene + " cliffs": quant[quant.observed_delta_pKd.abs() >= 0.5]}
    if gene == "ABL1":
        groups["ABL1 excluding T315I"] = quant[~quant.mut_target.str.contains("T315I")]
        groups["ABL1 excluding dasatinib"] = quant[quant.reference_drug != "Dasatinib"]
    for name, rows in groups.items():
        metrics(name, rows.observed_delta_pKd.to_numpy(), rows.predicted_delta_pKd.to_numpy())


def infer_queries(gene, data_root, frame, ck):
    if gene == "FLT3":
        q = pd.read_csv(inputs / "FLT3_queries.csv")
        panel = frame.loc[q.Davis_observation_row_id].copy()
        if not np.array_equal(panel.target_key, q.target_key):
            raise ValueError("FLT3 query targets differ from observations")
        panel["compound_iso_smiles"] = q.prediction_input_SMILES.to_numpy()
        panel["reference_drug"] = q.drug_label.to_numpy()
    else:
        panel = frame.loc[[29806, 27231, 1819, 13515]].copy()
        if panel.target_key.tolist() != ["ABL1", "ABL1(T315I)"] * 2:
            raise ValueError("Unexpected ABL1 query targets")

    out.mkdir(parents=True, exist_ok=True)
    query_csv = out / f"{gene}_inputs.csv"
    panel.to_csv(query_csv, index=False)
    state, info = read_checkpoint(ck)
    if info.get("seed", 123) != 123:
        raise ValueError(f"Expected seed 123 for {gene} checkpoint")
    options = info["model_options"]
    local = not options.get("no_local_branch", False)
    ds = DTADataset(query_csv, data_root, options.get("local_k_hops", 2) if local else None)
    model = PMHGT(
        use_local_branch=local,
        seq_mut_inject=not options.get("no_seq_mut_inject", False),
        graph_mut_inject=not options.get("no_graph_mut_inject", False),
        residual_gate_scale=options.get("residual_gate_scale", 1.0 if gene == "FLT3" else 0.1),
    )
    model.load_state_dict(state)
    loader = DataLoader(ds, batch_size=len(panel), shuffle=False)
    labels, preds = predicting(model, loader)
    if not np.allclose(labels, panel.affinity) or not np.isfinite(preds).all():
        raise ValueError(f"{gene} query labels or predictions failed validation")
    results = panel[
        [
            "row_id",
            "reference_drug",
            "target_key",
            "split",
            "raw_Kd_nM",
            "assay_limit",
            "compound_iso_smiles",
        ]
    ].copy()
    results["prediction_pKd"] = preds
    wt = results[results.target_key.eq(gene)].set_index("reference_drug").prediction_pKd
    results["predicted_delta_pKd"] = results.prediction_pKd - results.reference_drug.map(wt)
    results.to_csv(out / f"{gene}_queries.csv", index=False)
    print(gene, len(results), "query predictions saved in", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gene", choices=["ABL1", "FLT3"], help="Only evaluate this panel")
    args = parser.parse_args()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for gene, run in [("ABL1", "mac_dta"), ("FLT3", "flt3")]:
        if args.gene and gene != args.gene:
            continue
        folder = root / "outputs" / run / "seed123"
        checkpoint = folder / f"checkpoint_davis_seed123_{run}_s123.pt"
        if (
            not checkpoint.is_file()
            or not checkpoint.with_name(checkpoint.stem + "_test_predictions.csv").is_file()
        ):
            script = "main.py" if gene == "ABL1" else "cases/train_flt3.py"
            raise FileNotFoundError(
                f"{gene} needs checkpoint and test predictions. Run python {script} first."
            )
        data = root / "data/davis" if gene == "ABL1" else folder / "data"
        frame = pd.read_csv(data / "observations.csv")
        summarize_panel(gene, frame, checkpoint)
        infer_queries(gene, data, frame, checkpoint)
