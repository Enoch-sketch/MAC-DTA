"""Evaluate the two paired panels and the individual inhibitor queries."""
import os
import runpy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "macdta"))
from evaluate_pairs import metrics, read_predictions

inputs = root / "data/case_inputs"
out = root / "outputs/cases"
out.mkdir(parents=True, exist_ok=True)
entry = root / "macdta/main_warm_kan.py"


def summarize_panel(gene, frame, ck):
    pred = read_predictions(frame, ck.with_name(ck.stem + "_test_predictions.csv"))
    panel = pd.read_csv(inputs / f"{gene}_pairs.csv")
    wi, mi = panel.wt_idx.to_numpy(), panel.mut_idx.to_numpy()
    wt, mt = frame.iloc[wi], frame.iloc[mi]
    assert np.array_equal(wt.reference_drug, mt.reference_drug)
    assert wt.split.eq("test").all() and mt.split.eq("test").all()
    panel["reference_drug"] = wt.reference_drug.to_numpy()
    panel["wt_target"] = wt.target_key.to_numpy()
    panel["mut_target"] = mt.target_key.to_numpy()
    panel["wt_assay_limit"] = wt.assay_limit.to_numpy()
    panel["mut_assay_limit"] = mt.assay_limit.to_numpy()
    quantitative = ~(panel.wt_assay_limit | panel.mut_assay_limit)
    panel["observed_delta_pKd"] = (mt.affinity.to_numpy() - wt.affinity.to_numpy())
    panel.loc[~quantitative, "observed_delta_pKd"] = np.nan
    panel["predicted_WT_pKd"] = pred[wi]
    panel["predicted_mutant_pKd"] = pred[mi]
    panel["predicted_delta_pKd"] = pred[mi] - pred[wi]
    panel.to_csv(out / f"{gene}_pairs.csv", index=False)
    quant = panel.loc[quantitative]
    assert (len(panel), len(quant)) == {"ABL1": (56, 37), "FLT3": (40, 30)}[gene]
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
        assert np.array_equal(panel.target_key, q.target_key)
        panel["compound_iso_smiles"] = q.prediction_input_SMILES.to_numpy()
        panel["reference_drug"] = q.drug_label.to_numpy()
    else:
        panel = frame.loc[[29806, 27231, 1819, 13515]].copy()
        assert panel.target_key.tolist() == ["ABL1", "ABL1(T315I)"] * 2

    # Use the training entry point's dataset and network initialization.
    query_csv = out / f"{gene}_inputs.csv"
    panel.to_csv(query_csv, index=False)
    os.environ["MAC_DTA_DATA_ROOT"] = str(data_root)
    sys.argv = [str(entry), "--seed", "123", "--cuda_device", "-1", "--num_workers", "0",
                "--output_dir", str(out), "--csv_path", str(query_csv)]
    if gene == "FLT3":
        sys.argv.extend(["--residual_gate_scale", "1.0", "--batch_size", "32"])
    ns = runpy.run_path(str(entry), run_name="case_inference")
    model, ds = ns["model"], ns["dataset"]
    assert len(ds) == len(panel)
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    loader = ns["DataLoader"](ds, batch_size=len(panel), shuffle=False, num_workers=0)
    labels, preds = ns["predicting"](model, loader)
    assert np.allclose(labels, panel.affinity) and np.isfinite(preds).all()
    results = panel[["row_id", "reference_drug", "target_key", "split", "raw_Kd_nM",
                     "assay_limit", "compound_iso_smiles"]].copy()
    results["prediction_pKd"] = preds
    wt = results[results.target_key.eq(gene)].set_index("reference_drug").prediction_pKd
    results["predicted_delta_pKd"] = results.prediction_pKd - results.reference_drug.map(wt)
    results.to_csv(out / f"{gene}_queries.csv", index=False)
    print(gene, len(results), "query predictions saved in", out)


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for gene, run in [("ABL1", "mac_dta"), ("FLT3", "flt3")]:
        folder = root / "outputs" / run / "seed123"
        checkpoint = folder / f"checkpoint_davis_seed123_{run}_s123.pt"
        data = root / "data/davis" if gene == "ABL1" else folder / "data"
        frame = pd.read_csv(data / "observations.csv")
        summarize_panel(gene, frame, checkpoint)
        infer_queries(gene, data, frame, checkpoint)
