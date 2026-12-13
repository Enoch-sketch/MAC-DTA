from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/davis"


def read_predictions(d, file):
    pred = pd.read_csv(file)
    ix = np.flatnonzero(d.split.eq("test"))
    test = d.iloc[ix].reset_index(drop=True)
    assert np.array_equal(d.row_id, np.arange(len(d)))
    assert len(ix) == len(pred) == 2994
    for col in ["compound_iso_smiles", "target_key", "split"]:
        assert pred[col].equals(test[col]), col
    assert np.allclose(pred.affinity, test.affinity)
    pr = np.full(len(d), np.nan)
    pr[ix] = pred.prediction
    assert np.isfinite(pr[ix]).all()

    return pr


def metrics(name, y, delta):
    err = delta - y
    hit = 100 * np.sum(delta * y > 0) / np.sum(y != 0)
    print(name, dict(n=len(y), MAE=np.mean(abs(err)), RMSE=np.sqrt(np.mean(err**2)),
                     Pearson=pearsonr(y, delta)[0], Spearman=spearmanr(y, delta)[0],
                     direction_n=np.sum(y != 0), direction_percent=hit))


if __name__ == "__main__":
    d = pd.read_csv(DATA / "observations.csv")
    out = ROOT / "outputs/mac_dta/seed123"
    pred = read_predictions(d, out / "checkpoint_davis_seed123_mac_dta_s123_test_predictions.csv")
    truth = d.affinity.to_numpy()
    for name in ["quantitative_test_pairs", "cliff_pairs"]:
        pairs = pd.read_csv(DATA / (name + ".csv"))
        wi, mi = pairs.wt_idx.to_numpy(), pairs.mut_idx.to_numpy()
        y = truth[mi] - truth[wi]
        delta = pred[mi] - pred[wi]
        assert np.isfinite(delta).all() and np.allclose(y, pairs.delta_true)
        metrics(name, y, delta)
