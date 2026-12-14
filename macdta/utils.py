import numpy as np
from math import sqrt
from scipy import stats
import random
import torch
import os

device = torch.device('cuda:0')


def calculate_metrics_and_return(Y, P):
    cindex = get_ci(Y, P)
    rm2 = get_rm2(Y, P)  # DeepDTA
    mse = get_mse(Y, P)
    pearson = get_pearson(Y, P)
    spearman = get_spearman(Y, P)

    return cindex, rm2, mse, pearson, spearman


def predicting(model, loader):
    model.eval()
    total_preds = torch.Tensor()
    total_labels = torch.Tensor()
    print('Predicting affinities for {} samples...'.format(len(loader.dataset)))
    with torch.no_grad():
        for data in loader:
            data = [data.to(device) for data in data]
            data, stru_d, stru_p = data
            output, _ = model(data, stru_d, stru_p)
            total_preds = torch.cat((total_preds, output.cpu()), 0)
            total_labels = torch.cat((total_labels, data.y.view(-1, 1).cpu()), 0)
    return total_labels.numpy().flatten(), total_preds.numpy().flatten()


def get_ci(y, f):
    """Concordance Index — vectorised via sampling for large inputs."""
    y = np.asarray(y, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)

    n = len(y)
    if n < 2:
        return 0.0

    MAX_PAIRS = 5_000_000
    if n * (n - 1) // 2 <= MAX_PAIRS:
        idx_i, idx_j = np.triu_indices(n, k=1)
    else:
        rng = np.random.RandomState(42)
        idx_i = rng.randint(0, n, size=MAX_PAIRS)
        idx_j = rng.randint(0, n, size=MAX_PAIRS)
        mask = idx_i != idx_j
        idx_i, idx_j = idx_i[mask], idx_j[mask]

    dy = y[idx_i] - y[idx_j]
    df = f[idx_i] - f[idx_j]

    valid = dy != 0
    dy = dy[valid]
    df = df[valid]

    if len(dy) == 0:
        return 0.0

    concordant = np.sign(dy) == np.sign(df)
    tied_pred = df == 0
    ci = (concordant.sum() + 0.5 * tied_pred.sum()) / len(dy)
    return float(ci)


def seed_torch(seed=123):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def r_squared_error(y_obs, y_pred):
    y_obs = np.array(y_obs)
    y_pred = np.array(y_pred)
    y_obs_mean = [np.mean(y_obs) for y in y_obs]
    y_pred_mean = [np.mean(y_pred) for y in y_pred]

    mult = sum((y_pred - y_pred_mean) * (y_obs - y_obs_mean))
    mult = mult * mult

    y_obs_sq = sum((y_obs - y_obs_mean) * (y_obs - y_obs_mean))
    y_pred_sq = sum((y_pred - y_pred_mean) * (y_pred - y_pred_mean))

    return mult / float(y_obs_sq * y_pred_sq)


def get_k(y_obs, y_pred):
    y_obs = np.array(y_obs)
    y_pred = np.array(y_pred)

    return sum(y_obs * y_pred) / float(sum(y_pred * y_pred))


def squared_error_zero(y_obs, y_pred):
    k = get_k(y_obs, y_pred)

    y_obs = np.array(y_obs)
    y_pred = np.array(y_pred)
    y_obs_mean = [np.mean(y_obs) for y in y_obs]
    upp = sum((y_obs - (k * y_pred)) * (y_obs - (k * y_pred)))
    down = sum((y_obs - y_obs_mean) * (y_obs - y_obs_mean))

    return 1 - (upp / float(down))


def get_rm2(ys_orig, ys_line):
    r2 = r_squared_error(ys_orig, ys_line)
    r02 = squared_error_zero(ys_orig, ys_line)

    return r2 * (1 - np.sqrt(np.absolute((r2 * r2) - (r02 * r02))))


def get_mse(y, f):
    mse = ((y - f) ** 2).mean(axis=0)
    return mse


def get_pearson(y, f):
    rp = np.corrcoef(y, f)[0, 1]
    return rp


def get_spearman(y, f):
    rs = stats.spearmanr(y, f)[0]
    return rs
