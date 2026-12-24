"""MAC-DTA training, validation, and test entry point.

The model combines the PMHGT multimodal backbone with mutation indicators,
a mutation-centred local graph branch, pairwise ranking supervision, KD Guard,
and a KAN prediction head. Data paths are resolved from the repository root so
the public package does not depend on machine-specific absolute paths.
"""

import os
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from checkpoint import save_checkpoint
from cliff_eval import evaluate_cliff
from cliff_loss import CliffPairDataset
from dataset import DTADataset
from network import PMHGT
from settings import ROOT, SEED, model_stem, run_dir
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from utils import calculate_metrics_and_return, get_mse, predicting, seed_torch

DATA_ROOT = Path(os.environ.get("MAC_DTA_DATA_ROOT", ROOT / "data/davis"))


def parse_args():
    parser = ArgumentParser(description="MAC-DTA training and evaluation")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument(
        "--cuda_device",
        type=int,
        default=0,
        help="Torch CUDA device index for this process, e.g. 0 when "
        "CUDA_VISIBLE_DEVICES is set to a single physical GPU, "
        "or the physical GPU index when CUDA_VISIBLE_DEVICES is unset.",
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Training DataLoader workers. Set to 0 in restricted "
        "environments that do not permit multiprocessing IPC. "
        "Validation/test use at most half this value.",
    )
    parser.add_argument("--run", choices=["mac_dta", "flt3"], default="mac_dta")
    parser.add_argument("--cliff_lambda", type=float, default=0.1)
    parser.add_argument("--cliff_margin", type=float, default=0.84)
    parser.add_argument("--cliff_batch_size", type=int, default=16)
    parser.add_argument("--cliff_warmup_epochs", type=int, default=3)
    parser.add_argument(
        "--cliff_rampup_epochs",
        type=int,
        default=20,
        help="Epochs to linearly ramp up cliff_lambda after warmup (0=instant full lambda)",
    )
    parser.add_argument("--cliff_freq", type=int, default=10)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument(
        "--local_k_hops",
        type=int,
        default=2,
        help="Neighborhood radius for local branch BFS (default 2)",
    )
    parser.add_argument(
        "--residual_gate_scale",
        type=float,
        default=0.1,
        help="Scale factor for residual mutation corrections (default 0.1, "
        "set higher to allow larger mutation-induced adjustments)",
    )
    # teacher distillation
    parser.add_argument(
        "--teacher_pred_file",
        type=str,
        default=None,
        help="Path to .npy file of pre-computed frozen-teacher predictions "
        "for ALL dataset samples, indexed by global dataset index. "
        "NaN entries are automatically "
        "skipped in the KD loss. Used for knowledge distillation.",
    )
    parser.add_argument(
        "--kd_lambda",
        type=float,
        default=0.3,
        help="Weight for teacher-distillation loss term (default 0.3). "
        "Only active when --teacher_pred_file is set.",
    )
    parser.add_argument(
        "--train_pair_csv",
        type=str,
        default=None,
        help="Optional pair-supervision CSV for training. "
        "Defaults to DATA_ROOT/ranking_pairs.csv. Can point to an augmented "
        "pair file containing near-cliff or mut-mut relations.",
    )
    parser.add_argument(
        "--eval_pair_csv",
        type=str,
        default=None,
        help="Optional pair CSV used only for test-time cliff evaluation. "
        "Defaults to DATA_ROOT/cliff_pairs.csv so evaluation protocol stays fixed.",
    )
    parser.add_argument(
        "--pair_weight_cap",
        type=float,
        default=2.0,
        help="Maximum per-pair weight after normalization.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory for checkpoints, logs, predictions, and results.",
    )
    parser.add_argument(
        "--csv_path", type=str, default=None, help="Optional explicit CSV path with split column."
    )
    parser.add_argument(
        "--max_train_batches",
        type=int,
        default=-1,
        help="If >0, limit number of train mini-batches per epoch for short runs.",
    )
    return parser.parse_args()


class PairBatchIterator:
    """Draw shuffled pairs with mean-one, capped weights."""

    def __init__(self, cliff_dataset, batch_size=16, weight_cap=2.0):
        self.dataset = cliff_dataset
        self.batch_size = batch_size
        self.rng = np.random.default_rng(SEED)
        self.indices = np.arange(len(self.dataset))
        self.pos = 0

        pairs = self.dataset.pairs
        raw_weights = np.ones(len(pairs), dtype=np.float32)
        if "pair_base_weight" in pairs:
            raw_weights = pairs["pair_base_weight"].to_numpy(dtype=np.float32, copy=True)
            if (
                not np.isfinite(raw_weights).all()
                or (raw_weights < 0).any()
                or not raw_weights.any()
            ):
                raise ValueError("Invalid pair weights")
            raw_weights /= raw_weights.mean()
        if 0 < weight_cap < 1:
            raise ValueError("A mean-one weight cap must be at least one")
        if weight_cap == 1:
            raw_weights.fill(1)
        elif weight_cap > 1 and raw_weights.max() > weight_cap:
            # Redistribute clipped mass only to entries still below the cap.
            free = np.ones(len(raw_weights), dtype=bool)
            while (raw_weights[free] > weight_cap).any():
                free &= raw_weights < weight_cap
                raw_weights[~free] = weight_cap
                if not free.any() or raw_weights[free].sum() <= 0:
                    raise ValueError("Cannot normalize capped pair weights")
                remaining = len(raw_weights) - (~free).sum() * weight_cap
                raw_weights[free] *= remaining / raw_weights[free].sum()
        self.pair_weights = raw_weights

        self.rng.shuffle(self.indices)

    def get_batch(self):
        if self.pos + self.batch_size > len(self.indices):
            self.rng.shuffle(self.indices)
            self.pos = 0
        batch_indices = self.indices[self.pos : self.pos + self.batch_size]
        self.pos += self.batch_size
        items = [self.dataset[int(i)] for i in batch_indices]

        from torch_geometric.data import Batch

        wt_data_list = [item[0] for item in items]
        wt_drug_list = [item[1] for item in items]
        wt_prot_list = [item[2] for item in items]
        mut_data_list = [item[3] for item in items]
        mut_drug_list = [item[4] for item in items]
        mut_prot_list = [item[5] for item in items]
        signs = torch.cat([item[6] for item in items])
        pair_weights = torch.tensor(self.pair_weights[batch_indices], dtype=torch.float32)

        wt_data = Batch.from_data_list(wt_data_list)
        wt_drug = Batch.from_data_list(wt_drug_list)
        wt_prot = Batch.from_data_list(wt_prot_list)
        mut_data = Batch.from_data_list(mut_data_list)
        mut_drug = Batch.from_data_list(mut_drug_list)
        mut_prot = Batch.from_data_list(mut_prot_list)
        return wt_data, wt_drug, wt_prot, mut_data, mut_drug, mut_prot, signs, pair_weights


def weighted_cliff_ranking_loss(model, cliff_batch, device, margin=0.5):
    """Compute the weighted pairwise margin ranking loss."""
    wt_data, wt_drug, wt_prot, mut_data, mut_drug, mut_prot, signs, pair_weights = cliff_batch

    wt_data = wt_data.to(device)
    wt_drug = wt_drug.to(device)
    wt_prot = wt_prot.to(device)
    mut_data = mut_data.to(device)
    mut_drug = mut_drug.to(device)
    mut_prot = mut_prot.to(device)
    signs = signs.to(device)
    pair_weights = pair_weights.to(device)

    pred_wt, _ = model(wt_data, wt_drug, wt_prot)
    pred_mut, _ = model(mut_data, mut_drug, mut_prot)
    pair_losses = F.margin_ranking_loss(
        pred_wt.view(-1), pred_mut.view(-1), signs, margin=margin, reduction="none"
    )
    return (pair_losses * pair_weights).mean()


def train(args, model, dataset, device, train_pair_csv, train_loader, val_loader):
    dataset_df = dataset.frame
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=1e-5, last_epoch=-1
    )

    best_mse = float("inf")
    best_epoch = -1
    best_state = None
    no_improve_count = 0

    pairs = CliffPairDataset(train_pair_csv, dataset, split="train")
    teacher_preds_tensor = None
    if args.teacher_pred_file:
        values = np.load(args.teacher_pred_file)
        if values.shape != (len(dataset_df),) or not np.array_equal(
            dataset_df.row_id, np.arange(len(dataset_df))
        ):
            raise ValueError("Expected one teacher value per observation in row_id order")
        teacher_preds_tensor = torch.tensor(values, dtype=torch.float32)
        is_cliff_sample_tensor = torch.zeros(len(dataset_df), dtype=torch.bool)
        endpoints = pairs.pairs[["wt_idx", "mut_idx"]].to_numpy().ravel()
        is_cliff_sample_tensor[endpoints] = True
        print(f"KD excluded endpoints: {is_cliff_sample_tensor.sum().item()}")
        teacher_preds_tensor[is_cliff_sample_tensor] = torch.nan

    cliff_iter = PairBatchIterator(pairs, args.cliff_batch_size, args.pair_weight_cap)

    def train_one_epoch(epoch):
        model.train()
        loss_fn = torch.nn.MSELoss()
        total_mse_loss = 0
        total_kd_loss = 0
        total_kd_valid_samples = 0  # number of samples that actually enter KD loss
        total_cliff_loss = 0

        use_cliff = epoch >= args.cliff_warmup_epochs
        if use_cliff and args.cliff_rampup_epochs > 0:
            ramp_progress = min(1.0, (epoch - args.cliff_warmup_epochs) / args.cliff_rampup_epochs)
            cur_lambda = args.cliff_lambda * ramp_progress
        else:
            cur_lambda = args.cliff_lambda if use_cliff else 0.0

        use_kd = teacher_preds_tensor is not None and args.kd_lambda > 0

        cliff_call_count = 0
        total_mutant_samples = 0
        total_samples = 0

        used_batches = 0
        for batch_idx, data in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
            if args.max_train_batches > 0 and batch_idx >= args.max_train_batches:
                break
            used_batches += 1
            data = [d.to(device) for d in data]
            data_batch, stru_d, stru_p = data
            optimizer.zero_grad()

            output, _ = model(data_batch, stru_d, stru_p)
            mse_loss = loss_fn(output.float(), data_batch.y.float().to(device))
            total_mse_loss += mse_loss.item()

            loss = mse_loss

            if stru_p.local_mask.any():
                mutant_graph_ids = stru_p.batch[stru_p.local_mask].unique()
                total_mutant_samples += len(mutant_graph_ids)
            total_samples += len(data_batch.sm)

            # Distill only from available teacher predictions on eligible rows.
            if use_kd:
                batch_indices = data_batch.sample_idx.view(-1).long().cpu()
                teacher_targets = teacher_preds_tensor[batch_indices].to(device)

                valid_mask = torch.isfinite(teacher_targets)

                if valid_mask.any():
                    kd_loss = F.mse_loss(
                        output[valid_mask].float(), teacher_targets[valid_mask].float()
                    )
                    loss = loss + args.kd_lambda * kd_loss
                    total_kd_loss += kd_loss.item()
                    total_kd_valid_samples += int(valid_mask.sum().item())

            # Cliff ranking loss
            if cur_lambda > 0 and (batch_idx % args.cliff_freq == 0):
                cliff_batch = cliff_iter.get_batch()
                rank_loss = weighted_cliff_ranking_loss(
                    model, cliff_batch, device, margin=args.cliff_margin
                )
                loss = loss + cur_lambda * rank_loss
                total_cliff_loss += rank_loss.item()
                cliff_call_count += 1

            loss.backward()
            optimizer.step()

        n_batches = max(1, used_batches)
        avg_mse = total_mse_loss / n_batches
        avg_kd = total_kd_loss / n_batches if use_kd else 0
        avg_cliff = total_cliff_loss / cliff_call_count if cliff_call_count > 0 else 0
        current_lr = optimizer.param_groups[0]["lr"]
        mutant_ratio = total_mutant_samples / total_samples if total_samples > 0 else 0
        kd_coverage = (
            total_kd_valid_samples / total_samples if (use_kd and total_samples > 0) else 0
        )
        print(
            f"  MSE loss: {avg_mse:.4f}  lr: {current_lr:.6f}"
            f"  mutant_ratio={mutant_ratio:.3f} ({total_mutant_samples}/{total_samples})"
            + (
                f"  KD loss: {avg_kd:.4f} (lambda={args.kd_lambda:.2f},"
                f" kd_coverage={kd_coverage:.3f} [{total_kd_valid_samples}/{total_samples}])"
                if use_kd
                else ""
            )
            + (
                f"  Cliff loss: {avg_cliff:.4f} (lambda={cur_lambda:.3f}, calls={cliff_call_count})"
                if use_cliff
                else ""
            )
        )

    for epoch in range(args.epochs):
        train_one_epoch(epoch)

        G, P = predicting(model, val_loader)
        val1 = get_mse(G, P)

        if val1 < best_mse:
            best_mse = val1
            best_epoch = epoch + 1
            no_improve_count = 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            print(f"Validation MSE improved at epoch {best_epoch}: {best_mse:.4f}")
        else:
            no_improve_count += 1
            print(
                f"  val_mse={val1:.4f}, no improvement since epoch {best_epoch} "
                f"({no_improve_count}/{args.patience if args.patience > 0 else '∞'}); "
                f"best_val={best_mse:.4f}"
            )

        schedule.step()

        if args.patience > 0 and no_improve_count >= args.patience:
            print(
                f"\nEarly stopping triggered at epoch {epoch + 1} "
                f"(no improvement for {args.patience} epochs)"
            )
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model")
    model.load_state_dict(best_state)
    return best_epoch


def main():
    args = parse_args()
    output_dir = Path(args.output_dir) if args.output_dir else run_dir(args.run)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = model_stem(args.run)
    model_file_name = output_dir / f"{ckpt_name}.pt"

    if args.cuda_device < 0:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{args.cuda_device}")
    else:
        raise RuntimeError("CUDA is not available but --cuda_device >= 0 was given.")
    seed = SEED
    seed_torch(seed)
    print(f"Seed: {seed}, device: {device}")
    dataset = DTADataset(
        args.csv_path or DATA_ROOT / "observations.csv",
        DATA_ROOT,
        args.local_k_hops,
    )
    model = PMHGT(residual_gate_scale=args.residual_gate_scale).to(device)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    dataset_df = dataset.frame
    test_indices = dataset_df.index[dataset_df.split.eq("test")].tolist()
    eval_pair_csv = args.eval_pair_csv or DATA_ROOT / "cliff_pairs.csv"

    def loader(split):
        training = split == "train"
        workers = args.num_workers if training else args.num_workers // 2
        indices = dataset_df.index[dataset_df.split.eq(split)].tolist()
        return DataLoader(
            torch.utils.data.Subset(dataset, indices),
            batch_size=args.batch_size,
            shuffle=training,
            num_workers=workers,
            persistent_workers=workers > 0,
        )

    best_epoch = train(
        args,
        model,
        dataset,
        device,
        args.train_pair_csv or DATA_ROOT / "ranking_pairs.csv",
        loader("train"),
        loader("val"),
    )
    save_checkpoint(model_file_name, model, args, seed=seed)
    print(f"Evaluating {model_file_name}")
    G_test, P_test = predicting(model, loader("test"))
    cindex, rm2, mse, pearson, spearman = calculate_metrics_and_return(G_test, P_test)
    print(
        f"CI: {cindex:.4f}, RM2: {rm2:.4f}, MSE: {mse:.4f}, Pearson: {pearson:.4f}, Spearman: {spearman:.4f}"
    )

    cliff_results = evaluate_cliff(G_test, P_test, dataset_df, eval_pair_csv, split="test")

    test_meta = dataset_df.iloc[test_indices].copy().reset_index(drop=True)
    pred_df = test_meta[
        ["row_id", "compound_iso_smiles", "target_key", "uniprot", "split", "affinity"]
    ].copy()
    pred_df["prediction"] = P_test
    pred_df["label"] = G_test
    pred_df["seed"] = seed
    pred_path = os.path.join(output_dir, f"{ckpt_name}_test_predictions.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"Test predictions saved to {pred_path}")

    results_path = output_dir / f"{ckpt_name}_results.txt"
    with open(results_path, "w") as f:
        f.write(f"Experiment: {args.run}_s{seed}\n")
        f.write(f"Seed: {seed}\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"K-hops: {args.local_k_hops}\n")
        f.write(
            f"CI: {cindex:.4f}, RM2: {rm2:.4f}, MSE: {mse:.4f}, "
            f"Pearson: {pearson:.4f}, Spearman: {spearman:.4f}\n"
        )
        if cliff_results:
            for k, v in cliff_results.items():
                f.write(f"{k}: {v}\n")
        f.write(f"\nArgs: {vars(args)}\n")
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
