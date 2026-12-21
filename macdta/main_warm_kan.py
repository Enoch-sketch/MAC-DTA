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
import pandas as pd
import torch
import torch.nn.functional as F
from checkpoint import read_checkpoint, save_checkpoint
from cliff_eval import evaluate_cliff
from cliff_loss import CliffPairDataset
from dataset import DTADataset
from network import PMHGT
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from utils import calculate_metrics_and_return, get_mse, predicting, seed_torch

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("MAC_DTA_DATA_ROOT", ROOT / "data/davis"))


def parse_args():
    parser = ArgumentParser(description="MAC-DTA training and evaluation")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--seed", type=int, default=123)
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
    parser.add_argument("--dataset", type=str, default="davis", choices=["davis"])
    parser.add_argument("--exp_name", type=str, default="mutlocal_v1")
    parser.add_argument("--no_cliff_loss", action="store_true", default=False)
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
    parser.add_argument("--eval_only", action="store_true", default=False)
    parser.add_argument(
        "--save_test_predictions",
        action="store_true",
        default=False,
        help="Save per-sample test predictions to CSV for downstream analysis",
    )
    # mutation local branch
    parser.add_argument(
        "--no_local_branch",
        action="store_true",
        default=False,
        help="Disable mutation-center local branch AND conditioned gating (ablation)",
    )
    parser.add_argument(
        "--local_k_hops",
        type=int,
        default=2,
        help="Neighborhood radius for local branch BFS (default 2)",
    )
    parser.add_argument(
        "--no_seq_mut_inject",
        action="store_true",
        default=False,
        help="Disable sequence mutation indicators.",
    )
    parser.add_argument(
        "--no_graph_mut_inject",
        action="store_true",
        default=False,
        help="Disable graph mutation indicators.",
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
        "--kd_noncliff_only",
        action="store_true",
        default=False,
        help="Exclude training pair endpoints from distillation.",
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
        "--pair_sampling",
        type=str,
        default="uniform",
        choices=["uniform", "gene_balanced", "hybrid"],
        help="Sampling strategy for cliff pair batches. "
        '"gene_balanced" samples genes uniformly before drawing pairs; '
        '"hybrid" mixes uniform and gene-balanced sampling.',
    )
    parser.add_argument(
        "--gene_balance_ratio",
        type=float,
        default=0.5,
        help="Only used when pair_sampling=hybrid. Probability of drawing "
        "a pair from gene-balanced sampling instead of uniform sampling.",
    )
    parser.add_argument(
        "--pair_reweight_alpha",
        type=float,
        default=0.0,
        help="Inverse-frequency reweighting strength for ranking loss. "
        "0=uniform weights, 0.5=inverse-sqrt frequency, 1.0=inverse frequency.",
    )
    parser.add_argument(
        "--pair_weight_cap",
        type=float,
        default=2.0,
        help="Maximum per-pair weight after normalization. "
        "Used to avoid over-amplifying ultra-rare genes.",
    )
    parser.add_argument(
        "--pair_density_weighting",
        type=str,
        default="none",
        choices=["none", "abs_delta", "signed_delta"],
        help="Density-aware weighting for continuous cliff magnitude. "
        '"abs_delta" reweights rare |delta_affinity| ranges; '
        '"signed_delta" reweights rare signed delta ranges.',
    )
    parser.add_argument(
        "--pair_density_alpha",
        type=float,
        default=0.0,
        help="Strength of density-aware weighting on pair loss. "
        "0=disabled; larger values emphasize rarer delta ranges.",
    )
    parser.add_argument(
        "--pair_density_bins",
        type=int,
        default=6,
        help="Number of histogram bins used for density-aware pair weighting.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs/mac_dta",
        help="Directory for checkpoints, logs, predictions, and results.",
    )
    parser.add_argument(
        "--ckpt_base_name",
        type=str,
        default=None,
        help="Optional checkpoint base filename. If omitted, uses "
        "checkpoint_<dataset>_seed<seed>_<exp_name>.",
    )
    parser.add_argument(
        "--csv_path", type=str, default=None, help="Optional explicit CSV path with split column."
    )
    parser.add_argument(
        "--trainable_modules",
        type=str,
        default="all",
        help="Comma-separated module prefixes to train, e.g. "
        '"mut_local,mut_gating,fusion_graph_seq,kan_head". '
        'Use "all" to train full model.',
    )
    parser.add_argument(
        "--max_train_batches",
        type=int,
        default=-1,
        help="If >0, limit number of train mini-batches per epoch for short runs.",
    )
    parser.add_argument("--checkpoint", type=Path, help="Exact file to evaluate")
    args = parser.parse_args()
    if args.checkpoint and not args.eval_only:
        parser.error("--checkpoint requires --eval_only")
    return args


class PairBatchIterator:
    """Iterator for cliff pairs with optional gene-balanced sampling and reweighting."""

    def __init__(
        self,
        cliff_dataset,
        batch_size=16,
        sampling="uniform",
        reweight_alpha=0.0,
        seed=123,
        gene_balance_ratio=0.5,
        weight_cap=2.0,
        density_weighting="none",
        density_alpha=0.0,
        density_bins=6,
    ):
        self.dataset = cliff_dataset
        self.batch_size = batch_size
        self.sampling = sampling
        self.gene_balance_ratio = gene_balance_ratio
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(self.dataset))
        self.pos = 0

        pairs_df = self.dataset.pairs.copy()
        if "base_gene" in pairs_df.columns:
            pair_genes = pairs_df["base_gene"].fillna("UNK").astype(str)
        else:
            pair_genes = pd.Series(["ALL"] * len(pairs_df))
        self.pair_genes = pair_genes.to_numpy()
        self.genes = sorted(pd.unique(self.pair_genes).tolist())
        self.gene_to_indices = {
            gene: np.flatnonzero(self.pair_genes == gene) for gene in self.genes
        }
        gene_counts = pd.Series(self.pair_genes).value_counts().to_dict()
        if reweight_alpha > 0:
            gene_weights = np.array(
                [(1.0 / (gene_counts[g] ** reweight_alpha)) for g in self.pair_genes],
                dtype=np.float32,
            )
            gene_weights /= gene_weights.mean()
        else:
            gene_weights = np.ones(len(self.pair_genes), dtype=np.float32)

        if density_alpha > 0 and density_weighting != "none":
            delta = (pairs_df.mut_affinity - pairs_df.wt_affinity).to_numpy(dtype=float)
            density_values = np.abs(delta) if density_weighting == "abs_delta" else delta
            hist_counts, bin_edges = np.histogram(density_values, bins=max(2, density_bins))
            hist_counts = np.maximum(hist_counts, 1)
            bin_ids = np.clip(
                np.digitize(density_values, bin_edges[1:-1], right=False), 0, len(hist_counts) - 1
            )
            density_weights = np.array(
                [(1.0 / (hist_counts[b] ** density_alpha)) for b in bin_ids], dtype=np.float32
            )
            density_weights /= density_weights.mean()
        else:
            density_weights = np.ones(len(self.pair_genes), dtype=np.float32)

        raw_weights = gene_weights * density_weights
        if "pair_base_weight" in pairs_df.columns:
            base_weights = pairs_df["pair_base_weight"].astype(float).to_numpy(dtype=np.float32)
            if base_weights.mean() > 0:
                base_weights = base_weights / base_weights.mean()
                raw_weights = raw_weights * base_weights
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

    def _sample_gene_balanced(self):
        if len(self.genes) <= 1:
            return None
        chosen_genes = self.rng.choice(self.genes, size=self.batch_size, replace=True)
        return np.array(
            [self.rng.choice(self.gene_to_indices[gene]) for gene in chosen_genes], dtype=np.int64
        )

    def _sample_uniform(self):
        if self.pos + self.batch_size > len(self.indices):
            self.rng.shuffle(self.indices)
            self.pos = 0
        batch_indices = self.indices[self.pos : self.pos + self.batch_size]
        self.pos += self.batch_size
        return batch_indices.astype(np.int64)

    def _sample_indices(self):
        if self.sampling == "gene_balanced":
            batch_indices = self._sample_gene_balanced()
            if batch_indices is not None:
                return batch_indices

        if self.sampling == "hybrid":
            if self.rng.random() < self.gene_balance_ratio:
                batch_indices = self._sample_gene_balanced()
                if batch_indices is not None:
                    return batch_indices

        return self._sample_uniform()

    def get_batch(self):
        batch_indices = self._sample_indices()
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
    """MarginRankingLoss with optional inverse-frequency pair weights."""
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


def apply_trainable_modules(model_obj, module_text: str):
    if module_text.strip().lower() == "all":
        return
    prefixes = tuple(p.strip() for p in module_text.split(",") if p.strip())
    names = dict(model_obj.named_parameters())
    if not prefixes or any(not any(n.startswith(p) for n in names) for p in prefixes):
        raise ValueError(f"Unmatched module prefix in {module_text!r}")
    for name, param in names.items():
        param.requires_grad_(name.startswith(prefixes))


def train(args, model, dataset, device, model_file_name, train_pair_csv, train_loader, val_loader):
    dataset_df = dataset.frame
    apply_trainable_modules(model, args.trainable_modules)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=1e-5, last_epoch=-1
    )

    best_mse = float("inf")
    best_epoch = -1
    no_improve_count = 0

    pairs = None
    if args.use_cliff_loss or (args.teacher_pred_file and args.kd_noncliff_only):
        pairs = CliffPairDataset(train_pair_csv, dataset, split="train")
    teacher_preds_tensor = None
    is_cliff_sample_tensor = None
    if args.teacher_pred_file:
        values = np.load(args.teacher_pred_file)
        if values.shape != (len(dataset_df),) or not np.array_equal(
            dataset_df.row_id, np.arange(len(dataset_df))
        ):
            raise ValueError("Expected one teacher value per observation in row_id order")
        teacher_preds_tensor = torch.tensor(values, dtype=torch.float32)
        if args.kd_noncliff_only:
            is_cliff_sample_tensor = torch.zeros(len(dataset_df), dtype=torch.bool)
            endpoints = pairs.pairs[["wt_idx", "mut_idx"]].to_numpy().ravel()
            is_cliff_sample_tensor[endpoints] = True
            print(f"KD excluded endpoints: {is_cliff_sample_tensor.sum().item()}")
    cliff_iter = None
    if args.use_cliff_loss:
        cliff_iter = PairBatchIterator(
            pairs,
            batch_size=args.cliff_batch_size,
            sampling=args.pair_sampling,
            reweight_alpha=args.pair_reweight_alpha,
            seed=args.seed,
            gene_balance_ratio=args.gene_balance_ratio,
            weight_cap=args.pair_weight_cap,
            density_weighting=args.pair_density_weighting,
            density_alpha=args.pair_density_alpha,
            density_bins=args.pair_density_bins,
        )
        print(
            f"Cliff loss enabled: {len(pairs)} train pairs, "
            f"lambda={args.cliff_lambda}, margin={args.cliff_margin}, "
            f"warmup={args.cliff_warmup_epochs} epochs, "
            f"pair_sampling={args.pair_sampling}, "
            f"gene_balance_ratio={args.gene_balance_ratio}, "
            f"pair_reweight_alpha={args.pair_reweight_alpha}, "
            f"pair_weight_cap={args.pair_weight_cap}, "
            f"pair_density_weighting={args.pair_density_weighting}, "
            f"pair_density_alpha={args.pair_density_alpha}, "
            f"pair_density_bins={args.pair_density_bins}"
        )

    def train_one_epoch(epoch):
        model.train()
        loss_fn = torch.nn.MSELoss()
        total_mse_loss = 0
        total_kd_loss = 0
        total_kd_valid_samples = 0  # number of samples that actually enter KD loss
        total_cliff_loss = 0

        use_cliff = cliff_iter is not None and epoch >= args.cliff_warmup_epochs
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

            if hasattr(stru_p, "local_mask") and stru_p.local_mask.any():
                mutant_graph_ids = stru_p.batch[stru_p.local_mask].unique()
                total_mutant_samples += len(mutant_graph_ids)
            total_samples += len(data_batch.sm)

            # Distill only from available teacher predictions on eligible rows.
            if use_kd:
                batch_indices = data_batch.sample_idx.view(-1).long().cpu()
                teacher_targets = teacher_preds_tensor[batch_indices].to(device)

                valid_mask = torch.isfinite(teacher_targets)

                if args.kd_noncliff_only and is_cliff_sample_tensor is not None:
                    noncliff_mask = ~is_cliff_sample_tensor[batch_indices].to(device)
                    valid_mask = valid_mask & noncliff_mask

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
            save_checkpoint(model_file_name, model, args)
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

    if best_epoch < 1:
        raise RuntimeError("Training did not produce a valid checkpoint")
    return best_epoch


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = args.ckpt_base_name or f"checkpoint_{args.dataset}_seed{args.seed}_{args.exp_name}"
    model_file_name = args.checkpoint or (output_dir / f"{ckpt_name}.pt")
    if args.eval_only:
        ckpt_name = model_file_name.stem
        state, info = read_checkpoint(model_file_name)
        if "seed" in info and args.seed != info["seed"]:
            print(f"Using checkpoint seed {info['seed']} instead of requested seed {args.seed}")
        args.seed = info.get("seed", args.seed)
        args.exp_name = info.get("exp_name", args.exp_name)
        for key, value in info["model_options"].items():
            setattr(args, key, value)
    args.use_cliff_loss = not args.no_cliff_loss
    args.use_local_branch = not args.no_local_branch

    if args.cuda_device < 0:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device(f"cuda:{args.cuda_device}")
    else:
        raise RuntimeError("CUDA is not available but --cuda_device >= 0 was given.")
    seed = args.seed
    seed_torch(seed)
    print(f"Seed: {seed}, device: {device}")
    dataset = DTADataset(
        args.csv_path or DATA_ROOT / "observations.csv",
        DATA_ROOT,
        args.local_k_hops if args.use_local_branch else None,
    )
    model = PMHGT(
        use_local_branch=args.use_local_branch,
        seq_mut_inject=not args.no_seq_mut_inject,
        graph_mut_inject=not args.no_graph_mut_inject,
        residual_gate_scale=args.residual_gate_scale,
    ).to(device)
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

    if not args.eval_only:
        best_epoch = train(
            args,
            model,
            dataset,
            device,
            model_file_name,
            args.train_pair_csv or DATA_ROOT / "ranking_pairs.csv",
            loader("train"),
            loader("val"),
        )
        state, _ = read_checkpoint(model_file_name)
    print(f"Evaluating {model_file_name}")
    model.load_state_dict(state)
    G_test, P_test = predicting(model, loader("test"))
    cindex, rm2, mse, pearson, spearman = calculate_metrics_and_return(G_test, P_test)
    print(
        f"CI: {cindex:.4f}, RM2: {rm2:.4f}, MSE: {mse:.4f}, Pearson: {pearson:.4f}, Spearman: {spearman:.4f}"
    )

    cliff_results = evaluate_cliff(G_test, P_test, dataset_df, eval_pair_csv, split="test")

    if args.save_test_predictions:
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

    suffix = "evaluation" if args.eval_only else "results"
    results_path = os.path.join(output_dir, f"{ckpt_name}_{suffix}.txt")
    with open(results_path, "w") as f:
        f.write(f"Experiment: {args.exp_name}\n")
        f.write(f"Seed: {seed}\n")
        if not args.eval_only:
            f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"LocalBranch+Gating: {args.use_local_branch}, K-hops: {args.local_k_hops}\n")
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
