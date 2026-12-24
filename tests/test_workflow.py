"""Regression tests for checkpoint migration, evaluation and model connectivity."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

import evaluate_pairs
import main

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "macdta"))
from checkpoint import read_checkpoint, save_checkpoint
from cliff_eval import evaluate_cliff
from dataset import DTADataset
import main_warm_kan as training
from network import PMHGT
from validation import validate_pairs


class EvaluationTests(unittest.TestCase):
    def test_training_and_evaluation_share_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["main.py", "--device", "cpu", "--output-dir", tmp]
            with patch.object(sys, "argv", argv), patch.object(main, "run_command") as run:
                main.main()
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--output_dir") + 1], str(Path(tmp).resolve()))
            with patch.object(sys, "argv", cmd[2:]):
                args = training.parse_args()
            self.assertEqual(args.run, "mac_dta")
            path = Path(tmp) / "checkpoint_davis_seed123_mac_dta_s123_test_predictions.csv"
            with (
                patch.object(sys, "argv", ["evaluate_pairs.py", "--output-dir", tmp]),
                patch.object(
                    evaluate_pairs, "read_predictions", side_effect=FileNotFoundError
                ) as read,
                self.assertRaises(FileNotFoundError),
            ):
                evaluate_pairs.main()
            self.assertEqual(read.call_args.args[1], path)

    def test_reject_wrong_seed_and_row(self):
        frame = pd.DataFrame(
            dict(
                row_id=[0],
                split=["test"],
                target_key=["a"],
                compound_iso_smiles=["C"],
                affinity=[5.0],
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pred.csv"
            frame.assign(seed=999, prediction=6.0).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "seed"):
                evaluate_pairs.read_predictions(frame, path)
            frame.assign(seed=123, prediction=6.0, row_id=1).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "row_id"):
                evaluate_pairs.read_predictions(frame, path)

    def test_pair_bounds_and_split(self):
        frame = pd.DataFrame(dict(row_id=[0, 1], split=["train", "test"], affinity=[5.0, 6.0]))
        pairs = pd.DataFrame(
            dict(
                pair_split=["train"], wt_idx=[0], wt_affinity=[5.0], mut_idx=[1], mut_affinity=[6.0]
            )
        )
        for idx in [-1, 1, 2]:
            with self.subTest(idx=idx), self.assertRaises(ValueError):
                validate_pairs(frame, pairs.assign(mut_idx=idx), "train")

    def test_cliff_hit_count_uses_integer_matches(self):
        frame = pd.DataFrame(
            dict(row_id=range(47), split="test", affinity=np.arange(47, dtype=float))
        )
        labels = frame.affinity.to_numpy()
        pred = labels.copy()
        pred[14:] *= -1
        pairs = pd.DataFrame(
            dict(
                wt_idx=0,
                mut_idx=range(1, 47),
                wt_affinity=0.0,
                mut_affinity=labels[1:],
                pair_split="test",
            )
        )
        output = io.StringIO()
        with patch("cliff_eval.pd.read_csv", return_value=pairs), redirect_stdout(output):
            result = evaluate_cliff(labels, pred, frame, "cliffs.csv")
        self.assertEqual(result["cliff_hit_rate"], 13 / 46)
        self.assertIn("(13/46)", output.getvalue())

    def test_weight_cap(self):
        class Pairs:
            pairs = pd.DataFrame({"pair_base_weight": [1, 1, 1, 20]})

            def __len__(self):
                return len(self.pairs)

        weights = training.PairBatchIterator(Pairs(), weight_cap=2).pair_weights
        np.testing.assert_allclose(weights, [2 / 3, 2 / 3, 2 / 3, 2])
        self.assertLessEqual(weights.max(), 2)
        self.assertAlmostEqual(float(weights.mean()), 1, places=6)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(3, torch.get_num_threads()))
        data = ROOT / "data/davis"
        ds = DTADataset(data / "observations.csv", data, k_hops=2)
        # WT, single-site, and two-site examples.
        cls.batch = next(iter(DataLoader([ds[i] for i in (0, 4, 78)], batch_size=3)))

    def test_all_default_parameters_connected(self):
        model = PMHGT()
        pred, _ = model(*self.batch)
        self.assertEqual(tuple(pred.shape), (3,))
        self.assertTrue(torch.isfinite(pred).all())
        pred.sum().backward()
        self.assertEqual([name for name, p in model.named_parameters() if p.grad is None], [])

    def test_new_checkpoint_preserves_inference_settings(self):
        from argparse import Namespace

        options = dict(residual_gate_scale=1.0, local_k_hops=2)
        args = Namespace(run="flt3", **options)
        model = PMHGT(residual_gate_scale=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "renamed.pth"
            save_checkpoint(path, model, args, seed=123)
            state, info = read_checkpoint(path)
            saved = torch.load(path, weights_only=True)
            self.assertEqual(set(saved), {"state_dict", "seed", "exp_name", "model_options"})
        self.assertEqual(info, dict(seed=123, exp_name="flt3_s123", model_options=options))
        model.load_state_dict(state)

    def test_best_epoch_uses_only_the_current_run(self):
        from types import SimpleNamespace

        data = ROOT / "data/davis"
        dataset = SimpleNamespace(frame=pd.read_csv(data / "observations.csv"))
        with patch.object(sys, "argv", ["train", "--epochs", "2"]):
            args = training.parse_args()
        model = PMHGT()
        snapshots = []

        def validate(current, _loader):
            snapshots.append(current.kan_head.kan.base_weight.detach().clone())
            return np.zeros(1), np.array([len(snapshots)])

        with (
            patch.object(training, "predicting", side_effect=validate),
            patch.object(torch, "load", side_effect=AssertionError("Unexpected weights read")),
            redirect_stdout(io.StringIO()),
        ):
            best = training.train(
                args, model, dataset, "cpu", data / "ranking_pairs.csv", [self.batch], []
            )
        self.assertEqual(best, 1)
        self.assertFalse(torch.equal(*snapshots))
        torch.testing.assert_close(model.kan_head.kan.base_weight, snapshots[0], rtol=0, atol=0)

    def test_legacy_loading_and_strictness(self):
        model = PMHGT(n_heads=4).eval()
        state = model.state_dict()
        legacy = {}
        for name, value in state.items():
            if name.startswith(("gcn_d.", "gcn_p.")):
                name = name.replace(".pool.seed", ".pool.pools.1.S")
                for part in ("fc_q", "fc_o", "ln0", "ln1", "layer_k", "layer_v"):
                    name = name.replace(f".pool.{part}.", f".pool.pools.1.mab.{part}.")
                for i in range(3):
                    name = name.replace(f".norms.{i}.", f".bn{i + 1}.")
                    if f".gin.{i}." in name:
                        legacy[name.replace(f".gin.{i}.", f".conv{i + 1}.")] = value
            legacy[name] = value
        legacy["gcn_p.pool.pools.0.S"] = torch.ones(1, 500, 512)
        legacy["mut_local.no_mut_token"] = torch.randn(256)
        legacy["out_fc1.bias"] = torch.randn(2048)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "checkpoint_davis_seed777_run.pth"
            torch.save(legacy, file)
            weights, info = read_checkpoint(file)
        self.assertEqual(info["seed"], 777)
        restored = PMHGT(n_heads=4).eval()
        restored.load_state_dict(weights)
        with torch.no_grad():
            torch.testing.assert_close(
                model(*self.batch)[0], restored(*self.batch)[0], rtol=0, atol=0
            )
        with self.assertRaises(RuntimeError):
            restored.load_state_dict({**weights, "unexpected": torch.zeros(1)})
        with self.assertRaisesRegex(ValueError, "aliases"):
            restored.load_state_dict({**weights, "gcn_p.conv1.nn.0.weight": torch.zeros(1)})
        del weights["kan_head.kan.base_weight"]
        with self.assertRaises(RuntimeError):
            restored.load_state_dict(weights)
