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
from main_warm_kan import PairBatchIterator
from network import PMHGT
from validation import validate_pairs


class EvaluationTests(unittest.TestCase):
    def test_requested_seed_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint_davis_seed999_mac_dta_s999_test_predictions.csv"
            with (
                patch.object(
                    sys, "argv", ["evaluate_pairs.py", "--output-dir", tmp, "--seed", "999"]
                ),
                patch.object(
                    evaluate_pairs, "read_predictions", side_effect=FileNotFoundError
                ) as read,
            ):
                with self.assertRaises(FileNotFoundError):
                    evaluate_pairs.main()
            self.assertEqual(read.call_args.args[1:], (path, 999))

    def test_config_seed_and_checkpoint_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "custom.pth"
            ck.touch()
            out = Path(tmp) / "results"
            argv = [
                "main.py",
                "--mode",
                "test",
                "--checkpoint",
                str(ck),
                "--output-dir",
                str(out),
                "--device",
                "cpu",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(main, "load_json", return_value={"seed": 777}),
                patch.object(main, "run_command") as run,
            ):
                main.main()
            cmd = run.call_args.args[0]
            for key, val in [
                ("--seed", "777"),
                ("--checkpoint", str(ck.resolve())),
                ("--output_dir", str(out.resolve())),
            ]:
                self.assertEqual(cmd[cmd.index(key) + 1], val)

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
            frame.assign(seed=123, prediction=6.0).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "seed"):
                evaluate_pairs.read_predictions(frame, path, 999)
            frame.assign(seed=999, prediction=6.0, row_id=1).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "row_id"):
                evaluate_pairs.read_predictions(frame, path, 999)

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
            pairs = pd.read_csv(ROOT / "data/davis/ranking_pairs.csv")

            def __len__(self):
                return len(self.pairs)

        weights = PairBatchIterator(Pairs(), reweight_alpha=1, weight_cap=2).pair_weights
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

        options = dict(
            no_local_branch=False,
            no_seq_mut_inject=True,
            no_graph_mut_inject=False,
            residual_gate_scale=1.0,
            local_k_hops=3,
        )
        args = Namespace(seed=999, exp_name="experiment", **options)
        model = PMHGT(seq_mut_inject=False, residual_gate_scale=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "renamed.pth"
            save_checkpoint(path, model, args)
            state, info = read_checkpoint(path)
        self.assertEqual(info, dict(seed=999, exp_name="experiment", model_options=options))
        model.load_state_dict(state)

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
