"""Prepare the FLT3 case window and train the ranking model."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from macdta.settings import run_dir

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--epochs', type=int, default=180)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--max_train_batches', type=int, default=-1)
parser.add_argument('--num_workers', type=int, default=0)
parser.add_argument('--cuda_device', type=int, default=0 if torch.cuda.is_available() else -1)
runtime = parser.parse_args()

base = root / 'data/davis'
inputs = root / 'data/case_inputs'
out = run_dir('flt3')
d = out / 'data'
(d / 'graphs_davis').mkdir(parents=True, exist_ok=True)


def link(src, dst):
    if dst.is_symlink():
        dst.unlink()
    if dst.exists():
        if dst.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copyfile(src, dst)
        return
    try:
        dst.symlink_to(os.path.relpath(src, dst.parent), target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copyfile(src, dst)


link(base / 'Vocab', d / 'Vocab')
df = pd.read_csv(base / 'observations.csv')
mi = pd.read_csv(base / 'mutation_info.csv')
old = pd.read_csv(inputs / 'FLT3_windows.csv').set_index('target_key')
assert len(old) == 7
wt = old.loc['FLT3', 'fixed_target_sequence']
assert len(wt) == 300 and df.loc[df.target_key.eq('FLT3'), 'fixed_target_sequence'].iloc[0][91:] == wt[:209]
for key, row in old.iterrows():
    ids = df.target_key.eq(key)
    masks = mi.target_key.eq(key)
    assert ids.sum() == 68 and masks.sum() == 1
    seq = row.fixed_target_sequence
    sub = mi.loc[masks].iloc[0]
    df.loc[ids, 'target_sequence'] = wt
    df.loc[ids, 'fixed_target_sequence'] = seq
    for col in ['fixed_seq_start', 'target_sequence_start']:
        df.loc[ids, col] = 570
    for col in ['fixed_seq_end', 'target_sequence_end']:
        df.loc[ids, col] = 870
    df.loc[ids, 'seq_fixed'] = True
    mi.loc[masks, ['seq_start', 'seq_end']] = [570, 870]
    if sub.mutation_type == 'point_mutation':
        i = int(sub.global_pos) - 571
        assert wt[i] == sub.wt_aa and seq == wt[:i] + sub.mut_aa + wt[i + 1:]
        for table, mask in [(df, ids), (mi, masks)]:
            table.loc[mask, 'mutated_indices'] = json.dumps([i])
            table.loc[mask, 'n_encoded_substitutions'] = 1
        mi.loc[masks, 'mutated_idx'] = i
        for col in ['in_window', 'aa_verified', 'all_substitutions_encoded']:
            mi.loc[masks, col] = True
    else:
        assert seq == wt

for graph in df.uniprot.unique():
    src = (inputs if graph == 'P36888' else base / 'graphs_davis') / f'{graph}.pt'
    link(src, d / 'graphs_davis' / src.name)
assert len(df) == 30056 and df.split.value_counts().to_dict() == {'train':24077, 'val':2985, 'test':2994}
df.to_csv(d / 'observations.csv', index=False)
mi.to_csv(d / 'mutation_info.csv', index=False)

# Keep the two inhibitor query graphs independent of the training rows.
name = 'unimol_compounds_davis_512.pt'
compounds = torch.load(base / name, map_location='cpu', weights_only=False)
queries = torch.load(inputs / 'FLT3_query_graphs.pt', map_location='cpu', weights_only=False)
assert len(queries) == 2 and not set(compounds).intersection(queries)
compounds.update(queries)
torch.save(compounds, d / name)

# Score only numerical WT–mutant cliffs in the FLT3 test panel.
panel = pd.read_csv(inputs / 'FLT3_pairs.csv')
matched = pd.read_csv(base / 'matched_pairs.csv')
panel = panel.merge(matched, on=['pair_id', 'wt_idx', 'mut_idx'], validate='one_to_one')
assert len(panel) == 40 and panel.pair_split.eq('test').all()
cliffs = panel.loc[~panel.has_floor & panel.abs_delta.ge(0.5)]
assert len(cliffs) == 17
cliffs.to_csv(d / 'cliff_pairs.csv', index=False)

pairs = inputs / 'FLT3_ranking_pairs.csv'
args = [
    sys.executable, '-u', str(root / 'macdta/main_warm_kan.py'),
    '--run', 'flt3',
    '--epochs', str(runtime.epochs),
    '--patience', '180',
    '--batch_size', str(runtime.batch_size),
    '--max_train_batches', str(runtime.max_train_batches),
    '--num_workers', str(runtime.num_workers),
    '--cuda_device', str(runtime.cuda_device),
    '--cliff_lambda', '1.0',
    '--cliff_margin', '0.3',
    '--cliff_batch_size', '16',
    '--cliff_warmup_epochs', '0',
    '--cliff_rampup_epochs', '0',
    '--cliff_freq', '1',
    '--residual_gate_scale', '1.0',
    '--train_pair_csv', str(pairs),
    '--eval_pair_csv', str(d / 'cliff_pairs.csv'),
    '--output_dir', str(out),
]
subprocess.run(args, cwd=root, check=True,
               env={**os.environ, 'MAC_DTA_DATA_ROOT': str(d)})
