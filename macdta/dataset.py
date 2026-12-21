"""Davis affinity observations and their precomputed input graphs."""

import json
import os
from pathlib import Path

import pandas as pd
import torch
from build_vocab import WordVocab
from macdta_multisite import (
    add_local_mask,
    mutation_flags,
    reconcile_audited_multisites,
)
from mut_local import build_local_mask
from protein_token_alignment import aligned_mutation_flags, encode_sequence
from torch_geometric.data import Data as DATA
from tqdm import tqdm

AA_TO_IDX = {aa: i for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWYX")}


def load_mutation_info(csv_path="./mutation_info.csv"):
    """Index mutation annotations by target key."""
    mi = pd.read_csv(csv_path)
    info = {}
    for _, row in mi.iterrows():
        info[row["target_key"]] = {
            "is_mutant": bool(row["is_mutant"]),
            "mutated_idx": int(row["mutated_idx"]),
            "mutated_indices": json.loads(row["mutated_indices"]),
            "in_window": bool(row["in_window"]),
        }
    return info


def build_native_x_from_sequence(sequence, num_nodes):
    """Align residue identities with the graph while retaining reference edges."""
    aa_idx = [AA_TO_IDX.get(aa, 20) for aa in sequence]
    if len(aa_idx) >= num_nodes:
        aa_idx = aa_idx[:num_nodes]
    else:
        aa_idx = aa_idx + [20] * (num_nodes - len(aa_idx))
    return torch.tensor(aa_idx, dtype=torch.long)


class DTADataset(torch.utils.data.Dataset):
    """Keep observation order fixed for teacher predictions and pair indices."""

    def __init__(self, path, data_root, k_hops=None):
        super().__init__()
        root = Path(data_root)
        self.k_hops = k_hops
        protein_graph_dir = root / "graphs_davis"
        drug_graph_file = root / "unimol_compounds_davis_512.pt"
        mutation_info_path = root / "mutation_info.csv"
        df = pd.read_csv(path)
        self.frame = df
        self.target_graph_dict = {}
        for uniprot in tqdm(df.uniprot.unique(), desc="Loading protein graphs"):
            path = os.path.join(protein_graph_dir, f"{uniprot}.pt")
            self.target_graph_dict[uniprot] = torch.load(
                path, map_location="cpu", weights_only=False
            )
        self.drug_graph_dict = torch.load(drug_graph_file, map_location="cpu", weights_only=False)
        missing = set(df.compound_iso_smiles).difference(self.drug_graph_dict)
        if missing:
            raise ValueError(f"Missing drug graphs for {len(missing)} compounds")
        self._data_records = df.to_dict("records")
        self.mutation_info = load_mutation_info(mutation_info_path)
        reconcile_audited_multisites(df, self.mutation_info)

        drug_vocab = WordVocab.load_vocab(root / "Vocab/smiles_vocab.pkl")
        target_vocab = WordVocab.load_vocab(root / "Vocab/protein_vocab.pkl")
        self.drugs = {
            sm: encode_sequence(sm, drug_vocab, 100)[:2] for sm in df.compound_iso_smiles.unique()
        }
        sequences = df.get("fixed_target_sequence", df.target_sequence).fillna(df.target_sequence)
        self.targets = {seq: encode_sequence(seq, target_vocab, 1000) for seq in sequences.unique()}

    def __len__(self):
        return len(self._data_records)

    def __getitem__(self, idx):
        da = self._data_records[idx]
        uniprot = da["uniprot"]
        sm = da["compound_iso_smiles"]

        target_graph = self.target_graph_dict[uniprot].clone()
        drug_graph = self.drug_graph_dict[sm]
        target = da["target_key"]
        seq = da.get("fixed_target_sequence", da["target_sequence"])
        if pd.isna(seq):
            seq = da["target_sequence"]
        label = da["affinity"]

        num_nodes = target_graph.x.size(0)
        target_graph.native_x = build_native_x_from_sequence(seq, num_nodes)
        info = self.mutation_info.get(target)
        target_graph.mut_flag = mutation_flags(info, num_nodes)
        if self.k_hops is not None:
            add_local_mask(target_graph, self.k_hops, build_local_mask)
        smiles, smiles_lengths = self.drugs[sm]
        protein, protein_lengths, positions = self.targets[seq]
        mut_flag_seq = aligned_mutation_flags(
            protein, protein_lengths, mutation_flags(info, len(seq)), positions, target
        )

        Data = DATA(
            y=torch.FloatTensor([label]),
            sm=sm,
            target=target,
            uniprot=uniprot,
            smiles=smiles,
            protein=protein,
            smiles_lengths=smiles_lengths,
            protein_lengths=protein_lengths,
            seq=seq,
            mut_flag_seq=mut_flag_seq,
            # Index into the full observation table, including for split subsets.
            sample_idx=torch.tensor([idx], dtype=torch.long),
        )
        return Data, drug_graph, target_graph
