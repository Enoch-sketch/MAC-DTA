"""Residue-to-token mapping for the existing greedy protein tokenizer."""

import torch


class ProteinLengths(dict):
    """Valid prefix lengths and residue maps keyed by the encoded sequence."""

    def __init__(self):
        super().__init__()
        self.positions = {}

    def register(self, seq, tokens, vocab):
        expected, length, positions = encode_protein(seq, vocab, len(tokens))
        if not torch.equal(tokens, expected):
            raise ValueError("Protein token IDs do not match the residue mapping")
        self[seq] = length
        self.positions[seq] = positions

    @classmethod
    def from_encodings(cls, encodings, vocab):
        lengths = cls()
        for seq, encoded in encodings.items():
            lengths.register(seq, encoded[0], vocab)
        return lengths


def encode_protein(seq, vocab, width):
    """Keep SOS and every content token in the prefix mask, excluding EOS."""
    if width < 2:
        raise ValueError("Protein token width must allow SOS and EOS")
    content, positions = [], []
    offset = 0
    while offset < len(seq) and len(content) < width - 2:
        pair = seq[offset:offset + 2]
        span = 2 if len(pair) == 2 and pair in vocab.stoi else 1
        content.append(vocab.stoi.get(seq[offset:offset + span], vocab.unk_index))
        positions.extend([len(content)] * span)
        offset += span
    positions.extend([-1] * (len(seq) - offset))
    ids = [vocab.sos_index, *content, vocab.eos_index]
    ids.extend([vocab.pad_index] * (width - len(ids)))
    return torch.tensor(ids), len(content) + 1, torch.tensor(positions, dtype=torch.long)


def aligned_mutation_flags(tokens, prefix, residue_flags, seq, lengths, target, residue_map=None):
    result = torch.zeros_like(tokens)
    if residue_map is None:
        residue_map = getattr(lengths, "positions", None)
    if residue_map is None or seq not in residue_map:
        raise ValueError(f"{target}: missing residue-to-token map for this sequence")
    indices = residue_flags.nonzero(as_tuple=True)[0]
    if not indices.numel():
        return result
    positions = residue_map[seq][indices]
    if ((positions <= 0) | (positions >= prefix) | (positions >= len(tokens))).any():
        raise ValueError(f"{target}: mutation outside retained protein tokens: {positions.tolist()}")
    result[positions] = 1
    return result
