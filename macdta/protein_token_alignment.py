"""Shared greedy tokenizer with residue-to-token alignment."""

import torch


def encode_sequence(seq, vocab, width):
    """Keep SOS and every content token in the prefix mask, excluding EOS."""
    if width < 2:
        raise ValueError("Protein token width must allow SOS and EOS")
    content, positions = [], []
    offset = 0
    while offset < len(seq) and len(content) < width - 2:
        pair = seq[offset : offset + 2]
        span = 2 if len(pair) == 2 and pair in vocab.stoi else 1
        content.append(vocab.stoi.get(seq[offset : offset + span], vocab.unk_index))
        positions.extend([len(content)] * span)
        offset += span
    positions.extend([-1] * (len(seq) - offset))
    ids = [vocab.sos_index, *content, vocab.eos_index]
    ids.extend([vocab.pad_index] * (width - len(ids)))
    return torch.tensor(ids), len(content) + 1, torch.tensor(positions, dtype=torch.long)


def aligned_mutation_flags(tokens, prefix, residue_flags, positions, target):
    result = torch.zeros_like(tokens)
    indices = residue_flags.nonzero(as_tuple=True)[0]
    if not indices.numel():
        return result
    positions = positions[indices]
    if ((positions <= 0) | (positions >= prefix) | (positions >= len(tokens))).any():
        raise ValueError(
            f"{target}: mutation outside retained protein tokens: {positions.tolist()}"
        )
    result[positions] = 1
    return result
