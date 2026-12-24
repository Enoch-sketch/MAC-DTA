"""Compatibility with raw v1 weights and self-describing MAC-DTA checkpoints."""

import re
from pathlib import Path

import torch

_UNUSED = (
    "MGNN.",
    "protein_head_fc.",
    "protein_out_fc.",
    "out_attentions.",
    "out_fc1.",
    "out_fc2.",
    "layer_norm.",
    "d_gca.",
    "p_gca.",
    "d_stru_gca.",
    "p_stru_gca.",
    "lin_d1.",
    "lin_d2.",
    "lin_p1.",
    "lin_p2.",
    "d_norm.",
    "p_norm.",
    "p_adaptor_wo_skip_connect.",
)
_MODEL_OPTIONS = ("local_k_hops", "residual_gate_scale")
# Older full-model files stored three disabled switches. Only accept their original defaults.
_LEGACY_DEFAULTS = ("no_local_branch", "no_seq_mut_inject", "no_graph_mut_inject")


def migrate_state_dict(state):
    """Keep only known v1 removals out of the strict PyTorch key check."""
    if "gcn_p.pool.pools.1.S" not in state and "gcn_d.pool.pools.1.S" not in state:
        return state
    result = {}
    for name, tensor in state.items():
        if name.startswith(_UNUSED) or name == "mut_local.no_mut_token":
            continue
        branch, _, key = name.partition(".")
        if branch in ("gcn_d", "gcn_p"):
            if key.startswith(("gcn.", "pool.pools.0.")):
                continue
            # v1 registered each GIN twice under convN and gin.N-1.
            alias = re.match(r"conv([123])\.(.+)", key)
            if alias:
                other = f"{branch}.gin.{int(alias[1]) - 1}.{alias[2]}"
                if other not in state or not torch.equal(tensor, state[other]):
                    raise ValueError(f"Inconsistent legacy aliases: {name}, {other}")
                continue
            key = re.sub(r"^bn([123])\.", lambda m: f"norms.{int(m[1]) - 1}.", key)
            if key == "pool.pools.1.S":
                key = "pool.seed"
            elif key.startswith("pool.pools.1.mab."):
                key = "pool." + key.removeprefix("pool.pools.1.mab.")
            name = f"{branch}.{key}"
        if name in result:
            raise ValueError(f"Duplicate migrated key: {name}")
        result[name] = tensor
    return result


def save_checkpoint(path, model, args, *, seed):
    torch.save(
        dict(
            state_dict=model.state_dict(),
            seed=seed,
            exp_name=f"{args.run}_s{seed}",
            model_options={key: getattr(args, key) for key in _MODEL_OPTIONS},
        ),
        path,
    )


def read_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in saved:
        options = saved["model_options"]
        if any(key in options for key in _LEGACY_DEFAULTS):
            if any(options.get(key) is not False for key in _LEGACY_DEFAULTS):
                raise ValueError("Expected full-model weights")
            for key in _LEGACY_DEFAULTS:
                del options[key]
        if set(options) != set(_MODEL_OPTIONS):
            raise ValueError("Invalid checkpoint model options")
        return saved["state_dict"], {
            key: saved[key] for key in ("seed", "exp_name", "model_options")
        }
    # Raw weights do not encode the gate scale.
    match = re.fullmatch(r"checkpoint_davis_seed(-?\d+)_(.+)", Path(path).stem)
    info = {"model_options": {}}
    if match:
        info.update(seed=int(match[1]), exp_name=match[2])
    return saved, info
