"""The shared per-site local encoder path for new MAC-DTA runs."""

import json
from pathlib import Path

import torch

AUDITED = json.loads(Path(__file__).with_name("audited_multisites.json").read_text())


def mutation_sites(info):
    if not info or not info["is_mutant"] or not info["in_window"]:
        return ()
    positions = info.get("mutated_indices") or [info["mutated_idx"]]
    if any(type(index) is not int or index < 0 for index in positions):
        raise ValueError(f"Invalid in-window mutation annotation: {positions}")
    return tuple(sorted(set(positions)))


def mutation_flags(info, width):
    sites = mutation_sites(info)
    if sites and sites[-1] >= width:
        raise ValueError(f"Mutation centers {sites} exceed input width {width}")
    flags = torch.zeros(width, dtype=torch.long)
    if sites:
        flags[list(sites)] = 1
    return flags


def reconcile_audited_multisites(frame, info):
    """Validate multi-site construct annotations against the input sequence."""
    for record in AUDITED:
        key = record["target"]
        rows = frame.loc[frame.target_key.eq(key)]
        if rows.empty:
            continue
        sequences = rows.get("fixed_target_sequence", rows["target_sequence"]).fillna(
            rows["target_sequence"]
        )
        if (
            set(sequences) != {record["mutant"]}
            or set(rows.uniprot) != {record["uniprot"]}
            or set(rows.target_sequence_start) != {record["window_start"]}
        ):
            raise ValueError(
                f"{key}: sequence, accession or window differs from the audited multisite input"
            )
        reference, mutant = record["reference"], record["mutant"]
        expected = {
            int(pos) - 1 - int(record["window_start"]): (old, new)
            for old, pos, new in record["substitutions"]
        }
        observed = {
            i: (old, new) for i, (old, new) in enumerate(zip(reference, mutant)) if old != new
        }
        if len(reference) != len(mutant) or expected != observed or len(expected) < 2:
            raise ValueError(f"{key}: invalid audited multisite record")
        if key not in info:
            raise ValueError(f"{key}: no mutation metadata")
        declared = mutation_sites(info[key])
        if declared and declared != tuple(sorted(expected)):
            raise ValueError(f"{key}: explicit mutation coordinates differ from the audited sites")
        info[key].update(
            is_mutant=True, in_window=True, mutated_idx=-1, mutated_indices=sorted(expected)
        )


def add_local_mask(graph, radius, build_local_mask):
    sites = graph.mut_flag.nonzero(as_tuple=True)[0].tolist()
    mask = torch.zeros(graph.x.size(0), dtype=torch.bool)
    for site in sites:
        mask |= build_local_mask(graph.edge_index, site, graph.x.size(0), radius)
    graph.local_mask = mask
    graph.local_radius = radius


def pool_centers_mean(branch, x, graph, num_graphs, build_local_mask):
    """Pool each center with the same branch, then average within each graph."""
    batch, edges, mask = graph.batch, graph.edge_index, graph.local_mask
    counts = torch.zeros(num_graphs, dtype=torch.long, device=batch.device)
    centers = (graph.mut_flag > 0).nonzero(as_tuple=True)[0]
    if centers.numel():
        counts.scatter_add_(0, batch[centers], torch.ones_like(centers))
    if not (counts > 1).any():
        return branch(x, edges, mask, batch, num_graphs)

    result = branch(x, edges, mask & (counts[batch] <= 1), batch, num_graphs)
    for graph_id in (counts > 1).nonzero(as_tuple=True)[0].tolist():
        node_ids = (batch == graph_id).nonzero(as_tuple=True)[0]
        remap = torch.full((x.size(0),), -1, dtype=torch.long, device=x.device)
        remap[node_ids] = torch.arange(node_ids.numel(), device=x.device)
        keep = (batch[edges[0]] == graph_id) & (batch[edges[1]] == graph_id)
        local_edges = remap[edges[:, keep]]
        sites = remap[centers[batch[centers] == graph_id]].tolist()
        local_batch = batch.new_zeros(node_ids.numel())
        radius = int(graph.local_radius[graph_id])
        vectors = []
        for site in sorted(set(sites)):
            site_mask = build_local_mask(local_edges, site, node_ids.numel(), radius).to(x.device)
            vectors.append(branch(x[node_ids], local_edges, site_mask, local_batch, 1)[0])
        value = torch.stack(vectors).mean(dim=0)
        selector = (torch.arange(num_graphs, device=x.device) == graph_id).unsqueeze(-1)
        result = torch.where(selector, value.unsqueeze(0), result)
    return result
