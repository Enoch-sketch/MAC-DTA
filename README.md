# Predicting Mutation-Mediated Drug-Target Affinity Changes: A Multimodal AI Framework for Drug Prioritization

**MAC-DTA v1.0** is a multimodal deep learning framework for predicting drug–target binding affinities and mutation-mediated affinity changes. It integrates drug and protein sequence and graph representations with explicit mutation-site information, local residue-contact environments, and paired wild-type–mutant affinity learning. Evaluations on the mutation-audited Davis benchmark and retrospective case studies of FLT3 and ABL1 demonstrate its potential for mutation-specific drug prioritization.

![MAC-DTA framework](figure1.jpg)

## Run Code

### Step 1. Run the Davis benchmark

```bash
python main.py && python evaluate_pairs.py
```

### Step 2. Run the FLT3 and ABL1 case studies

```bash
python cases/train_flt3.py && python cases/infer_cases.py
```

## Data availability

The curated Davis dataset is available in [data/davis](data/davis).

- [observations.csv](data/davis/observations.csv) — Compound SMILES, target sequences, measured affinities (nM), assay-limit flags, data splits and experimental provenance.
- [mutation_info.csv](data/davis/mutation_info.csv) — Mutation annotations.
- [matched_pairs.csv](data/davis/matched_pairs.csv) — WT–mutant pair identifiers.

Model predictions are saved separately in `outputs/`.

## Curation and pairing

Rebuild the tables in `curation/rebuilt/` from the [source workbook and mappings](curation/inputs).

```bash
python curation/curate.py
python curation/pair.py
```

## Model configurations

Model configurations are provided in [mac_dta.json](configs/mac_dta.json) and [train_flt3.py](cases/train_flt3.py).

<details>
<summary>Teacher model training details</summary>

PMHGT was trained using 75 drug-node features, MSE loss, Adam, batch size 128, and cosine annealing (1e−4 to 1e−5, T_max = 20) for up to 200 epochs with early stopping (patience 30). The checkpoint with the lowest validation MSE was selected.

</details>

## Requirements

- Python==3.10
- torch==2.7.0
- torch-geometric==2.7.0
- numpy==1.26.4
- pandas==1.5.3
- scipy==1.11.4
- tqdm==4.67.1
- networkx==3.1
- xlrd==2.0.2

## Citation

If you find this work useful in your research, please consider citing the
MAC-DTA article. The complete citation will be added after publication.
