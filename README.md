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

[MAC-DTA v1.0 (commit `ad52395`)](https://github.com/Enoch-sketch/MAC-DTA/tree/ad52395cfe88d926798c32f7327186242b042d69) includes the curated [Davis data](data/davis), [case inputs](data/case_inputs) and analysis scripts.

- [Observations](data/davis/observations.csv) include compound SMILES, target sequences, exact train/validation/test assignments and source cells from [Davis et al., Supplementary Table 4](https://doi.org/10.1038/nbt.1990). For 9,125 measured Kd values in nM, pKd = 9 − log₁₀(Kd in nM). The 20,931 screen-limit records have `assay_limit=true`, no measured Kd and a benchmark label of 5.
- [Mutation annotations](data/davis/mutation_info.csv) identify substitutions. Each [WT–mutant pair](data/davis/matched_pairs.csv) has a `pair_id` linking `wt_idx` and `mut_idx` to observation row IDs.
- Model predictions are written to `outputs/`. Case tables distinguish observed and predicted ΔpKd (mutant minus WT). Individual queries include training and validation examples.

## Curation and pairing

Rebuild the tables in `curation/rebuilt/` from the [source workbook and mappings](curation/inputs).

```bash
python curation/curate.py
python curation/pair.py
```

## Model configurations

[Benchmark settings](configs/mac_dta.json) also apply to ABL1. [FLT3 training](cases/train_flt3.py) uses a separate configuration. Distillation uses `teacher_predictions.npy` in observation order and excludes the 866 endpoints of 647 training pairs.

<details>
<summary>PMHGT teacher, holdouts and ablations</summary>

**Teacher.** Train PMHGT on the training split with 75 drug-node features, MSE, Adam, batch size 128 and cosine annealing (1e−4 to 1e−5, T_max = 20). Train for up to 200 epochs with early stopping (patience 30) and select the checkpoint with the lowest validation MSE.

**Holdouts.** Refit both models for each split and average metrics equally across held-out entities or folds.

**Ablations.** On the same split, remove one component at a time or replace KAN with an MLP, retrain and compare with the full model. The pointwise baseline keeps the same encoders and KAN head, disables mutation indicators and the local branch, and trains on MSE alone.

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
