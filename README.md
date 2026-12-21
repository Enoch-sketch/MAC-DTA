# Predicting Mutation-Mediated Drug-Target Affinity Changes: A Multimodal AI Framework for Drug Prioritization

**MAC-DTA v1.0** is a multimodal deep learning framework for predicting drug–target binding affinities and mutation-mediated affinity changes. It integrates drug and protein sequence and graph representations with explicit mutation-site information, local residue-contact environments, and paired wild-type–mutant affinity learning. Evaluations on the mutation-audited Davis benchmark and retrospective case studies of FLT3 and ABL1 demonstrate its potential for mutation-specific drug prioritization.

![MAC-DTA framework](figure1.jpg)

## Benchmark

```bash
python main.py && python evaluate_pairs.py
```

The default run writes to `outputs/mac_dta/seed123/`. Use the same seed and directory for both commands when overriding the defaults.

```bash
python main.py --seed 999 --output-dir outputs/run999
python evaluate_pairs.py --seed 999 --output-dir outputs/run999
```

For an existing checkpoint, supply its exact path. The prediction filename uses the checkpoint stem. The evaluator validates row order, labels, and seed. It also accepts an explicit CSV path.

```bash
python main.py --mode test --checkpoint outputs/run999/checkpoint_davis_seed999_mac_dta_s999.pt --output-dir outputs/recheck
python evaluate_pairs.py --predictions outputs/recheck/checkpoint_davis_seed999_mac_dta_s999_test_predictions.csv --seed 999
```

New checkpoints store a state dictionary, seed, experiment name and model options. Legacy raw state dictionaries load with strict validation of active weights. For legacy files without a standard filename, pass the original `--seed`. Use the original local radius, gate scale and ablation settings for raw weights. The single graph readout retains the last effective pooling stage from v1. Removing unused layers changes the random initialization sequence for fresh training.

## Checks

```bash
python main.py --mode check
python -m unittest discover -v
```

Checks use the packaged Davis inputs. The CPU tests cover checkpoint migration, gradient connectivity, prediction alignment and pair validation.

## Case studies

Run the default benchmark first for ABL1. The following commands additionally train the FLT3 model and evaluate both panels. For FLT3 alone, use `python cases/infer_cases.py --gene FLT3` after training FLT3.

```bash
python cases/train_flt3.py && python cases/infer_cases.py
```

In `outputs/cases/`, `*_pairs.csv` reports predicted WT and mutant pKd and observed and predicted ΔpKd (mutant minus WT) for FLT3 and ABL1. `*_queries.csv` reports predicted pKd and ΔpKd for each inhibitor. Queries include training or validation observations. The split column identifies these illustrative examples separately from the test panels.

## Data and training

To rebuild the tables from the Davis workbook and mappings, run the following commands. Outputs go to `curation/rebuilt/`.

```bash
python curation/curate.py
python curation/pair.py
```

- `data/davis/observations.csv` links SMILES, sequences, splits and source cells to [Davis et al., Supplementary Table 4](https://doi.org/10.1038/nbt.1990). For 9,125 numerical measurements, pKd = 9 − log10(Kd in nM). The 20,931 screen-limit records have `assay_limit=true`, empty `raw_Kd_nM` and benchmark label 5.
- `mutation_info.csv` maps substitutions. In `matched_pairs.csv`, each `pair_id` links `wt_idx` and `mut_idx` to observation row IDs.
- `configs/mac_dta.json` specifies training. Distillation uses `teacher_predictions.npy` in row order and excludes the 866 endpoints of 647 ranking pairs.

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
