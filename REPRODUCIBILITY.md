# MAC-DTA reproduction notes

## Davis observations

[observations.csv](data/davis/observations.csv) records the source cells from [Davis et al., Supplementary Table 4](https://doi.org/10.1038/nbt.1990) and the train, validation and test assignments. For 9,125 measured Kd values in nM, pKd = 9 − log₁₀(Kd in nM). The 20,931 screen-limit records have `assay_limit=true`, an empty `raw_Kd_nM` field and a benchmark label of 5.

Each `pair_id` in [matched_pairs.csv](data/davis/matched_pairs.csv) links `wt_idx` and `mut_idx` to observation row IDs.

## Training and case studies

The PMHGT teacher was trained on the training split. Distillation uses [teacher_predictions.npy](data/davis/teacher_predictions.npy) in observation order and excludes the 866 endpoints of the 647 [training pairs](data/davis/ranking_pairs.csv).

ABL1 uses the [benchmark model](configs/mac_dta.json). FLT3 uses a [separate training configuration](cases/train_flt3.py). The [case inputs](data/case_inputs) include individual queries from the training and validation splits. The paired test panels report observed and predicted ΔpKd (mutant minus WT) separately.

## Holdouts

Refit both models for each split and average metrics equally across held-out entities or folds.

## Ablations

On the same split, remove one component at a time or replace KAN with an MLP, retrain and compare with the full model. The pointwise baseline keeps the same encoders and KAN head, disables mutation indicators and the local branch, and trains on MSE alone.
