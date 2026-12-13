from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / 'rebuilt'


def main():
    d = pd.read_csv(OUT / 'observations.csv', float_precision='round_trip')
    m = pd.read_csv(OUT / 'mutation_info.csv')
    pairs=[]
    for z in m.itertuples(index=False):
     if pd.isna(z.WT_target_key) or not z.WT_target_key:continue
     wt=d[d.target_key.eq(z.WT_target_key)];mt=d[d.target_key.eq(z.target_key)]
     for q in wt.merge(mt,on='compound_iso_smiles',suffixes=('_wt','_mut'),validate='one_to_one').itertuples(index=False):
      if q.split_wt!=q.split_mut:continue
      assert q.source_phosphorylated_wt==q.source_phosphorylated_mut
      delta=q.affinity_mut-q.affinity_wt;limit=bool(q.assay_limit_wt or q.assay_limit_mut)
      pairs.append(dict(pair_id=f'WT{q.row_id_wt}_MUT{q.row_id_mut}',wt_idx=q.row_id_wt,mut_idx=q.row_id_mut,
       drug_smiles=q.compound_iso_smiles,wt_target_key=z.WT_target_key,mut_target_key=z.target_key,base_gene=z.uniprot,
       wt_affinity=q.affinity_wt,mut_affinity=q.affinity_mut,delta_true=delta,abs_delta=abs(delta),has_floor=limit,
       wt_assay_limit=q.assay_limit_wt,mut_assay_limit=q.assay_limit_mut,
       delta_status='bound_or_unidentifiable_not_exact' if limit else 'difference_of_reported_numeric_Kd',
       pair_split=q.split_wt,source_phosphorylated=z.source_phosphorylated,encoded_substitution=z.all_substitutions_encoded,
       mutation_type=z.mutation_type))
    pairs=pd.DataFrame(pairs);train=pairs[pairs.pair_split.eq('train')&pairs.encoded_substitution&pairs.abs_delta.ge(.2)].copy()
    train['pair_weight']=np.where(train.abs_delta.ge(.5),1.,.5);train['pair_base_weight']=train.pair_weight
    test=pairs[pairs.pair_split.eq('test')].copy()
    train['delta_affinity'] = train.delta_true
    quantitative = test[test.encoded_substitution & ~test.has_floor]
    pairs.to_csv(OUT / 'matched_pairs.csv', index=False)
    train.to_csv(OUT / 'ranking_pairs.csv', index=False)
    quantitative.to_csv(OUT / 'quantitative_test_pairs.csv', index=False)
    quantitative[quantitative.abs_delta.ge(.5)].to_csv(OUT / 'cliff_pairs.csv', index=False)


if __name__ == '__main__':
    main()
