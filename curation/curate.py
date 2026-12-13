from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "rebuilt"


def source_observations(d, tc, comp):
    x = pd.read_excel(INPUT / "nature_SuppTable4.xls")
    source_hash = hashlib.sha256((INPUT / "nature_SuppTable4.xls").read_bytes()).hexdigest()
    order = json.loads((INPUT / "matrix_order.json").read_text())
    source_drugs, source_targets = order["drug_name"], order["protein"]
    source_drug_columns={name:str(col) for name,col in zip(source_drugs,x.columns[3:])}
    # Preserve aliases, particularly the experimentally specified BIBF derivative.
    for name,col in source_drug_columns.items():
        normalized=re.sub(r'[^A-Z0-9]','',col.split('/')[0].split(' (')[0].upper())
        assert normalized==re.sub(r'[^A-Z0-9]','',name.upper()),(name,col)
    def excel_column(n):
        result=''
        while n:n,rest=divmod(n-1,26);result=chr(65+rest)+result
        return result
    mat=x.iloc[:,3:].apply(pd.to_numeric,errors='raise');mat.index=source_targets;mat.columns=source_drugs
    cmpmap=comp.set_index('user_smiles').reference_drug_by_affinity_profile
    ledger=[]
    for r in d.itertuples(index=False):
        t=tc.loc[r.target_key];name=cmpmap.loc[r.compound_iso_smiles]
        source_i=source_targets.index(t.reference_protein)
        assert str(x.iloc[source_i]['Kinase'])==t.raw_name
        assert str(x.iloc[source_i]['Accession Number'])==t.raw_accession
        kd=mat.loc[t.reference_protein,name];limit=bool(pd.isna(kd))
        assert limit==r.assay_limit
        assert abs(float(r.affinity)-(5. if limit else 9-np.log10(float(kd))))<1e-12
        ledger.append(dict(row_id=r.row_id,split=r.split,target_key=r.target_key,
                           reference_protein=t.reference_protein,source_target_name=t.raw_name,
                           source_gene=t.raw_gene,source_accession=t.raw_accession,
                           reference_drug=name,source_drug_column=source_drug_columns[name],
                           source_file='nature_SuppTable4.xls',source_excel_cell=excel_column(source_drugs.index(name)+4)+str(source_i+2),
                           source_file_sha256=source_hash,
                           raw_Kd_nM=None if limit else float(kd),
                           Kd_unit='nM',source_matrix_cell_blank=limit,assay_limit=limit,
                           observation_type='screen_limit_or_weak_binding' if limit else 'reported_numeric_Kd',
                           Kd_relation='>10000_or_not_detected_at_10000nM' if limit else '=',
                           pKd_relation='upper_limit_at_5' if limit else '=',
                           numeric_training_pKd=float(r.affinity),is_prediction=False))
    return pd.DataFrame(ledger).set_index('row_id')


def main():
    OUT.mkdir(exist_ok=True)
    d = pd.read_csv(INPUT / "mapped_records.csv.gz", float_precision="round_trip")
    m = pd.read_csv(INPUT / "mapped_targets.csv")
    tc = pd.read_csv(INPUT / "target_map.csv").set_index("user_target_key")
    compounds = pd.read_csv(ROOT.parent / "data" / "davis" / "compound_map.csv")
    records = (INPUT / "full_uniprot_references.fasta").read_text().split(">")[1:]
    refs = {r.splitlines()[0]: "".join(r.splitlines()[1:]) for r in records}
    prov = source_observations(d, tc, compounds)
    for name in ['JNJ-28312141','BIBF-1120']:
     z=compounds[compounds.reference_drug_by_affinity_profile.eq(name)].iloc[0]
     mask=d.compound_iso_smiles.eq(z.user_smiles);assert mask.sum()==442
     d.loc[mask,'compound_iso_smiles']=z.reference_smiles
    mask=d.target_key.eq('CDKL1');canonical=json.loads((INPUT/'Q00532.json').read_text())['sequence']['value'];assert refs['Q00532']==canonical
    d.loc[mask,['target_sequence','fixed_target_sequence']]=canonical[:300]
    d.loc[mask,['target_sequence_start','fixed_seq_start']]=0;d.loc[mask,['target_sequence_end','fixed_seq_end']]=300;d.loc[mask,'target_sequence_len']=300
    mask=d.target_key.eq('CLK3');q=d[mask].iloc[0];start=refs['P49761'].find(q.target_sequence);assert start==23
    d.loc[mask,['target_sequence_start','fixed_seq_start']]=start;d.loc[mask,['target_sequence_end','fixed_seq_end']]=start+len(q.target_sequence)
    mask=d.target_key.eq('PFCDPK1(Pfalciparum)');a=json.loads((INPUT/'P62343.json').read_text());z=json.loads((INPUT/'P62344.json').read_text());assert a['sequence']['value']==z['sequence']['value']
    d.loc[mask,'uniprot']='P62344';d.loc[mask,'graph_key']='P62344';refs['P62344']=z['sequence']['value']
    one=d.drop_duplicates('target_key').set_index('target_key');corrected=[]
    for z in m.itertuples(index=False):
     q=one.loc[z.target_key];expr=re.search(r'\(([^)]*)\)',str(z.raw_target_name));expr=expr.group(1) if expr else ''
     edits=([(a,int(n),b) for a,n,b in re.findall(r'([A-Z])(\d+)([A-Z])',expr)] if z.mutation_type in ['point_mutation','multiple_substitutions'] or z.target_key=='GCN2(KinDom2S808G)' else [])
     indices=[];fixed=list(q.target_sequence)
     for a,n,b in edits:
      j=n-1-int(q.target_sequence_start)
      if 0<=j<len(fixed):assert fixed[j]==a,(z.target_key,n);fixed[j]=b;indices.append(j)
     assert ''.join(fixed)==q.fixed_target_sequence,z.target_key
     ref=refs[q.uniprot];assert q.target_sequence==ref[int(q.target_sequence_start):int(q.target_sequence_end)],z.target_key
     row=z._asdict();row.update(base_gene=q.uniprot,uniprot=q.uniprot,mutation_str=';'.join(f'{a}{n}{b}' for a,n,b in edits),
      n_annotated_substitutions=len(edits),wt_aa=edits[0][0] if len(edits)==1 else '',mut_aa=edits[0][2] if len(edits)==1 else '',
      global_pos=edits[0][1] if len(edits)==1 else -1,mutated_idx=indices[0] if len(indices)==1 else -1,
      mutated_indices=json.dumps(indices),in_window=bool(indices),aa_verified=bool(edits) and len(indices)==len(edits),
      seq_start=int(q.target_sequence_start),seq_end=int(q.target_sequence_end),graph_key=q.graph_key,
      n_encoded_substitutions=len(indices),all_substitutions_encoded=bool(edits) and len(indices)==len(edits),
      actual_reference_sequence_id='UniProt:'+q.uniprot,source_accession=tc.loc[z.target_key,'raw_accession'],
      source_gene=tc.loc[z.target_key,'raw_gene'],source_construct=tc.loc[z.target_key,'raw_name'])
     corrected.append(row)
    m=pd.DataFrame(corrected)
    for c in ['mutated_indices','WT_target_key']:d[c]=d.target_key.map(m.set_index('target_key')[c])
    for c in ['source_accession','source_gene','n_annotated_substitutions','n_encoded_substitutions','actual_reference_sequence_id']:d[c]=d.target_key.map(m.set_index('target_key')[c])
    for c in ['reference_drug','source_drug_column','source_file','source_excel_cell','source_file_sha256','raw_Kd_nM','Kd_unit','observation_type','Kd_relation','pKd_relation','is_prediction']:
     d[c]=prov.loc[d.row_id,c].to_numpy()
    d['reference_release'] = 'UniProt_2026_03'
    d['model_has_explicit_phosphorylation_channel']=False
    d['indel_explicitly_encoded']=False
    d.to_csv(OUT / 'observations.csv', index=False)
    m.to_csv(OUT / 'mutation_info.csv', index=False)


if __name__ == '__main__':
    main()
