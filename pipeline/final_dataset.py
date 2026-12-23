# Step 14: integrate existing real data, without recomputing annotations.
from pathlib import Path
import json, os, hashlib
import numpy as np
import pandas as pd
from google.colab import drive
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"])
D=ROOT/'dataset'; R=ROOT/'reports'; S=D/'splits/homology_aware'; OUT=D/'final/biogeodiff_v2'; OUT.mkdir(parents=True,exist_ok=True)
def read(name): return json.loads((R/name).read_text())
def save(df,path):
    tmp=path.with_suffix('.tmp.parquet'); df.to_parquet(tmp,index=False); os.replace(tmp,path)
def report(obj,path):
    tmp=path.with_suffix('.tmp.json'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); os.replace(tmp,path)
# Invalidate stale completion markers before re-auditing.
for marker in [OUT/'STEP14_COMPLETE.json',R/'final_dataset_statistics.json']:
    marker.unlink(missing_ok=True)
s6=read('homology_split_statistics.json'); assert s6['detected_cross_split_audit_passed'] is True
s8=read('esm2_embedding_statistics.json'); assert s8['embedding_extraction_completed'] is True
s12=read('human_property_prediction_statistics.json'); assert s12['completed']
s13=read('structural_annotation_statistics.json'); assert s13['processing_completed'], 'Finish Step 13 first'
h=pd.read_parquet(ROOT/s13['output']); original=pd.read_parquet(S/'human_targets_with_splits.parquet'); pred=pd.read_parquet(ROOT/s12['output'])
reg=pd.read_parquet(S/'unified_registry_with_splits.parquet').set_index('Sequence_ID'); idx=pd.read_parquet(ROOT/s8['embedding_index'])
assert reg.index.is_unique and reg.groupby('Cluster_ID').Split.nunique().max()==1
assert idx.Sequence_ID.is_unique and set(idx.Sequence_ID)==set(reg.index)
for df in [h,original,pred]: assert df.Entry.is_unique and len(df)==20049
assert set(h.Entry)==set(original.Entry)==set(pred.Entry)
assert h.Sequence.map(lambda s:hashlib.sha256(s.encode()).hexdigest()).eq(h.Sequence_ID).all()
assert h.Sequence.str.len().eq(h.Length).all()
# Compare immutable observed labels with the original registry, and actual
# predictions with Step 12, never with the original empty placeholders.
for source, df in [('original',original),('step12',pred)]:
    ref=df.set_index('Entry').loc[h.Entry]
    for c in ['Sequence_ID','Sequence','Split']:
        assert np.array_equal(h[c].to_numpy(),ref[c].to_numpy()), (source,c)
    columns=[c for c in df.columns if c.endswith('_observed') or c.endswith('_observed_mask') or (source=='step12' and (c.endswith('_predicted') or c.endswith('_predictive_entropy_bits') or c.endswith('_uncertainty') or c.endswith('_prediction_model_sha256') or c.endswith('_prediction_calibrated')))]
    for c in columns:
        assert c in h, f'Missing {source} column: {c}'
        left=h[c].reset_index(drop=True); right=ref[c].reset_index(drop=True)
        pd.testing.assert_series_equal(left,right,check_dtype=False,check_exact=True, obj=f'{source}: {c}')
    print(f'PASS: {source} identity and {len(columns)} annotation columns preserved')
assert h.Sequence_ID.map(reg.Split).eq(h.Split).all()
if 'Cluster_ID' in h: assert h.Sequence_ID.map(reg.Cluster_ID).eq(h.Cluster_ID).all()
else: h['Cluster_ID']=h.Sequence_ID.map(reg.Cluster_ID)
bench=set(pd.read_parquet(S/'external_benchmarks.parquet').Sequence_ID)
assert not set(h.loc[h.Split.isin(['train','validation','test']),'Sequence_ID']) & bench
cols=['Sequence_ID','Embedding_shard','Embedding_row','Embedding_dimension','Embedding_model','Embedding_revision']
h=h.drop(columns=[c for c in cols[1:] if c in h]).merge(idx[cols],on='Sequence_ID',validate='many_to_one')
assert len(h)==20049 and h.Embedding_dimension.eq(s8['dimension']).all()
for p in h.Embedding_shard.unique(): assert (ROOT/p).is_file(),p
h['Graph_path']=h.Entry.map(lambda e:f'dataset/structures/{e}.npz')
# Audit each graph once; checkpoint the verified file metadata for recovery.
cache=OUT/'graph_audit.parquet'; old={}
if cache.exists(): old={r['Entry']:r for r in pd.read_parquet(cache).to_dict('records')}
records=[]
from tqdm.auto import tqdm
for r in tqdm(h.itertuples(index=False),total=len(h),desc='Graph integrity audit'):
    p=ROOT/r.Graph_path; st=p.stat(); key=f'{st.st_size}:{st.st_mtime_ns}:{r.Sequence_ID}'
    if r.Entry in old and old[r.Entry]['key']==key and old[r.Entry].get('Graph_verified') == True: rec=old[r.Entry]
    else:
        with np.load(p,allow_pickle=False) as z:
            assert str(z['sequence'].item())==r.Sequence and str(z['Entry'].item())==r.Entry
            x=z['coords']; e=z['edge_index']; b=z['backbone_coords']; m=z['backbone_mask'].astype(bool)
            assert x.shape==(r.Length,3) and np.isfinite(x).all()
            assert b.shape==(r.Length,4,3) and m.shape==(r.Length,4) and np.isfinite(b[m]).all()
            assert e.ndim==2 and e.shape[0]==2 and np.issubdtype(e.dtype,np.integer)
            assert not e.size or (e.min()>=0 and e.max()<r.Length)
            rec=dict(Entry=r.Entry,key=key,Graph_verified=True)
    records.append(rec)
    if len(records)%250==0: save(pd.DataFrame(records),cache)
save(pd.DataFrame(records),cache)
# Preserve observed and predicted labels separately. Never turn missing values into negatives.
for t in s12['tasks']:
    c=t+'_observed'; p=t+'_predicted'; assert c in h and p in h
    assert h[c].dropna().isin([0,1]).all() and h[p].dropna().between(0,1).all() and h[p].notna().all()
    h[t+'_observed_mask']=h[c].notna().astype('int8')
    h[t+'_predicted_mask']=h[p].notna().astype('int8')
    h[t+'_prediction_in_sample']=h.Split.eq('train')
# Validation was used for calibration; it is not an independent evaluation set.
    h[t+'_independent_prediction_mask']=(h.Split.isin(['test','external_holdout']) & h[p].notna()).astype('int8')
ss=['Helix_fraction','Sheet_fraction','Coil_fraction']; ok=h.DSSP_status.eq('success')
assert h.loc[ok,ss].notna().all().all() and np.allclose(h.loc[ok,ss].sum(axis=1),1)
for c in ss+['Mean_relative_solvent_accessibility','Solvent_accessible_surface_area','Potential_energy_kJ_mol','Ramachandran_favored_fraction']:
    if c not in h: h[c]=np.nan
    h[c+'_mask']=h[c].notna().astype('int8')
# Initial training cohort: retain all proteins in master; select length and verified geometry for training.
assert 'Structure_QC_passed' in h and 'Graph_radius_complete' in h
h['Generative_eligible']=h.Length.between(40,512)&h.Structure_QC_passed.eq(True)&h.Graph_radius_complete.eq(True)&h.Split.isin(['train','validation','test'])
counts={}
assert h.loc[h.Generative_eligible].groupby('Cluster_ID').Split.nunique().max()==1
for split in ['train','validation','test']:
    g=h[h.Generative_eligible & h.Split.eq(split)].copy(); assert len(g)>0,split
    save(g,OUT/f'generative_{split}.parquet'); counts[split]=len(g)
save(h,OUT/'human_final_dataset.parquet')
features=ss+['Mean_relative_solvent_accessibility','Solvent_accessible_surface_area','Potential_energy_kJ_mol','Ramachandran_favored_fraction']+[t+s for t in s12['tasks'] for s in ['_observed','_predicted']]
pd.DataFrame([dict(Feature=c,Available=int(h[c].notna().sum()),Missing=int(h[c].isna().sum())) for c in features]).to_csv(R/'final_dataset_coverage.csv',index=False)
stats=dict(final_dataset_complete=True,human_proteins=len(h),unique_human_sequences=int(h.Sequence_ID.nunique()),DSSP_success=int(ok.sum()),DSSP_missing=int((~ok).sum()),generative_split_counts=counts,length_range=[40,512],embedding_fingerprint=s8['fingerprint'],property_model_sha256=s12['model_sha256'],dataset=str((OUT/'human_final_dataset.parquet').relative_to(ROOT)),synthetic_labels_created=False,optional_properties_may_be_missing=True,generative_model_trained=False)
report(stats,R/'final_dataset_statistics.json'); report(stats,OUT/'STEP14_COMPLETE.json')
print('BIOGEODIFF STEP 14 COMPLETED'); print(json.dumps(stats,indent=2))
