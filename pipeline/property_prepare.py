# STEP 09: audited property model preparation (no training or predictions)
from pathlib import Path
import json, hashlib, os
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from google.colab import drive
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"])
D=ROOT/'dataset'; R=ROOT/'reports'; S=D/'splits/homology_aware'
TASKS=['loc_cytoplasm','loc_nucleus','loc_extracellular','loc_cell_membrane','loc_mitochondrion','loc_endoplasmic_reticulum','loc_lysosome','loc_golgi_apparatus','loc_peroxisome','membrane_association','Solubility','Usability']
MASKS=[t+'_mask' for t in TASKS]
assert torch.cuda.is_available(), 'Enable GPU runtime'
print('GPU:',torch.cuda.get_device_name(0))
s8=json.loads((R/'esm2_embedding_statistics.json').read_text())
assert s8['embedding_extraction_completed'] is True
# Step 08 uses the Hugging Face namespace; accept both canonical aliases.
print('Step 08 model:', s8.get('model'))
print('Step 08 dimension:', s8.get('dimension'))
model_id = str(s8.get('model', '')).strip()
if model_id not in {'facebook/esm2_t12_35M_UR50D', 'esm2_t12_35M_UR50D'} or s8.get('dimension') != 480:
    raise ValueError(f"Unsupported embedding configuration: {model_id!r}, dimension={s8.get('dimension')!r}. Expected ESM-2 35M / 480; downstream Steps 10–12 require this dimension.")
print('PASS: ESM-2 model identifier and dimension')
reg=pd.read_parquet(S/'unified_registry_with_splits.parquet')
idx=pd.read_parquet(ROOT/s8['embedding_index'])
assert reg.Sequence_ID.is_unique and idx.Sequence_ID.is_unique
if 'Embedding_model' in idx:
    assert idx.Embedding_model.isin(['facebook/esm2_t12_35M_UR50D','esm2_t12_35M_UR50D']).all(), 'Embedding index model mismatch'
if 'Embedding_dimension' in idx:
    assert idx.Embedding_dimension.eq(480).all(), 'Embedding index dimension mismatch'
if 'Embedding_revision' in idx and 'revision' in s8:
    assert idx.Embedding_revision.eq(s8['revision']).all(), 'Embedding revision mismatch'
assert set(reg.Sequence_ID)==set(idx.Sequence_ID)
assert reg.Sequence.map(lambda x:hashlib.sha256(x.encode()).hexdigest()).eq(reg.Sequence_ID).all()
assert reg.groupby('Cluster_ID').Split.nunique().max()==1
ref=reg.set_index('Sequence_ID')
assert idx.Sequence_ID.map(ref.Split).eq(idx.Split).all()
assert idx.Sequence_ID.map(ref.Cluster_ID).eq(idx.Cluster_ID).all()
idx=idx.reset_index(drop=True)
X=np.empty((len(idx),480),dtype=np.float32)
for path,g in idx.groupby('Embedding_shard',sort=False):
    with np.load(ROOT/path,allow_pickle=False) as z:
        assert str(z['fingerprint'].item())==s8['fingerprint']
        rows=g.Embedding_row.to_numpy(dtype=int)
        assert np.all(rows>=0) and np.all(rows<len(z['Sequence_ID']))
        assert np.array_equal(z['Sequence_ID'][rows],g.Sequence_ID.to_numpy())
        x=z['embeddings'][rows]
        assert x.shape==(len(g),480) and np.isfinite(x).all()
        assert (np.linalg.norm(x,axis=1)>0).all()
        X[g.index]=x
lookup=pd.Series(np.arange(len(idx)),index=idx.Sequence_ID)
benchmark=set(pd.read_parquet(S/'external_benchmarks.parquet').Sequence_ID)
assert ref.loc[list(benchmark),'Split'].eq('external_holdout').all()
sets={}; data={}; coverage=[]
for split in ['train','validation','test']:
    df=pd.read_parquet(S/f'property_{split}.parquet')
    assert df.Sequence_ID.is_unique and len(df)>0
    assert df.Sequence_ID.map(ref.Split).eq(split).all()
    sets[split]=set(df.Sequence_ID)
    assert not sets[split]&benchmark
    y=df[TASKS].to_numpy(dtype=np.float32); m=df[MASKS].to_numpy()
    assert np.isin(m,[0,1]).all() and np.array_equal(m.astype(bool),~np.isnan(y))
    assert np.isin(y[m==1],[0,1]).all() and (m.sum(1)>0).all()
    for j,t in enumerate(TASKS):
        coverage.append(dict(Split=split,Task=t,Positive=int((y[:,j]==1).sum()),Negative=int((y[:,j]==0).sum()),Missing=int((m[:,j]==0).sum())))
    data[split]=(X[lookup.loc[df.Sequence_ID].to_numpy()],y,m.astype(bool),df.Sequence_ID.to_numpy(dtype=str))
assert not sets['train']&sets['validation'] and not sets['train']&sets['test'] and not sets['validation']&sets['test']
cov=pd.DataFrame(coverage); print(cov.to_string(index=False))
traincov=cov[cov.Split=='train']; assert (traincov.Positive>0).all() and (traincov.Negative>0).all(), 'Training task missing a class; review split'
# Fit scaling on training embeddings only. No label imputation.
mean=data['train'][0].mean(0,dtype=np.float64).astype(np.float32)
std=data['train'][0].std(0,dtype=np.float64).astype(np.float32); std[std<1e-6]=1
MODEL_SOURCE='''import torch
from torch import nn
class ResidualBlock(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU(),nn.Dropout(0.1),nn.Linear(width,width),nn.Dropout(0.1))
    def forward(self,x): return x+self.net(x)
class BioGeoDiffProperty(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(480,256),nn.LayerNorm(256),nn.GELU(),ResidualBlock(),ResidualBlock(),nn.LayerNorm(256))
        self.localization=nn.Linear(256,9)
        self.membrane=nn.Linear(256,1)
        self.solubility=nn.Linear(256,1)
        self.usability=nn.Linear(256,1)
    def forward(self,x):
        h=self.encoder(x)
        return torch.cat([self.localization(h),self.membrane(h),self.solubility(h),self.usability(h)],dim=-1)
def masked_loss(logits,labels,mask):
    mask=mask.bool()
    losses=[]
    for j in range(logits.shape[1]):
        valid=mask[:,j]
        if valid.any():
            losses.append(nn.functional.binary_cross_entropy_with_logits(logits[valid,j],labels[valid,j]))
    if not losses: raise ValueError('No observed labels in batch')
    return torch.stack(losses).mean()
'''
# Test on actual training examples; initial weights are untrained, not biological predictions.
namespace={}; exec(MODEL_SOURCE,namespace)
torch.manual_seed(42); torch.cuda.manual_seed_all(42)
model=namespace['BioGeoDiffProperty']().cuda(); model.eval()
x,y,m,_=data['train']; n=min(128,len(x))
with torch.no_grad():
    logits=model(torch.from_numpy((x[:n]-mean)/std).cuda())
    loss=namespace['masked_loss'](logits,torch.from_numpy(y[:n]).cuda(),torch.from_numpy(m[:n]).cuda())
    assert logits.shape==(n,12) and torch.isfinite(loss)
# Save only after audits. Atomic individual file writes, completion marker last.
config=dict(model='BioGeoDiffProperty',embedding_model=model_id,embedding_fingerprint=s8['fingerprint'],tasks=TASKS,input_dim=480,hidden_dim=256,dropout=0.1,seed=42,trained=False,loss='mean_of_available_task_BCE',split_counts={k:len(v) for k,v in sets.items()})
h=hashlib.sha256(json.dumps(config,sort_keys=True).encode())
for split,(x,y,m,ids) in data.items():
    for a in (x,y,m,ids): h.update(np.ascontiguousarray(a).tobytes())
run=ROOT/'models/property_v2'/h.hexdigest()[:20]; run.mkdir(parents=True,exist_ok=True)
def atomic_npz(path,**kw):
    tmp=path.with_name(path.stem+'.tmp.npz'); np.savez_compressed(tmp,**kw); os.replace(tmp,path)
def atomic_text(path,text):
    tmp=path.with_name(path.name+'.tmp'); tmp.write_text(text); os.replace(tmp,path)
for split,(x,y,m,ids) in data.items():
    atomic_npz(run/f'{split}.npz',X=x,y=y,mask=m,Sequence_ID=ids)
atomic_npz(run/'train_scaler.npz',mean=mean,std=std)
atomic_text(run/'property_model.py',MODEL_SOURCE)
atomic_text(run/'configuration.json',json.dumps(config,indent=2))
atomic_text(run/'label_coverage.csv',cov.to_csv(index=False))
# No untrained predictions or weights exported as results.
stats=dict(config,architecture_prepared=True,forward_check_passed=True,parameter_count=sum(p.numel() for p in model.parameters()),model_directory=str(run.relative_to(ROOT)),property_model_trained=False,synthetic_labels_created=False)
atomic_text(run/'STEP09_COMPLETE.json',json.dumps(stats,indent=2))
atomic_text(R/'property_model_architecture_statistics.json',json.dumps(stats,indent=2))
print('\nBIOGEODIFF STEP 09 COMPLETED\n',json.dumps(stats,indent=2))
print('NEXT: Step 10 training with validation-based checkpoint selection.')
