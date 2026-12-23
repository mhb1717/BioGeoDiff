# BIOGEODIFF V2 — STEP 08: resumable pretrained ESM-2 embeddings
from google.colab import drive
drive.mount('/content/drive')
import os, sys, json, hashlib, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from itertools import combinations

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])
DATA = ROOT / 'dataset'
SPLITS = DATA / 'splits/homology_aware'
REPORTS = ROOT / 'reports'
OUT = DATA / 'embeddings/esm2_t12_35M_UR50D'
OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)
MODEL = 'facebook/esm2_t12_35M_UR50D'
DIM = 480
WINDOW = 1022
OVERLAP = 128
TOKEN_BUDGET = 4096
SHARD_SIZE = 128
START = time.time()
assert torch.cuda.is_available(), 'Enable GPU runtime in Colab.'
print('GPU:', torch.cuda.get_device_name(0))

# 1. Verify upstream dataset, never silently skip failed stages.
with open(REPORTS / 'homology_split_statistics.json') as f: s6 = json.load(f)
with open(REPORTS / 'biophysical_dataset_statistics.json') as f: s7 = json.load(f)
assert s6.get('homology_screening_completed') is True
assert s6.get('detected_cross_split_audit_passed') is True, 'Step 06 similarity audit must pass.'
assert s7.get('structural_descriptor_calculation_completed') is True
assert s7.get('sequence_descriptor_calculation_completed') is True
assert s7.get('structure_feature_failures') == 0, 'Review Step 07 structural failures first.'
assert s7.get('sequence_feature_failures') == 0
reg = pd.read_parquet(SPLITS / 'unified_registry_with_splits.parquet')
human = pd.read_parquet(DATA / 'biophysical/human_biophysical_dataset.parquet')
assert reg.Sequence_ID.is_unique and human.Entry.is_unique
assert len(reg) == 69934 and len(human) == 20049
assert reg.Sequence.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+').all()
assert reg.Sequence.str.len().eq(reg.Length).all()
assert reg.Sequence.map(lambda s: hashlib.sha256(s.encode()).hexdigest()).eq(reg.Sequence_ID).all()
assert reg[['Cluster_ID','Split']].notna().all().all()
assert reg.groupby('Cluster_ID').Split.nunique().max() == 1
mapping = reg.set_index('Sequence_ID').Split
assert human.Sequence_ID.map(mapping).eq(human.Split).all()
sets = {}
for split in ['train','validation','test']:
    df = pd.read_parquet(SPLITS / f'property_{split}.parquet')
    assert df.Sequence_ID.is_unique and df.Sequence_ID.map(mapping).eq(split).all()
    sets[split] = set(df.Sequence_ID)
b = pd.read_parquet(SPLITS / 'external_benchmarks.parquet')
sets['external'] = set(b.Sequence_ID)
assert b.Sequence_ID.map(mapping).eq('external_holdout').all()
for a,b in combinations(sets,2): assert not sets[a] & sets[b], (a,b)
print('Dataset audit passed:', len(reg), 'unique sequences;', len(human), 'human structures')
print(reg.Split.value_counts())

# 2. Load actual pretrained weights, pin resolved revision for checkpoint reuse.
subprocess.run([sys.executable,'-m','pip','install','-q','transformers>=4.48,<5','huggingface_hub','safetensors'],check=True)
from huggingface_hub import HfApi
from transformers import AutoTokenizer, EsmModel
import transformers
revision = HfApi().model_info(MODEL).sha
assert revision
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
model = EsmModel.from_pretrained(MODEL, revision=revision, add_pooling_layer=False).eval().to('cuda')
assert model.config.hidden_size == DIM
assert model.config.max_position_embeddings >= WINDOW + 2
for p in model.parameters(): p.requires_grad_(False)
print('Loaded pretrained ESM-2 revision:', revision)

# 3. Deterministic overlapping windows. Each residue contributes once to mean.
# For long sequences, average overlapping contextual representations first.
def windows(seq):
    starts = list(range(0, max(1,len(seq)-WINDOW+1), WINDOW-OVERLAP))
    last = max(0,len(seq)-WINDOW)
    if starts[-1] != last: starts.append(last)
    return [(s,seq[s:s+WINDOW]) for s in starts]

@torch.inference_mode()
def encode_batch(seqs):
    tokens = tokenizer(seqs, padding=True, return_tensors='pt', return_special_tokens_mask=True, truncation=False)
    special = tokens.pop('special_tokens_mask').bool()
    valid = tokens['attention_mask'].bool() & ~special
    assert valid.sum(1).tolist() == [len(s) for s in seqs], 'Tokenizer residue mismatch'
    try:
        with torch.autocast('cuda',dtype=torch.float16):
            h = model(**{k:v.to('cuda') for k,v in tokens.items()}).last_hidden_state
        h = h.float().cpu()
        result = [h[i,valid[i]].numpy() for i in range(len(seqs))]
        if not all(np.isfinite(x).all() for x in result): raise FloatingPointError('Nonfinite mixed precision embeddings')
        return result
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(seqs)==1: raise
    except FloatingPointError:
        h = model(**{k:v.to('cuda') for k,v in tokens.items()}).last_hidden_state.float().cpu()
        result = [h[i,valid[i]].numpy() for i in range(len(seqs))]
        assert all(np.isfinite(x).all() for x in result)
        return result
    mid = len(seqs)//2
    return encode_batch(seqs[:mid])+encode_batch(seqs[mid:])

# 4. Persistent shards. Input/config fingerprint prevents incompatible reuse.
reg = reg.sort_values(['Length','Sequence_ID']).reset_index(drop=True)
config = dict(model=MODEL, revision=revision, dimension=DIM, window=WINDOW, overlap=OVERLAP, pooling='mean_of_overlap_averaged_residues', shard_size=SHARD_SIZE, precision='fp16_autocast_fp32_pooling', transformers=transformers.__version__)
fingerprint = hashlib.sha256((json.dumps(config,sort_keys=True)+'\n'+'\n'.join(reg.Sequence_ID)).encode()).hexdigest()
RUN = OUT / fingerprint[:24]
RUN.mkdir(exist_ok=True)

def atomic_json(obj,path):
    tmp=path.with_suffix('.tmp.json'); tmp.write_text(json.dumps(obj,indent=2)); os.replace(tmp,path)

def read_shard(path,ids):
    with np.load(path,allow_pickle=False) as z:
        assert z['fingerprint'].item()==fingerprint
        assert z['Sequence_ID'].tolist()==ids
        x=z['embeddings']
        assert x.shape==(len(ids),DIM) and x.dtype==np.float32
        assert np.isfinite(x).all() and (np.linalg.norm(x,axis=1)>0).all()
        return x

atomic_json(dict(config,fingerprint=fingerprint),RUN/'configuration.json')
manifest=[]
for start in tqdm(range(0,len(reg),SHARD_SIZE),desc='ESM-2 shards'):
    part=reg.iloc[start:start+SHARD_SIZE]
    ids=part.Sequence_ID.tolist()
    path=RUN/f'shard_{start:07d}.npz'
    valid=False
    if path.exists():
        try: read_shard(path,ids); valid=True
        except Exception as e: print('Recomputing invalid shard:',path.name,str(e))
    if not valid:
        sums=[np.zeros((len(s),DIM),np.float32) for s in part.Sequence]
        counts=[np.zeros(len(s),np.int32) for s in part.Sequence]
        jobs=[(i,offset,seq) for i,s in enumerate(part.Sequence) for offset,seq in windows(s)]
        jobs.sort(key=lambda j:len(j[2]))
        k=0
        while k<len(jobs):
            end=k+1
            while end<len(jobs) and (end-k+1)*(len(jobs[end][2])+2)<=TOKEN_BUDGET: end+=1
            batch=jobs[k:end]
            for (i,offset,seq),h in zip(batch,encode_batch([j[2] for j in batch])):
                assert h.shape==(len(seq),DIM)
                sums[i][offset:offset+len(seq)]+=h
                counts[i][offset:offset+len(seq)]+=1
            k=end
        assert all((c>0).all() for c in counts)
        x=np.stack([(s/c[:,None]).mean(axis=0) for s,c in zip(sums,counts)]).astype(np.float32)
        assert np.isfinite(x).all() and (np.linalg.norm(x,axis=1)>0).all()
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,Sequence_ID=np.asarray(ids),embeddings=x,fingerprint=np.asarray(fingerprint))
        read_shard(tmp,ids); os.replace(tmp,path)
        del sums,counts,jobs,x
    manifest.extend(dict(Sequence_ID=s,Embedding_shard=str(path.relative_to(ROOT)),Embedding_row=i) for i,s in enumerate(ids))

# 5. Final audit and index (no biological labels changed).
index=pd.DataFrame(manifest).merge(reg[['Sequence_ID','Length','Split','Cluster_ID']],on='Sequence_ID',validate='one_to_one')
assert len(index)==len(reg) and index.Sequence_ID.is_unique
assert set(index.Sequence_ID)==set(reg.Sequence_ID)
for path,group in index.groupby('Embedding_shard',sort=False):
    group=group.sort_values('Embedding_row'); read_shard(ROOT/path,group.Sequence_ID.tolist())
index['Embedding_model']=MODEL
index['Embedding_revision']=revision
index['Embedding_dimension']=DIM
index['Windowed_sequence']=index.Length.gt(WINDOW)
tmp=RUN/'embedding_index.tmp.parquet'; index.to_parquet(tmp,index=False); os.replace(tmp,RUN/'embedding_index.parquet')
hidx=human[['Entry','Sequence_ID','Split']].merge(index.drop(columns='Split'),on='Sequence_ID',validate='many_to_one')
assert len(hidx)==len(human)
tmp=RUN/'human_embedding_index.tmp.parquet'; hidx.to_parquet(tmp,index=False); os.replace(tmp,RUN/'human_embedding_index.parquet')
stats=dict(config,fingerprint=fingerprint,unique_embeddings=len(index),human_proteins=len(hidx),windowed_sequences=int(index.Windowed_sequence.sum()),split_counts=index.Split.value_counts().to_dict(),embedding_index=str((RUN/'embedding_index.parquet').relative_to(ROOT)),human_embedding_index=str((RUN/'human_embedding_index.parquet').relative_to(ROOT)),embedding_extraction_completed=True,property_model_trained=False,synthetic_labels_created=False,elapsed_minutes=round((time.time()-START)/60,2))
atomic_json(stats,REPORTS/'esm2_embedding_statistics.json')
print('\nBIOGEODIFF STEP 08 COMPLETED')
print(json.dumps(stats,indent=2))
display(index.head())
