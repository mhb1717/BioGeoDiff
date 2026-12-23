# Step 11: validation-only calibration, locked internal/external evaluation
from pathlib import Path
import json, os, hashlib, importlib.util
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss, f1_score, balanced_accuracy_score, matthews_corrcoef
from google.colab import drive
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"]); R=ROOT/'reports'; D=ROOT/'dataset'; S=D/'splits/homology_aware'
def read(name): return json.loads((R/name).read_text())
def save_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); os.replace(tmp,path)
def save_table(df,path):
    tmp=path.with_suffix('.tmp.parquet'); df.to_parquet(tmp,index=False); os.replace(tmp,path)
s10=read('property_model_training_statistics.json'); s8=read('esm2_embedding_statistics.json'); assert s10['training_completed'] and s8['embedding_extraction_completed']
source=ROOT/s10['model_directory']; tasks=s10['tasks']; ck=torch.load(ROOT/s10['best_model'],map_location='cpu',weights_only=True); assert ck['fingerprint']==s10['fingerprint'] and ck['tasks']==tasks
assert json.loads((source/'configuration.json').read_text())['embedding_fingerprint']==s8['fingerprint']
model_hash=hashlib.sha256((ROOT/s10['best_model']).read_bytes()).hexdigest()
OUT=ROOT/'results/property_evaluation'/model_hash[:20]; OUT.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('property_model',source/'property_model.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model=mod.BioGeoDiffProperty().to(device); model.load_state_dict(ck['model_state_dict']); model.eval()
with np.load(source/'train_scaler.npz') as z: mean=z['mean']; std=z['std']
@torch.inference_mode()
def predict(x):
    assert np.isfinite(x).all() and x.shape[1]==480
    return np.concatenate([model(torch.from_numpy(((a-mean)/std).astype('float32')).to(device)).cpu().numpy() for a in np.array_split(x,max(1,(len(x)+511)//512))])
reg=pd.read_parquet(S/'unified_registry_with_splits.parquet').set_index('Sequence_ID'); assert reg.index.is_unique and reg.groupby('Cluster_ID').Split.nunique().max()==1
idx=pd.read_parquet(ROOT/s8['embedding_index']).set_index('Sequence_ID'); assert idx.index.is_unique and set(idx.index)==set(reg.index)
def embeddings(ids):
    g=idx.loc[list(ids)].reset_index(); x=np.empty((len(g),480),np.float32)
    for path,p in g.groupby('Embedding_shard'):
        with np.load(ROOT/path,allow_pickle=False) as z:
            rows=p.Embedding_row.to_numpy(int); assert z['fingerprint'].item()==s8['fingerprint']; assert np.array_equal(z['Sequence_ID'][rows],p.Sequence_ID.to_numpy()); x[p.index]=z['embeddings'][rows]
    return x
def prepared(split):
    with np.load(source/f'{split}.npz',allow_pickle=False) as z: x,y,m,ids=[z[k] for k in ['X','y','mask','Sequence_ID']]
    assert reg.loc[ids,'Split'].eq(split).all() and np.array_equal(m.astype(bool),~np.isnan(y)); return predict(x),y,m.astype(bool),ids
# Step 12: annotate human proteins without replacing observed labels.
s11=read('property_evaluation_statistics.json'); assert s11['completed'] and s11['model_sha256']==model_hash
cal=json.loads((ROOT/s11['calibration']).read_text()); assert cal['tasks']==tasks and cal['model_sha256']==model_hash
temps=np.asarray(cal['temperature']); assert np.isfinite(temps).all() and (temps>0).all()
h=pd.read_parquet(D/'biophysical/human_biophysical_dataset.parquet'); assert h.Entry.is_unique and len(h)==20049
assert reg.loc[h.Sequence_ID,'Split'].to_numpy().tolist()==h.Split.tolist()
ids=h.Sequence_ID.drop_duplicates().to_numpy(); z=predict(embeddings(ids)); p=expit(z/temps); assert np.isfinite(p).all()
lookup=pd.DataFrame(p,index=ids,columns=tasks)
for t in tasks:
    h[t+'_predicted']=h.Sequence_ID.map(lookup[t]); h[t+'_prediction_model_sha256']=model_hash
    h[t+'_prediction_calibrated']=bool(cal['details'][tasks.index(t)]['fitted'])
    h[t+'_prediction_in_sample']=h.Split.eq('train')
    # Entropy measures predictive ambiguity, not validated epistemic uncertainty.
    q=h[t+'_predicted'].clip(1e-12,1-1e-12); h[t+'_predictive_entropy_bits']=-(q*np.log2(q)+(1-q)*np.log2(1-q))
    # Never present training-set predictions as independent pseudo-labels.
    h[t+'_independent_prediction_mask']=h.Split.isin(['validation','test','external_holdout']).astype('int8')
    h[t+'_uncertainty']=np.nan
h['Prediction_model']='BioGeoDiffProperty'; h['Prediction_status']='model_estimate_not_experimental'
output=D/'properties/human_annotated_properties.parquet'; output.parent.mkdir(exist_ok=True); save_table(h,output)
save_json(R/'human_property_prediction_statistics.json',dict(completed=True,model_sha256=model_hash,output=str(output.relative_to(ROOT)),human_proteins=len(h),unique_sequences=len(ids),tasks=tasks,training_predictions_are_in_sample=True,validation_used_for_calibration=True,experimental_labels_created=False))
print('BIOGEODIFF STEP 12 COMPLETED'); print(h[['Entry','Split']+[t+'_predicted' for t in tasks]].head())
