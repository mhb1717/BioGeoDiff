from pathlib import Path
import json, hashlib, os
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import expit
from transformers import AutoTokenizer, EsmModel
from google.colab import drive
from tqdm.auto import tqdm
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"])
S=ROOT/'dataset/toxicity_v2'; C=Path((S/'classifier_path.txt').read_text().strip()); V=Path((S/'evaluation_path.txt').read_text().strip())
cfg=json.loads((C/'configuration.json').read_text()); cal=json.loads((V/'calibration.json').read_text()); status=json.loads((V/'STEP33B6_COMPLETE.json').read_text()); assert status['completed'] and status['calibrated']
assert hashlib.sha256((C/'best_model.pt').read_bytes()).hexdigest()==cal['checkpoint_sha256']
E=Path(cfg['embedding_path']); ec=json.loads((E/'configuration.json').read_text()); assert ec['model_revision']==cfg['embedding_revision']
class Classifier(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(480,256),nn.GELU(),nn.Dropout(.3),nn.Linear(256,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x): return self.net(x).squeeze(-1)
model=Classifier(); ck=torch.load(C/'best_model.pt',map_location='cpu',weights_only=True); assert ck['configuration']==cfg and ck['epoch']==status['best_epoch']; model.load_state_dict(ck['model']); model.eval()
with np.load(C/'scaler.npz') as z: mu,sd=z['mean'],z['std']
assert np.isfinite(mu).all() and np.isfinite(sd).all() and (sd>0).all()
SRC=ROOT/'results/step30_integrated/c8224ff512f0740d346b'; g=pd.read_csv(SRC/'generated.csv'); c=pd.read_csv(SRC/'controls.csv'); train=pd.read_parquet(ROOT/'dataset/final/biogeodiff_v2/generative_train.parquet').set_index('Entry'); assert train.index.is_unique
assert len(g)==len(c)==100
rows=[dict(ID=str(r.ID),Group='generated',Sequence=r.Sequence,Pair=i) for i,r in enumerate(g.itertuples())]+[dict(ID='natural_'+str(r.ID),Group='natural',Sequence=train.loc[r.ID,'Sequence'],Pair=i) for i,r in enumerate(c.itertuples())]
assert len({r['ID'] for r in rows})==200
for r in rows:
    seq=r['Sequence']; assert 40<=len(seq)<=512 and set(seq)<=set('ACDEFGHIKLMNPQRSTVWY'); r['Sequence_ID']=hashlib.sha256(seq.encode()).hexdigest(); r['Length']=len(seq)
seen={}
for split in ['train','valid','test','independent']:
    with np.load(E/f'toxicity_{split}.npz',allow_pickle=False) as z:
        for sid in z['Sequence_ID']: seen[str(sid)]=split
config=dict(pipeline='33B7_v1',calibration=cal,embedding=ec,scaler_sha256=hashlib.sha256((C/'scaler.npz').read_bytes()).hexdigest(),rows=rows)
key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:20]; O=ROOT/'results/step33b7_toxicity'/key; O.mkdir(parents=True,exist_ok=True)
def write(p,s):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(s); os.replace(tmp,p)
write(O/'configuration.json',json.dumps(config,indent=2)); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tok=AutoTokenizer.from_pretrained(ec['model'],revision=ec['model_revision']); esm=EsmModel.from_pretrained(ec['model'],revision=ec['model_revision'],add_pooling_layer=False).to(device,dtype=torch.float32).eval(); assert esm.config.hidden_size==480
@torch.inference_mode()
def predict(seq):
    t=tok(seq,return_tensors='pt',add_special_tokens=True); assert t['input_ids'].shape[1]==len(seq)+2
    x=esm(**{k:v.to(device) for k,v in t.items()}).last_hidden_state[0,1:len(seq)+1].float().cpu().numpy().mean(0).astype(np.float32); assert np.isfinite(x).all()
    l=float(model(torch.from_numpy((x-mu)/sd)[None,:]).item()); assert np.isfinite(l); return l
out=[]
for i,r in enumerate(tqdm(rows,desc='Protein predictions')):
    p=O/f'prediction_{i:03d}.json'
    if p.exists():
        d=json.loads(p.read_text()); assert d['Sequence_ID']==r['Sequence_ID'] and d['ID']==r['ID'] and d['fingerprint']==key
    else:
        l=predict(r['Sequence']); prob=float(expit(cal['slope']*l+cal['intercept'])); d=dict(**r,fingerprint=key,logit=l,raw_probability=float(expit(l)),positive_class_probability=prob,predicted_label=int(prob>=cal['threshold']),exact_classifier_dataset_overlap=seen.get(r['Sequence_ID'],'none')); write(p,json.dumps(d))
    out.append(d)
df=pd.DataFrame(out); write(O/'per_protein.csv',df.to_csv(index=False)); summary=[]
for scope,subset in [('all',df),('no_exact_classifier_overlap',df[df.exact_classifier_dataset_overlap=='none'])]:
    for group,d in subset.groupby('Group'):
        p=d.positive_class_probability; summary.append(dict(scope=scope,Group=group,n=len(d),mean_probability=p.mean(),std_probability=p.std(),median_probability=p.median(),positive_count=int(d.predicted_label.sum()),positive_fraction=d.predicted_label.mean(),mean_length=d.Length.mean()))
s=pd.DataFrame(summary); write(O/'summary.csv',s.to_csv(index=False)); print(s.to_string(index=False)); print(pd.crosstab(df.Group,df.exact_classifier_dataset_overlap))
final=dict(completed=len(df)==200,count=len(df),threshold=cal['threshold'],label_semantics_verified=False,experimental_safety_verified=False,generated_calibration_verified=False,natural_controls_from_generative_training=True,homology_overlap_with_classifier_not_audited=True,output=str(O)); write(O/'STEP33B7_COMPLETE.json',json.dumps(final,indent=2)); write(S/'prediction_path.txt',str(O)); print('STEP 33B.7 FINAL STATUS'); print(json.dumps(final,indent=2))
