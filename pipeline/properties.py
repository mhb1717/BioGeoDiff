from pathlib import Path
import os,json,hashlib,importlib.util
import numpy as np,pandas as pd,torch
from scipy.special import expit
from transformers import AutoTokenizer,EsmModel
from tqdm.auto import tqdm
from google.colab import drive
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"]); R=ROOT/'reports'
SRC=ROOT/'results/step30_integrated/c8224ff512f0740d346b'
g=pd.read_csv(SRC/'generated.csv'); c=pd.read_csv(SRC/'controls.csv'); train=pd.read_parquet(ROOT/'dataset/final/biogeodiff_v2/generative_train.parquet').set_index('Entry')
assert len(g)==len(c)==100 and train.index.is_unique
rows=[dict(ID=str(r.ID),Group='generated',Sequence=r.Sequence) for r in g.itertuples()]+[dict(ID='natural_'+str(r.ID),Group='natural',Sequence=train.loc[r.ID,'Sequence']) for r in c.itertuples()]
assert len({r['ID'] for r in rows})==200 and all(0<len(r['Sequence'])<=512 and set(r['Sequence'])<=set('ACDEFGHIKLMNPQRSTVWY') for r in rows)
s10=json.loads((R/'property_model_training_statistics.json').read_text()); s11=json.loads((R/'property_evaluation_statistics.json').read_text()); s8=json.loads((R/'esm2_embedding_statistics.json').read_text())
source=ROOT/s10['model_directory']; checkpoint=ROOT/s10['best_model']; mh=hashlib.sha256(checkpoint.read_bytes()).hexdigest(); tasks=s10['tasks']; cal=json.loads((ROOT/s11['calibration']).read_text()); assert cal['tasks']==tasks and cal['model_sha256']==mh==s11['model_sha256']
assert json.loads((source/'configuration.json').read_text())['embedding_fingerprint']==s8['fingerprint']
temps=np.asarray(cal['temperature']); assert temps.shape==(len(tasks),) and np.isfinite(temps).all() and (temps>0).all()
idx=pd.read_parquet(ROOT/s8['embedding_index']); rev=idx.Embedding_revision.unique(); assert len(rev)==1
config=dict(pipeline='33A_v1',model_sha256=mh,embedding_revision=str(rev[0]),calibration=cal,inputs=rows)
key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:20]; OUT=ROOT/'results/step33a_properties'/key; OUT.mkdir(parents=True,exist_ok=True)
def write(p,s):
 t=p.with_suffix(p.suffix+'.tmp'); t.write_text(s); os.replace(t,p)
write(OUT/'configuration.json',json.dumps(config,indent=2)); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
spec=importlib.util.spec_from_file_location('property_model',source/'property_model.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
ck=torch.load(checkpoint,map_location='cpu',weights_only=True); assert ck['fingerprint']==s10['fingerprint'] and ck['tasks']==tasks
model=mod.BioGeoDiffProperty().to(device).eval(); model.load_state_dict(ck['model_state_dict'])
with np.load(source/'train_scaler.npz') as z: mean=z['mean']; std=z['std']
assert np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all()
tok=AutoTokenizer.from_pretrained('facebook/esm2_t12_35M_UR50D',revision=rev[0]); enc=EsmModel.from_pretrained('facebook/esm2_t12_35M_UR50D',revision=rev[0],add_pooling_layer=False).to(device).eval()
results=[]
with torch.inference_mode():
 for r in tqdm(rows,desc='Calibrated property predictions'):
  p=OUT/(hashlib.sha256(r['ID'].encode()).hexdigest()+'.json')
  if p.exists():
   old=json.loads(p.read_text()); assert old['ID']==r['ID'] and old['Sequence']==r['Sequence']; results.append(old); continue
  t=tok(r['Sequence'],return_tensors='pt',return_special_tokens_mask=True); valid=~t.pop('special_tokens_mask').bool()[0]; assert int(valid.sum())==len(r['Sequence'])
  h=enc(**{k:v.to(device) for k,v in t.items()}).last_hidden_state
  x=h[0,valid.to(device)].float().mean(0).cpu().numpy(); assert x.shape==(480,)
  logits=model(torch.from_numpy(((x-mean)/std).astype('float32')).to(device)[None]).cpu().numpy()[0]; probs=expit(logits/temps); assert np.isfinite(probs).all()
  record=dict(**r,**{k:float(v) for k,v in zip(tasks,probs)}); write(p,json.dumps(record)); results.append(record)
df=pd.DataFrame(results); write(OUT/'per_protein.csv',df.to_csv(index=False)); summary=[]
for group,sub in df.groupby('Group'):
 for i,k in enumerate(tasks):
  v=sub[k]; summary.append(dict(Group=group,Task=k,N=len(v),mean_probability=v.mean(),sd_probability=v.std(),median_probability=v.median(),fraction_ge_0_5=(v>=.5).mean(),calibration_fitted=bool(cal['details'][i]['fitted'])))
s=pd.DataFrame(summary); write(OUT/'summary.csv',s.to_csv(index=False)); write(OUT/'status.json',json.dumps(dict(completed=len(df)==200,count=len(df),natural_controls_from_training=True,experimental_validation=False,toxicity_evaluated=False,affinity_evaluated=False,threshold_0_5_descriptive_only=True,localization_multilabel=True),indent=2)); print(s.to_string(index=False)); print('Saved:',OUT)
