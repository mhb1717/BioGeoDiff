from pathlib import Path
import json, hashlib, os, random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, roc_auc_score
from google.colab import drive
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"])
SOURCE=ROOT/'dataset/toxicity_v2'
E=Path((SOURCE/'esm2_embedding_path.txt').read_text().strip())
s=json.loads((E/'STEP33B4_COMPLETE.json').read_text())
assert s['completed'] and s['all_embeddings_finite'] and s['homology_audit_passed']
seed=42
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def load(split):
    with np.load(E/f'toxicity_{split}.npz',allow_pickle=False) as z:
        x,y,ids=z['X'],z['y'],z['Sequence_ID']
    assert x.shape==(len(y),480) and np.isfinite(x).all() and set(y)=={0,1}
    assert len(set(ids))==len(ids)
    return x,y,ids
x,y,ids=load('train'); vx,vy,vids=load('valid')
assert not set(ids)&set(vids)
assert len(y)==11268 and len(vy)==740
cfg=dict(pipeline='33B5_v1',embedding_path=str(E),embedding_revision=s['model_revision'],seed=seed,lr=.0003,weight_decay=.0001,batch=128,epochs=100,patience=15,architecture=[480,256,128,64,1],selection='validation_average_precision',label_semantics_verified=False)
for split in ['train','valid']:
    cfg[split+'_sha256']=hashlib.sha256((E/f'toxicity_{split}.npz').read_bytes()).hexdigest()
key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:20]
O=ROOT/'checkpoints/toxicity_v2'/key; O.mkdir(parents=True,exist_ok=True)
(O/'configuration.json').write_text(json.dumps(cfg,indent=2))
mu=x.mean(0,dtype=np.float64).astype(np.float32); sd=x.std(0,dtype=np.float64).astype(np.float32); sd[sd<1e-6]=1
np.savez(O/'scaler.npz',mean=mu,std=sd)
class ToxicityClassifier(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(480,256),nn.GELU(),nn.Dropout(.3),nn.Linear(256,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x): return self.net(x).squeeze(-1)
model=ToxicityClassifier().to(device)
opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
weight=float((y==0).sum()/(y==1).sum())
loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight,device=device))
train=TensorDataset(torch.from_numpy((x-mu)/sd),torch.from_numpy(y.astype(np.float32)))
val=TensorDataset(torch.from_numpy((vx-mu)/sd),torch.from_numpy(vy.astype(np.float32)))
def save(obj,path):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); os.replace(tmp,path)
@torch.inference_mode()
def evaluate():
    model.eval(); logits=[]
    for a,b in DataLoader(val,batch_size=256): logits.append(model(a.to(device)).cpu())
    l=torch.cat(logits); p=l.sigmoid().numpy()
    return float(nn.functional.binary_cross_entropy_with_logits(l,torch.from_numpy(vy.astype(np.float32)))),float(average_precision_score(vy,p)),float(roc_auc_score(vy,p))
start=1; best=-1.; best_epoch=0; history=[]
latest=O/'latest.pt'
if latest.exists():
    c=torch.load(latest,map_location='cpu',weights_only=False); assert c['configuration']==cfg
    model.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); start=c['epoch']+1; best=c['best']; best_epoch=c['best_epoch']; history=c['history']
    print('Resuming epoch',start)
print('Device:',device,'Train:',len(y),'Validation:',len(vy),'Positive weight:',weight,'Parameters:',sum(p.numel() for p in model.parameters()))
for epoch in range(start,cfg['epochs']+1):
    if epoch-best_epoch>cfg['patience'] and best_epoch: break
    torch.manual_seed(seed+epoch)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed+epoch)
    loader=DataLoader(train,batch_size=cfg['batch'],shuffle=True,generator=torch.Generator().manual_seed(seed+epoch))
    model.train(); total=0.
    for a,b in loader:
        a,b=a.to(device),b.to(device); opt.zero_grad(set_to_none=True); loss=loss_fn(model(a),b); assert torch.isfinite(loss); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); total+=loss.item()*len(b)
    vl,ap,auc=evaluate(); improved=ap>best
    if improved: best=ap; best_epoch=epoch
    row=dict(epoch=epoch,train_weighted_BCE=total/len(y),validation_BCE=vl,validation_AUPRC=ap,validation_AUROC=auc); history.append(row)
    c=dict(configuration=cfg,model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,best=best,best_epoch=best_epoch,history=history)
    if improved: save(c,O/'best_model.pt')
    save(c,latest); pd.DataFrame(history).to_csv(O/'history.csv',index=False)
    print(json.dumps(row), 'BEST' if improved else '',flush=True)
    if epoch-best_epoch>=cfg['patience']: break
assert (O/'best_model.pt').exists()
status=dict(completed=True,best_epoch=best_epoch,best_validation_AUPRC=best,epochs_completed=len(history),training_count=len(y),validation_count=len(vy),test_evaluated=False,independent_evaluated=False,label_semantics_verified=False,calibrated=False,output=str(O))
(O/'STEP33B5_COMPLETE.json').write_text(json.dumps(status,indent=2)); (SOURCE/'classifier_path.txt').write_text(str(O)); print('STEP 33B.5 FINAL STATUS'); print(json.dumps(status,indent=2))
