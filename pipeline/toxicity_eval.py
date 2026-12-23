from pathlib import Path
import json, hashlib, os
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, accuracy_score, balanced_accuracy_score, matthews_corrcoef, f1_score, confusion_matrix, brier_score_loss, log_loss, precision_score)
from google.colab import drive
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"])
S=ROOT/'dataset/toxicity_v2'; C=Path((S/'classifier_path.txt').read_text().strip())
status=json.loads((C/'STEP33B5_COMPLETE.json').read_text()); assert status['completed']
cfg=json.loads((C/'configuration.json').read_text()); E=Path(cfg['embedding_path'])
for split in ['train','valid']:
    assert hashlib.sha256((E/f'toxicity_{split}.npz').read_bytes()).hexdigest()==cfg[split+'_sha256']
class ToxicityClassifier(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(480,256),nn.GELU(),nn.Dropout(.3),nn.Linear(256,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x): return self.net(x).squeeze(-1)
model=ToxicityClassifier(); ck=torch.load(C/'best_model.pt',map_location='cpu',weights_only=True)
assert ck['configuration']==cfg and ck['epoch']==status['best_epoch']; model.load_state_dict(ck['model']); model.eval()
with np.load(C/'scaler.npz') as z: mu,sd=z['mean'],z['std']
assert np.isfinite(mu).all() and np.isfinite(sd).all() and (sd>0).all()
@torch.inference_mode()
def predict(split):
    with np.load(E/f'toxicity_{split}.npz',allow_pickle=False) as z: x,y,ids,length=z['X'],z['y'],z['Sequence_ID'],z['Length']
    assert x.shape==(len(y),480) and np.isfinite(x).all() and set(y)=={0,1} and len(set(ids))==len(ids)
    logits=torch.cat([model(torch.from_numpy((a-mu)/sd)) for a in np.array_split(x,max(1,(len(x)+255)//256))]).numpy().astype(float)
    assert np.isfinite(logits).all()
    return pd.DataFrame(dict(Sequence_ID=ids,Label=y,Length=length,logit=logits))
v=predict('valid'); y=v.Label.to_numpy(); l=v.logit.to_numpy()
assert abs(average_precision_score(y,expit(l))-status['best_validation_AUPRC'])<1e-4
# Platt scaling: slope and intercept, fitted exclusively on validation.
cal=LogisticRegression(C=1e3,solver='lbfgs',max_iter=2000).fit(l[:,None],y)
a=float(cal.coef_[0,0]); b=float(cal.intercept_[0]); assert a>0 and np.isfinite([a,b]).all()
p=expit(a*l+b)
thresholds=np.unique(np.r_[0.,p,1.]); threshold=float(max(thresholds,key=lambda t:(matthews_corrcoef(y,p>=t),-abs(t-.5))))
config=dict(pipeline='33B6_v1',checkpoint=str(C/'best_model.pt'),checkpoint_sha256=hashlib.sha256((C/'best_model.pt').read_bytes()).hexdigest(),calibration='validation_only_platt',slope=a,intercept=b,threshold=threshold,threshold_selection='validation_MCC',label_semantics_verified=False)
key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:20]; O=ROOT/'results/step33b6_toxicity'/key; O.mkdir(parents=True,exist_ok=True)
(O/'calibration.json').write_text(json.dumps(config,indent=2))
def metrics(y,p,t):
    pred=p>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    ece=sum(np.mean(mask)*abs(p[mask].mean()-y[mask].mean()) for mask in [np.minimum((p*10).astype(int),9)==i for i in range(10)] if mask.any())
    return dict(n=len(y),positive_fraction=float(y.mean()),threshold=t,AUROC=roc_auc_score(y,p),AUPRC=average_precision_score(y,p),accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),MCC=matthews_corrcoef(y,pred),F1=f1_score(y,pred,zero_division=0),precision=precision_score(y,pred,zero_division=0),sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),Brier=brier_score_loss(y,p),BCE=log_loss(y,p,labels=[0,1]),ECE_10=ece,TN=tn,FP=fp,FN=fn,TP=tp)
rows=[]; seen=set()
with np.load(E/'toxicity_train.npz',allow_pickle=False) as z: seen.update(z['Sequence_ID'].tolist())
for split in ['valid','test','independent']:
    d=v.copy() if split=='valid' else predict(split)
    assert not seen.intersection(d.Sequence_ID); seen.update(d.Sequence_ID)
    d['raw_probability']=expit(d.logit); d['calibrated_probability']=expit(a*d.logit+b); d['predicted_label']=(d.calibrated_probability>=threshold).astype(int)
    d.to_csv(O/f'{split}_predictions.csv',index=False)
    for scope,g in [('all',d),('length_40_512',d[d.Length.between(40,512)])]:
        if g.Label.nunique()!=2: continue
        for method,col,t in [('raw','raw_probability',.5),('calibrated','calibrated_probability',threshold)]:
            rows.append(dict(split=split,scope=scope,method=method,**metrics(g.Label.to_numpy(),g[col].to_numpy(),t)))
summary=pd.DataFrame(rows); summary.to_csv(O/'metrics.csv',index=False)
print(summary.to_string(index=False))
final=dict(completed=True,best_epoch=ck['epoch'],calibrated=True,calibration_split='valid',validation_positive_count=int(y.sum()),test_evaluated=True,independent_evaluated=True,label_semantics_verified=False,output=str(O),**{k:config[k] for k in ['slope','intercept','threshold']})
(O/'STEP33B6_COMPLETE.json').write_text(json.dumps(final,indent=2)); (S/'evaluation_path.txt').write_text(str(O)); print('STEP 33B.6 FINAL STATUS'); print(json.dumps(final,indent=2))
