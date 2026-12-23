"""Paired inference-component ablation from completed Step 29, no retraining."""
from pathlib import Path
import hashlib,json,math
import numpy as np
import pandas as pd
from google.colab import drive
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"])
ck=ROOT/'checkpoints/integrated_v6/fdda4a49cef1faecdf89/best_model.pt'
key=hashlib.sha256(ck.read_bytes()).hexdigest()[:20]
src=ROOT/'results/step29_integrated'/key
status=json.loads((src/'status.json').read_text()); assert status['test_complete'] and status['checkpoint_epoch']==4
f=pd.read_csv(src/'per_protein.csv'); test=pd.read_parquet(ROOT/'dataset/final/biogeodiff_v2/generative_test.parquet')
assert len(f)==1252 and f.Entry.is_unique and f.n.sum()==314810
assert set(f.Entry)==set(test.Entry) and (f.set_index('Entry').n.sort_index()==test.set_index('Entry').Sequence.str.len().sort_index()).all()
protocols=['esm_native','geo_native','integrated_native','esm_reconstructed','integrated_reconstructed']
for p in protocols:
    assert np.isfinite(f[[p+'_correct',p+'_ce_sum']]).all().all()
    assert f[p+'_correct'].between(0,f.n).all() and (f[p+'_ce_sum']>=0).all()
# Cluster bootstrap preserves dependence among related held-out proteins.
f=f.merge(test[['Entry','Cluster_ID']],on='Entry',validate='one_to_one'); assert f.Cluster_ID.notna().all()
cols=['n']+[p+s for p in protocols for s in ('_correct','_ce_sum')]
g=f.groupby('Cluster_ID')[cols].sum().to_numpy(float); rng=np.random.default_rng(2027)
boot=np.empty((2000,len(cols)))
for i in range(len(boot)): boot[i]=g[rng.integers(len(g),size=len(g))].sum(axis=0)
total=g.sum(axis=0); rows=[]; estimates={}
for j,p in enumerate(protocols):
    a=boot[:,1+2*j]/boot[:,0]; ce=boot[:,2+2*j]/boot[:,0]; acc=total[1+2*j]/total[0]; loss=total[2+2*j]/total[0]
    estimates[p]=(acc,loss,a,ce)
    rows.append(dict(protocol=p,accuracy=acc,accuracy_ci_low=np.quantile(a,.025),accuracy_ci_high=np.quantile(a,.975),perplexity=math.exp(loss),ppl_ci_low=np.exp(np.quantile(ce,.025)),ppl_ci_high=np.exp(np.quantile(ce,.975))))
contrasts=[]
for a,b in [('integrated_native','esm_native'),('integrated_reconstructed','esm_reconstructed'),('esm_reconstructed','esm_native'),('integrated_reconstructed','integrated_native')]:
    x,y=estimates[a],estimates[b]; d=100*(x[2]-y[2]); c=x[3]-y[3]
    contrasts.append(dict(model=a,reference=b,accuracy_delta_pp=100*(x[0]-y[0]),delta_ci_low=np.quantile(d,.025),delta_ci_high=np.quantile(d,.975),ce_delta=x[1]-y[1],ce_delta_ci_low=np.quantile(c,.025),ce_delta_ci_high=np.quantile(c,.975),ppl_ratio=math.exp(x[1]-y[1])))
out=ROOT/'results/step31_ablation'/key; out.mkdir(parents=True,exist_ok=True)
pd.DataFrame(rows).to_csv(out/'component_metrics.csv',index=False); pd.DataFrame(contrasts).to_csv(out/'paired_contrasts.csv',index=False)
(out/'status.json').write_text(json.dumps(dict(completed=True,proteins=len(f),residues=int(f.n.sum()),clusters=len(g),bootstrap_replicates=2000,checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),teacher_forced=True,canonical20=True,inference_ablation_only=True,retrained_EGNN_transformer_ablation=False),indent=2))
print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(contrasts).to_string(index=False)); print('Saved:',out)
