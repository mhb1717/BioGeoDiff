"""Step 10: train the audited Step 09 model; resume at epoch boundaries."""
from pathlib import Path
import os, json, hashlib, random, math, importlib.util
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score, accuracy_score, matthews_corrcoef, brier_score_loss
from google.colab import drive
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"])
R=ROOT/'reports'; S=ROOT/'dataset/splits/homology_aware'
assert torch.cuda.is_available(), 'Enable GPU runtime'
DEVICE=torch.device('cuda'); print('GPU:',torch.cuda.get_device_name(0))
CFG=dict(epochs=100,batch_size=256,lr=3e-4,weight_decay=1e-4,patience=15,seed=42,clip=1.,amp=True,scheduler_patience=5,scheduler_factor=.5,min_delta=1e-5)
random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
torch.backends.cudnn.benchmark=False
s9=json.loads((R/'property_model_architecture_statistics.json').read_text())
assert s9['architecture_prepared'] and s9['forward_check_passed']
source=ROOT/s9['model_directory']; marker=json.loads((source/'STEP09_COMPLETE.json').read_text()); assert marker==s9
config=json.loads((source/'configuration.json').read_text()); TASKS=config['tasks']; assert len(TASKS)==12 and config['input_dim']==480
# Bind checkpoint identity to actual prepared files and training settings.
h=hashlib.sha256(json.dumps(CFG,sort_keys=True).encode()); h.update(b'Step10-v1')
for name in ['configuration.json','property_model.py','train_scaler.npz','train.npz','validation.npz','test.npz']:
    with open(source/name,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
fingerprint=h.hexdigest(); OUT=ROOT/'checkpoints/property_v2'/fingerprint[:20]; OUT.mkdir(parents=True,exist_ok=True)
print('Checkpoint directory:',OUT)
def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); os.replace(tmp,path)
def atomic_torch(path,obj):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); os.replace(tmp,path)
def atomic_csv(path,df):
    tmp=path.with_suffix('.tmp'); df.to_csv(tmp,index=False); os.replace(tmp,path)
atomic_json(OUT/'training_configuration.json',dict(CFG,fingerprint=fingerprint,source=str(source.relative_to(ROOT)),tasks=TASKS))
reg=pd.read_parquet(S/'unified_registry_with_splits.parquet',columns=['Sequence_ID','Cluster_ID','Split']); assert reg.Sequence_ID.is_unique and reg.Cluster_ID.notna().all() and reg.groupby('Cluster_ID').Split.nunique().max()==1
ref=reg.set_index('Sequence_ID'); benchmark=set(pd.read_parquet(S/'external_benchmarks.parquet',columns=['Sequence_ID']).Sequence_ID); assert ref.loc[list(benchmark),'Split'].eq('external_holdout').all()
with np.load(source/'train_scaler.npz',allow_pickle=False) as z: mean=z['mean']; std=z['std']
assert mean.shape==std.shape==(480,) and np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all()
sets={}; datasets={}; coverage=[]
# Test data are audited but never passed to the model during training.
for split in ['train','validation','test']:
    with np.load(source/f'{split}.npz',allow_pickle=False) as z: x,y,m,ids=[z[k] for k in ['X','y','mask','Sequence_ID']]
    assert len(ids)>0 and len(set(ids))==len(ids) and x.shape==(len(ids),480) and y.shape==m.shape==(len(ids),12)
    assert np.isfinite(x).all() and np.isin(m,[0,1]).all() and np.array_equal(m.astype(bool),~np.isnan(y)) and np.isin(y[m.astype(bool)],[0,1]).all() and (m.sum(1)>0).all()
    sets[split]=set(ids); assert not sets[split]&benchmark and ref.loc[ids,'Split'].eq(split).all()
    original=pd.read_parquet(S/f'property_{split}.parquet').set_index('Sequence_ID'); assert original.index.is_unique and set(original.index)==sets[split]
    assert np.array_equal(y,original.loc[ids,TASKS].to_numpy(np.float32),equal_nan=True)
    assert np.array_equal(m,original.loc[ids,[t+'_mask' for t in TASKS]].to_numpy())
    for j,t in enumerate(TASKS): coverage.append(dict(split=split,task=t,positive=int((y[:,j]==1).sum()),negative=int((y[:,j]==0).sum()),missing=int((~m.astype(bool)[:,j]).sum())))
    if split=='train':
        expected_mean=x.mean(0,dtype=np.float64).astype(np.float32); expected_std=x.std(0,dtype=np.float64).astype(np.float32); expected_std[expected_std<1e-6]=1
        assert np.allclose(mean,expected_mean) and np.allclose(std,expected_std)
    if split!='test':
        normalized=((x-mean)/std).astype(np.float32); assert np.isfinite(normalized).all()
        datasets[split]=TensorDataset(torch.from_numpy(normalized),torch.from_numpy(y.astype(np.float32)),torch.from_numpy(m.astype(bool)))
    del x,y,m
assert not sets['train']&sets['validation'] and not sets['train']&sets['test'] and not sets['validation']&sets['test']
cov=pd.DataFrame(coverage); print(cov.to_string(index=False)); atomic_csv(OUT/'label_coverage.csv',cov)
assert (cov[cov.split=='train'][['positive','negative']]>0).all().all()
if (cov[cov.split=='validation'][['positive','negative']]==0).any().any(): print('WARNING: Some validation tasks lack a class; discrimination metrics will be undefined.')
print('PASS: observed labels, masks, scaler, cluster and benchmark separation')
spec=importlib.util.spec_from_file_location('property_model',source/'property_model.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
model=mod.BioGeoDiffProperty().to(DEVICE); optimizer=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay']); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=CFG['scheduler_factor'],patience=CFG['scheduler_patience']); scaler=torch.amp.GradScaler('cuda',enabled=CFG['amp'])
# Replace missing targets only inside numerical BCE, then mask them out completely.
def loss_fn(logits,y,m):
    safe=torch.where(m,y,torch.zeros_like(y)); raw=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),safe,reduction='none'); counts=m.sum(0); active=counts>0
    return ((raw*m).sum(0)[active]/counts[active]).mean()
val_loader=DataLoader(datasets['validation'],batch_size=CFG['batch_size'],shuffle=False,pin_memory=True)
@torch.inference_mode()
def evaluate():
    model.eval(); logits=[]; labels=[]; masks=[]
    for x,y,m in val_loader:
        logits.append(model(x.to(DEVICE,non_blocking=True)).float().cpu()); labels.append(y); masks.append(m)
    z=torch.cat(logits); y=torch.cat(labels); m=torch.cat(masks); assert torch.isfinite(z).all()
    p=z.sigmoid().numpy(); yy=y.numpy(); mm=m.numpy(); rows=[]; losses=[]
    for j,t in enumerate(TASKS):
        valid=mm[:,j]; a=yy[valid,j]; b=p[valid,j]; n=len(a); both=len(np.unique(a))==2; pred=b>=.5
        bce=float(torch.nn.functional.binary_cross_entropy_with_logits(z[valid,j],y[valid,j])) if n else None
        if n: losses.append(bce)
        rows.append(dict(task=t,n=n,positive=int((a==1).sum()),negative=int((a==0).sum()),bce=bce,auroc=float(roc_auc_score(a,b)) if both else None,auprc=float(average_precision_score(a,b)) if both else None,f1=float(f1_score(a,pred,zero_division=0)) if both else None,balanced_accuracy=float(balanced_accuracy_score(a,pred)) if both else None,accuracy=float(accuracy_score(a,pred)) if n else None,mcc=float(matthews_corrcoef(a,pred)) if both else None,brier=float(brier_score_loss(a,b)) if n else None))
    assert losses
    return float(np.mean(losses)),rows
latest=OUT/'latest.pt'; best_path=OUT/'best_model.pt'; history=[]; best=float('inf'); best_epoch=0; stale=0; start=1
# Checkpoints are locally generated trusted files, containing optimizer and RNG state.
if latest.exists():
    ck=torch.load(latest,map_location='cpu',weights_only=False); assert ck['fingerprint']==fingerprint
    model.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler']); scaler.load_state_dict(ck['scaler']); history=ck['history']; best=ck['best']; best_epoch=ck['best_epoch']; stale=ck['stale']; start=ck['epoch']+1
    torch.set_rng_state(ck['torch_rng']); torch.cuda.set_rng_state_all(ck['cuda_rng']); random.setstate(ck['python_rng']); np.random.set_state(ck['numpy_rng']); best_state=ck['best_state']; print('Resuming epoch',start)
else: best_state=None
for epoch in range(start,CFG['epochs']+1):
    if stale>=CFG['patience']: break
    generator=torch.Generator().manual_seed(CFG['seed']+epoch)
    loader=DataLoader(datasets['train'],batch_size=CFG['batch_size'],shuffle=True,generator=generator,pin_memory=True)
    model.train(); total=0.; batches=0
    for x,y,m in loader:
        x,y,m=[a.to(DEVICE,non_blocking=True) for a in (x,y,m)]; optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16,enabled=CFG['amp']): z=model(x)
        loss=loss_fn(z,y,m); assert torch.isfinite(loss), 'Nonfinite training loss'
        scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),CFG['clip']); scaler.step(optimizer); scaler.update(); total+=loss.item(); batches+=1
    val,metrics=evaluate(); assert math.isfinite(val); scheduler.step(val)
    improved=val<best-CFG['min_delta']
    if improved:
        best=val; best_epoch=epoch; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    else: stale+=1
    row=dict(epoch=epoch,train_batch_mean_bce=total/batches,validation_task_mean_bce=val,lr=optimizer.param_groups[0]['lr'],macro_auroc=float(np.mean([r['auroc'] for r in metrics if r['auroc'] is not None])) if any(r['auroc'] is not None for r in metrics) else None,stale_epochs=stale); history.append(row)
    ck=dict(fingerprint=fingerprint,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),history=history,best=best,best_epoch=best_epoch,stale=stale,best_state=best_state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),numpy_rng=np.random.get_state())
    atomic_torch(latest,ck); atomic_csv(OUT/'training_history.csv',pd.DataFrame(history)); print(json.dumps(row),flush=True)
    if stale>=CFG['patience']: print('Early stopping'); break
assert best_state is not None and history
model.load_state_dict(best_state); val,metrics=evaluate(); assert abs(val-best)<1e-5
atomic_torch(best_path,dict(model_state_dict=best_state,fingerprint=fingerprint,tasks=TASKS,best_epoch=best_epoch,validation_loss=val,source_directory=str(source.relative_to(ROOT))))
atomic_csv(OUT/'training_history.csv',pd.DataFrame(history)); atomic_csv(OUT/'best_validation_metrics.csv',pd.DataFrame(metrics))
report=dict(property_model_trained=True,training_completed=True,fingerprint=fingerprint,model_directory=str(source.relative_to(ROOT)),checkpoint_directory=str(OUT.relative_to(ROOT)),best_model=str(best_path.relative_to(ROOT)),best_epoch=best_epoch,epochs_completed=history[-1]['epoch'],best_validation_loss=val,split_counts={k:len(v) for k,v in sets.items()},test_evaluated=False,external_benchmarks_evaluated=False,synthetic_labels_created=False,tasks=TASKS,training_config=CFG)
atomic_json(OUT/'STEP10_COMPLETE.json',report); atomic_json(R/'property_model_training_statistics.json',report)
print(pd.DataFrame(metrics).to_string(index=False)); print('BIOGEODIFF STEP 10 COMPLETED'); print(json.dumps(report,indent=2)); print('NEXT: independent evaluation and validation-only calibration')
