"""Train BioGeoDiff Integrated: frozen inverse folding with learned fusion and geometric diffusion."""
from pathlib import Path
import os, sys, json, hashlib, random, math, subprocess, shutil
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from google.colab import drive
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"])
D=ROOT/'dataset/final/biogeodiff_v2'
assert torch.cuda.is_available(), 'Select GPU runtime'
SEED=42; EPOCHS=5; PATIENCE=5; BATCH=2; ACCUM=4; LR=1e-5
# Frozen encoder, train pretrained autoregressive decoder; no native sequence enters encoder.
# Install only missing dependencies; never replace the Colab torch build.
import importlib.util
from importlib.metadata import version

def pip_install(*args):
    subprocess.run([sys.executable,'-m','pip','install','-q',*args],check=True)
for module, package in [('esm','fair-esm==2.0.0'),('biotite','biotite'),('torch_geometric','torch-geometric')]:
    if importlib.util.find_spec(module) is None: pip_install(package)
# Native PyTorch fallback for the scatter reductions used by fair-esm GVP.
# No compiled extension, no torch downgrade, no wheel URL.
import types
try:
    import torch_scatter
except (ImportError, OSError, RuntimeError):
    scatter_module = types.ModuleType('torch_scatter')
    from importlib.machinery import ModuleSpec
    scatter_module.__spec__ = ModuleSpec('torch_scatter', loader=None)
    def _broadcast(index, src, dim):
        if index.ndim == 1:
            for _ in range(dim): index = index.unsqueeze(0)
        while index.ndim < src.ndim: index = index.unsqueeze(-1)
        return index.expand_as(src)
    def scatter_add(src, index, dim=-1, out=None, dim_size=None):
        dim %= src.ndim
        index = _broadcast(index, src, dim)
        if out is None:
            shape = list(src.shape)
            shape[dim] = dim_size if dim_size is not None else (int(index.max())+1 if index.numel() else 0)
            out = src.new_zeros(shape)
        return out.scatter_add_(dim, index, src)
    def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
        dim %= src.ndim
        index = _broadcast(index, src, dim)
        result = scatter_add(src, index, dim, out, dim_size)
        count = scatter_add(torch.ones_like(src), index, dim, dim_size=result.size(dim)).clamp_min_(1)
        return result.div_(count) if result.is_floating_point() else result.div_(count, rounding_mode='floor')
    def scatter(src, index, dim=-1, out=None, dim_size=None, reduce='sum'):
        if reduce in ('sum','add'): return scatter_add(src,index,dim,out,dim_size)
        if reduce == 'mean': return scatter_mean(src,index,dim,out,dim_size)
        raise NotImplementedError('Unsupported scatter reduction: '+reduce)
    scatter_module.scatter_add = scatter_module.scatter_sum = scatter_add
    scatter_module.scatter_mean = scatter_mean
    scatter_module.scatter = scatter
    # PyG must detect the compiled extension as unavailable, so load it first.
    import torch_geometric
    sys.modules['torch_scatter'] = scatter_module
    # Verify sums, means, empty groups and gradients on the actual GPU.
    x = torch.tensor([[1.,2.],[3.,4.],[5.,6.]],device='cuda',requires_grad=True)
    ix = torch.tensor([0,0,2],device='cuda')
    y = scatter_add(x,ix,dim=0,dim_size=4)
    torch.testing.assert_close(y,torch.tensor([[4.,6.],[0.,0.],[5.,6.],[0.,0.]],device='cuda'))
    torch.testing.assert_close(scatter_mean(x,ix,dim=0,dim_size=4),torch.tensor([[2.,3.],[0.,0.],[5.,6.],[0.,0.]],device='cuda'))
    y.sum().backward(); torch.testing.assert_close(x.grad,torch.ones_like(x))
    print('Native scatter GPU checks passed',flush=True)

import biotite.structure as _struc
if not hasattr(_struc,"filter_backbone"): _struc.filter_backbone=_struc.filter_peptide_backbone
import esm
from esm.inverse_folding.util import CoordBatchConverter
print('Environment:',torch.__version__,torch.version.cuda,version('fair-esm'),torch.cuda.get_device_name(0),flush=True)
frames={s:pd.read_parquet(D/f'generative_{s}.parquet') for s in ('train','validation')}
for s,f in frames.items():
    assert f.Split.eq(s).all() and f.Entry.is_unique
    assert f.Cluster_ID.notna().all()
assert not set(frames['train'].Cluster_ID)&set(frames['validation'].Cluster_ID)
assert not set(frames['train'].Sequence)&set(frames['validation'].Sequence)
assert len(frames['train'])==7468 and len(frames['validation'])==1242
for f in frames.values(): assert f.Sequence.str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+').all()
config=dict(version='v6_esmif1_decoder_v2',seed=SEED,batch=BATCH,accum=ACCUM,lr=LR,model='esm_if1_gvp4_t16_142M_UR50',encoder_frozen=True,protocol='clean_N_CA_C_autoregressive_teacher_forced_canonical20',train_sha=hashlib.sha256((D/'generative_train.parquet').read_bytes()).hexdigest(),val_sha=hashlib.sha256((D/'generative_validation.parquet').read_bytes()).hexdigest())
OUT=ROOT/'checkpoints/integrated_v6_preparation'; OUT.mkdir(parents=True,exist_ok=True)
print('Output:',OUT,flush=True)
def atomic_json(p,x):
    q=p.with_suffix('.tmp'); q.write_text(json.dumps(x,indent=2,allow_nan=False)); os.replace(q,p)
def save(p,x):
    q=p.with_suffix('.tmp'); torch.save(x,q); os.replace(q,p)
atomic_json(OUT/'configuration.json',config)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
# Persistent coordinate cache, validated against the actual split and structure sequence.
CACHE=ROOT/'dataset/cache/v6_backbone'; CACHE.mkdir(parents=True,exist_ok=True)
LOCAL=Path('/content/v6_backbone'); LOCAL.mkdir(exist_ok=True)
examples={}
for s in ('validation','train'):
    f=frames[s]
    items=[]; key=config['train_sha' if s=='train' else 'val_sha'][:20]
    for start in tqdm(range(0,len(f),128),desc='Backbone cache '+s):
        rows=list(f.iloc[start:start+128].itertuples(index=False)); remote=CACHE/f'{key}_{start}.npz'; local=LOCAL/remote.name
        if not local.exists():
            if remote.exists(): shutil.copyfile(remote,local)
            else:
                xyz=[]
                for r in rows:
                    with np.load(ROOT/'dataset/structures'/f'{r.Entry}.npz',allow_pickle=False) as z:
                        assert str(z['sequence'].item())==r.Sequence,r.Entry
                        x=z['backbone_coords']; m=z['backbone_mask']; assert x.shape==(len(r.Sequence),4,3) and np.asarray(m).all() and np.isfinite(x).all(),r.Entry
                        xyz.append(x[:,:3].astype(np.float32))
                tmp=local.with_suffix('.tmp.npz'); np.savez_compressed(tmp,ids=np.array([r.Entry for r in rows]),seqs=np.array([r.Sequence for r in rows]),xyz=np.concatenate(xyz)); os.replace(tmp,local)
                tmp=remote.with_suffix('.tmp'); shutil.copyfile(local,tmp); os.replace(tmp,remote)
        with np.load(local,allow_pickle=False) as z:
            assert z['ids'].tolist()==[r.Entry for r in rows] and z['seqs'].tolist()==[r.Sequence for r in rows]
            offset=0
            for r in rows:
                n=len(r.Sequence); x=z['xyz'][offset:offset+n].copy(); offset+=n
                assert x.shape==(n,3,3) and np.isfinite(x).all()
                items.append((r.Entry,r.Sequence,x))
            assert offset==len(z['xyz'])
    examples[s]=items
# Persist downloaded weights in Drive, avoiding repeated downloads.
weights=ROOT/'models/esm_if1_weights'; weights.mkdir(parents=True,exist_ok=True)
torch.hub.set_dir(str(weights))
# PyTorch 2.6+ changed the default weights_only behavior; official fair-esm legacy checkpoint requires full loading.
# Limit this override to the official pretrained model loading call.
old_load=torch.load
def legacy_load(*a,**kw):
    kw.setdefault('weights_only',False); return old_load(*a,**kw)
torch.load=legacy_load
try: model,alphabet=esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
finally: torch.load=old_load
model=model.cuda(); converter=CoordBatchConverter(alphabet)

from torch import nn
import torch.nn.functional as F
esm_model=model
DECODER_CHECKPOINT=ROOT/'checkpoints/generative_v6/69db58d8982ba75ce3b9/best_model.pt'
GEOMETRY_INITIALIZER=ROOT/'checkpoints/generative_v5/3c591fd06180c12c32d5/best_model.pt'
source=Path(__file__).resolve().parents[2]/'models/geometry_core.py'
for path in (DECODER_CHECKPOINT,GEOMETRY_INITIALIZER,source): assert path.is_file(),path
spec=importlib.util.spec_from_file_location('geometry_core',source); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
class GeometryBranch(mod.BioGeoDiff):
    def __init__(self):
        super().__init__()
        self.global_q=nn.Linear(256,64); self.global_k=nn.Linear(256,64)
        self.global_scale=nn.Linear(256,2)
        nn.init.zeros_(self.global_scale.weight); nn.init.zeros_(self.global_scale.bias)
        self.seq_refine=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,256),nn.GELU(),nn.Linear(256,20))
        nn.init.zeros_(self.seq_refine[-1].weight); nn.init.zeros_(self.seq_refine[-1].bias)
    def forward(self,tokens,x,t,mask,p,pm):
        with torch.no_grad():
            dist=torch.cdist(x.float(),x.float()); valid=mask[:,:,None]&mask[:,None,:]; dist=dist.masked_fill(~valid,float('inf')); dist.diagonal(dim1=1,dim2=2).fill_(float('inf')); k=min(24,x.shape[1]-1); near=dist.topk(k,largest=False).indices; pos=torch.arange(x.shape[1],device=x.device); chain=(pos[:,None]-pos[None,:]).abs().eq(1); b,i,j=torch.where((torch.zeros_like(valid).scatter_(2,near,True)|chain[None])&valid&torch.isfinite(dist))
        freq=torch.exp(-math.log(10000)*torch.arange(32,device=x.device)/31); angle=t[:,None].float()*freq
        h=self.token(tokens)+self.pos(torch.arange(x.shape[1],device=x.device))[None]+self.time(torch.cat([angle.sin(),angle.cos()],-1))[:,None]+self.cond(torch.cat([p*pm,pm],-1))[:,None]; y=x
        for layer in self.geo: h,y=layer(h,y,b,i,j,mask)
        h=self.transformer(h,src_key_padding_mask=~mask); h,y=self.feedback(h,y,b,i,j,mask)
        att=(self.global_q(h)@self.global_k(h).transpose(1,2))/8
        att=att.masked_fill(~mask[:,None,:],-1e9).softmax(-1)
        scale=self.global_scale(h)
        v=mod.center(y-x+scale[...,:1]*x+scale[...,1:]*(att@x-x),mask)
        return self.head(h)+self.seq_refine(h),v

geo=GeometryBranch().cuda(); geo.load_state_dict(torch.load(GEOMETRY_INITIALIZER,map_location='cpu',weights_only=True)['model'])
ck=torch.load(DECODER_CHECKPOINT,map_location='cpu',weights_only=True); esm_model.decoder.load_state_dict(ck['decoder']); esm_model.eval(); esm_model.requires_grad_(False)
print('Loaded fine-tuned ESM-IF1 epoch',ck['epoch']); del ck
# Trainable residual logit fusion, initialized near the pretrained decoder.
class Fusion(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(40,128),nn.GELU(),nn.Linear(128,20)); nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,e,g): return e+self.net(torch.cat((e,g),-1))
fusion=Fusion().cuda()
# Local equivariant backbone reconstruction from CA-only geometry. No native atoms at inference.
class Reconstruct(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(3,64),nn.SiLU(),nn.Linear(64,6))
    def forward(self,x):
        left=torch.cat((x[:1]-(x[1:2]-x[:1]),x[:-1]),0)-x
        right=torch.cat((x[1:],x[-1:]+(x[-1:]-x[-2:-1])),0)-x
        u=F.normalize(right,dim=-1); w=F.normalize(torch.cross(left,right,dim=-1),dim=-1); v=torch.cross(w,u,dim=-1)
        basis=torch.stack((u,v,w),-2); feat=torch.stack((left.norm(dim=-1),right.norm(dim=-1),(F.normalize(left,dim=-1)*u).sum(-1)),-1)
        off=torch.einsum('nai,nij->naj',self.net(feat).reshape(-1,2,3),basis)
        return torch.stack((x+off[:,0],x,x+off[:,1]),1)
recon=Reconstruct().cuda()
AA=mod.AA; aa_ids=torch.tensor([alphabet.get_idx(a) for a in AA],device='cuda')
config.update(version='integrated_v6_residual_v1',v5_sha=hashlib.sha256(GEOMETRY_INITIALIZER.read_bytes()).hexdigest(),v6_sha=hashlib.sha256(DECODER_CHECKPOINT.read_bytes()).hexdigest(),source_sha=hashlib.sha256(source.read_bytes()).hexdigest(),epochs=5,lr=1e-4)
OUT=ROOT/'checkpoints/integrated_v6'/hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:20]; OUT.mkdir(parents=True,exist_ok=True); atomic_json(OUT/'configuration.json',config); print('Integrated output:',OUT)
params=list(geo.parameters())+list(fusion.parameters())+list(recon.parameters()); opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-5)
# Use cached N/CA/C, and observed property labels from split tables only.
rows={s:frames[s].set_index('Entry') for s in frames}
def item(s,i):
    entry,seq,xyz=examples[s][i]; r=rows[s].loc[entry]; p=np.array([r.get(t+'_observed',np.nan) for t in mod.TASKS],np.float32); pm=np.isfinite(p).astype(np.float32); p=np.nan_to_num(p,nan=0); assert np.isin(p,[0,1]).all()
    return seq,torch.tensor(xyz,device='cuda'),torch.tensor(p,device='cuda')[None],torch.tensor(pm,device='cuda')[None]
@torch.no_grad()
def esm_logits(x,seq):
    c,conf,_,tok,pad=converter([(x.detach().cpu().numpy(),None,seq)],device='cuda'); logits,_=esm_model(c,pad,conf,tok[:,:-1]); return logits.transpose(1,2)[0,:len(seq)].float().index_select(-1,aa_ids)
def geo_logits(x,p,pm):
    n=len(x); mask=torch.ones(1,n,dtype=torch.bool,device='cuda'); tok=torch.full((1,n),20,dtype=torch.long,device='cuda'); return geo(tok,mod.center(x[None]/10,mask),torch.zeros(1,dtype=torch.long,device='cuda'),mask,p,pm)[0][0]
def losses(s,i,training):
    seq,xyz,p,pm=item(s,i); n=len(seq); target=torch.tensor([AA.index(a) for a in seq],device='cuda'); ca=xyz[:,1]; mask=torch.ones(1,n,dtype=torch.bool,device='cuda'); x=mod.center(ca[None]/10,mask)
    # Unconditional inverse-folding evaluation; no target-derived properties.
    g=geo_logits(ca,p*0,pm*0); e=esm_logits(xyz,seq); f=fusion(e,g)
    # Separate diffusion task: noisy CA and corrupted tokens only.
    gen=torch.Generator(device='cuda').manual_seed(42+i) if not training else None
    t=torch.randint(1000,(1,),device='cuda',generator=gen); a=geo.abar[t,None,None]; noise=mod.center(torch.randn(x.shape,device='cuda',generator=gen),mask); xt=a.sqrt()*x+(1-a).sqrt()*noise
    corrupt=torch.rand((1,n),device='cuda',generator=gen)<(t[:,None]+1)/1000
    l,vel=geo(target[None].masked_fill(corrupt,20),xt,t,mask,p if training else p*0,pm if training else pm*0)
    diff=(vel-(a.sqrt()*noise-(1-a).sqrt()*x)).square().mean(); clean=mod.center(a.sqrt()*xt-(1-a).sqrt()*vel,mask)[0]*10
    bond=F.smooth_l1_loss((clean[1:]-clean[:-1]).norm(dim=-1),(ca[1:]-ca[:-1]).norm(dim=-1)); seqdiff=(F.cross_entropy(l[0],target,reduction='none')*corrupt[0]).sum()/corrupt.sum().clamp_min(1)
    # Reconstruct atoms from clean CA and denoised CA. Align translation only (same coordinate frame).
    rb=recon(ca); shifted=xyz-ca.mean(0); rnoise=recon(clean.detach()); rec=F.smooth_l1_loss(rb,xyz)+F.smooth_l1_loss(rnoise,shifted)
    # Train fusion on reconstructed backbones too; frozen ESM gradients are intentionally blocked.
    er=esm_logits(rb,seq); fr=fusion(er,g); ce=F.cross_entropy(f,target); cr=F.cross_entropy(fr,target)
    total=ce+cr+0.2*F.cross_entropy(g,target)+seqdiff+diff+0.2*bond+0.5*rec
    return total,dict(n=n,correct=int((f.argmax(-1)==target).sum()),ce=float(ce.detach())*n,esm_correct=int((e.argmax(-1)==target).sum()),esm_ce=float(F.cross_entropy(e,target))*n,reconstructed_correct=int((fr.argmax(-1)==target).sum()),reconstructed_ce=float(cr.detach())*n,diff=float(diff.detach()),reconstruction_rmse_A=float((rb-xyz).square().sum(-1).mean().sqrt().detach()))
@torch.no_grad()
def validate():
    geo.eval(); fusion.eval(); recon.eval(); records=[losses('validation',i,False)[1] for i in tqdm(range(len(examples['validation'])),desc='Integrated validation')]; d=pd.DataFrame(records); n=d.n.sum(); return dict(accuracy=float(d.correct.sum()/n),perplexity=math.exp(d.ce.sum()/n),esm_accuracy=float(d.esm_correct.sum()/n),esm_perplexity=math.exp(d.esm_ce.sum()/n),reconstructed_accuracy=float(d.reconstructed_correct.sum()/n),reconstructed_perplexity=math.exp(d.reconstructed_ce.sum()/n),velocity_mse=float(d['diff'].mean()),reconstruction_rmse_A=float(d.reconstruction_rmse_A.mean()),residues=int(n))
latest=OUT/'latest.pt'; history=[]; best=float('inf'); start=0; offset=0
if latest.exists():
    state=torch.load(latest,map_location='cpu',weights_only=True); assert state['config']==config; geo.load_state_dict(state['geo']); fusion.load_state_dict(state['fusion']); recon.load_state_dict(state['recon']); opt.load_state_dict(state['opt']); history=state['history']; best=state['best']; start=state['epoch']; offset=state['offset']
def checkpoint(epoch,offset,path=latest):
    save(path,dict(config=config,geo=geo.state_dict(),fusion=fusion.state_dict(),recon=recon.state_dict(),opt=opt.state_dict(),history=history,best=best,epoch=epoch,offset=offset))
if not history:
    result=validate(); result['epoch']=0; history.append(result); print('INTEGRATED BASELINE',result,flush=True); checkpoint(0,0)
for epoch in range(start,5):
    geo.train(); fusion.train(); recon.train(); ids=np.random.default_rng(42+epoch).permutation(len(examples['train'])); opt.zero_grad(set_to_none=True)
    for j in tqdm(range(offset,len(ids)),initial=offset,total=len(ids),desc=f'Integrated epoch {epoch+1}/5'):
        torch.manual_seed(42+epoch*100000+j); loss,_=losses('train',int(ids[j]),True); assert torch.isfinite(loss); (loss/min(4,len(ids)-(j//4)*4)).backward()
        if (j+1)%4==0 or j+1==len(ids):
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True); opt.step(); opt.zero_grad(set_to_none=True)
            if (j+1)%100==0: checkpoint(epoch,j+1)
    result=validate(); result['epoch']=epoch+1; history.append(result); print(result,flush=True)
    # Select on reconstructed-backbone perplexity; report clean and diffusion metrics separately.
    if result['reconstructed_perplexity']<best: best=result['reconstructed_perplexity']; checkpoint(epoch+1,0,OUT/'best_model.pt')
    offset=0; checkpoint(epoch+1,0); pd.DataFrame(history).to_csv(OUT/'history.csv',index=False)
atomic_json(OUT/'status.json',dict(training_complete=True,test_evaluated=False,free_running_evaluated=False,de_novo_evaluated=False,pretraining_overlap_unknown=True)); print('Saved:',OUT)
