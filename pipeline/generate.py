"""Unconditional generation using the integrated model checkpoint."""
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

CK=ROOT/'checkpoints/integrated_v6/fdda4a49cef1faecdf89/best_model.pt'
state=torch.load(CK,map_location='cpu',weights_only=True); config=state['config']
assert state['epoch']==4, state['epoch']
for split,key in [('train','train_sha'),('validation','val_sha')]:
    assert hashlib.sha256((D/f'generative_{split}.parquet').read_bytes()).hexdigest()==config[key]
frames={s:pd.read_parquet(D/f'generative_{s}.parquet') for s in ('train','validation','test')}
f=frames['test']; assert len(f)==1252 and f.Entry.is_unique and f.Split.eq('test').all() and f.Cluster_ID.notna().all()
for s in ('train','validation'):
    assert not set(f.Cluster_ID)&set(frames[s].Cluster_ID)
    assert not set(f.Sequence)&set(frames[s].Sequence)
assert f.Sequence.str.len().sum()==314810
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

assert hashlib.sha256(GEOMETRY_INITIALIZER.read_bytes()).hexdigest()==config['v5_sha'], 'Geometry initializer checksum mismatch'
geo=GeometryBranch().cuda(); geo.load_state_dict(torch.load(GEOMETRY_INITIALIZER,map_location='cpu',weights_only=True)['model'])
assert hashlib.sha256(DECODER_CHECKPOINT.read_bytes()).hexdigest()==config['v6_sha'], 'ESM checkpoint changed; restore original epoch-1 checkpoint'; ck=torch.load(DECODER_CHECKPOINT,map_location='cpu',weights_only=True); esm_model.decoder.load_state_dict(ck['decoder']); esm_model.eval(); esm_model.requires_grad_(False)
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

assert hashlib.sha256(source.read_bytes()).hexdigest()==config['source_sha']
geo.load_state_dict(state['geo']); fusion.load_state_dict(state['fusion']); recon.load_state_dict(state['recon']); del state
for m in (geo,fusion,recon,esm_model): m.eval(); m.requires_grad_(False)

COUNT=100; STEPS=100; SEED=2027
cfg=dict(checkpoint_sha=hashlib.sha256(CK.read_bytes()).hexdigest(),seed=SEED,count=COUNT,steps=STEPS,protocol='ddim_then_autoregressive_residual_v1')
OUT=ROOT/'results/step30_integrated'/hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:20]; OUT.mkdir(parents=True,exist_ok=True)
def write(path,text):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(text); os.replace(tmp,path)
write(OUT/'configuration.json',json.dumps(cfg,indent=2))
lengths=frames['train'].Length.to_numpy(); chosen=np.random.default_rng(SEED).choice(lengths,COUNT,replace=False)
ts=np.linspace(geo.T-1,0,STEPS,dtype=int).tolist()
@torch.inference_mode()
def generate(i,L):
    gen=torch.Generator(device='cuda').manual_seed(SEED+i); mask=torch.ones(1,L,dtype=torch.bool,device='cuda'); p=torch.zeros(1,12,device='cuda'); tok=torch.full((1,L),20,dtype=torch.long,device='cuda'); x=mod.center(torch.randn((1,L,3),device='cuda',generator=gen),mask)
    for t,s in zip(ts,ts[1:]+[-1]):
        logits,v=geo(tok,x,torch.tensor([t],device='cuda'),mask,p,p); a=geo.abar[t]; b=geo.abar[s] if s>=0 else torch.ones_like(a)
        clean=mod.center(a.sqrt()*x-(1-a).sqrt()*v,mask); eps=(1-a).sqrt()*x+a.sqrt()*v; x=mod.center(b.sqrt()*clean+(1-b).sqrt()*eps,mask)
        reveal=(tok==20)&(torch.rand(tok.shape,device='cuda',generator=gen)<(t-s)/(t+1)); sampled=torch.multinomial(logits.softmax(-1).reshape(-1,20),1,generator=gen).reshape_as(tok); tok=torch.where(reveal,sampled,tok)
        assert torch.isfinite(x).all()
    assert (tok<20).all(); initial=''.join(AA[j] for j in tok[0].tolist()); ca=x[0]*10; rb=recon(ca); assert torch.isfinite(rb).all()
    g=geo(torch.full_like(tok,20),x,torch.zeros(1,dtype=torch.long,device='cuda'),mask,p,p)[0][0]
    # Encode once. Decoder sees only its own sampled prefix; no native sequence.
    c,conf,_,tokens,pad=converter([(rb.cpu().numpy(),None,'A'*L)],device='cuda')
    enc=esm_model.encoder(c,pad,conf); prefix=tokens[:,:1]; result=[]
    for j in range(L):
        logits,_=esm_model.decoder(prefix,encoder_out=enc); e=logits[0,:,-1].float().index_select(0,aa_ids); assert e.shape==(20,)
        prob=fusion(e,g[j]).softmax(-1); k=int(torch.multinomial(prob,1,generator=gen)); result.append(AA[k]); prefix=torch.cat((prefix,aa_ids[k].reshape(1,1)),1)
    return initial,''.join(result),rb.cpu().numpy()
def metrics(x):
    ca=x[:,1]; d=np.linalg.norm(np.diff(ca,axis=0),axis=1); cn=np.linalg.norm(x[:-1,2]-x[1:,0],axis=1)
    return dict(mean_CA_distance_A=float(d.mean()),valid_CA_fraction=float(((d>=3)&(d<=4.5)).mean()),radius_gyration_A=float(np.sqrt(np.mean(np.sum((ca-ca.mean(0))**2,axis=1)))),mean_peptide_CN_A=float(cn.mean()))
aa3=dict(zip('ACDEFGHIKLMNPQRSTVWY','ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR'.split())); rows=[]; fasta=[]; controls=[]; used=set(); known=set().union(*(set(fr.Sequence) for fr in frames.values()))
for i,L in enumerate(tqdm(chosen,desc='Integrated de novo generation')):
    name=f'generated_{i:03d}'; path=OUT/(name+'.npz')
    if not path.exists():
        initial,seq,x=generate(i,int(L)); tmp=path.with_suffix('.tmp.npz'); np.savez_compressed(tmp,initial_sequence=initial,sequence=seq,backbone=x,coords=x[:,1]); os.replace(tmp,path)
    with np.load(path,allow_pickle=False) as z: initial=str(z['initial_sequence'].item()); seq=str(z['sequence'].item()); x=z['backbone']
    assert x.shape==(int(L),3,3) and len(seq)==L and np.isfinite(x).all()
    rows.append(dict(ID=name,Length=int(L),Sequence=seq,Initial_sequence=initial,exact_dataset_match=seq in known,**metrics(x))); fasta.append(f'>{name}\n{seq}\n')
    if np.abs(x).max()<999:
        lines=[]
        for j,(a,xyz) in enumerate(zip(seq,x),1):
            for k,(atom,r) in enumerate(zip(('N','CA','C'),xyz)):
                lines.append(f'ATOM  {(j-1)*3+k+1:5d} {atom:^4s} {aa3[a]} A{j:4d}    {r[0]:8.3f}{r[1]:8.3f}{r[2]:8.3f}  1.00  0.00          {atom[0]:>2s}\n')
        write(OUT/(name+'.pdb'),''.join(lines)+'END\n')
    idx=next(j for j in np.argsort(abs(lengths-L)) if j not in used); used.add(idx); r=frames['train'].iloc[idx]
    with np.load(ROOT/'dataset/structures'/f'{r.Entry}.npz',allow_pickle=False) as z: assert str(z['sequence'].item())==r.Sequence; native=z['backbone_coords'][:,:3]
    controls.append(dict(ID=r.Entry,Length=len(native),**metrics(native)))
    write(OUT/'generated.csv',pd.DataFrame(rows).to_csv(index=False)); write(OUT/'controls.csv',pd.DataFrame(controls).to_csv(index=False)); write(OUT/'generated.fasta',''.join(fasta))
df=pd.DataFrame(rows); control=pd.DataFrame(controls); cols=list(metrics(x)); summary=pd.DataFrame({'generated':df[cols].mean(),'natural':control[cols].mean()}); write(OUT/'geometry_summary.csv',summary.to_csv()); print(summary)
write(OUT/'status.json',json.dumps(dict(completed=True,count=len(df),unique_sequences=int(df.Sequence.nunique()),exact_matches=int(df.exact_dataset_match.sum()),all_atom=False,independent_validation=False),indent=2)); print('Saved:',OUT)
