from pathlib import Path
import os, json, hashlib
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"])
SRC=ROOT/'results/step30_integrated/c8224ff512f0740d346b'
assert json.loads((SRC/'status.json').read_text())['completed']
files=sorted(SRC.glob('generated_*.npz')); assert len(files)==100
cfg={'iterations':800,'lr':0.025,'protocol':'restrained_backbone_v1','inputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
OUT=ROOT/'results/step30b_refinement'/hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:20]; OUT.mkdir(parents=True,exist_ok=True)
def write(p,s):
 t=p.with_suffix(p.suffix+'.tmp'); t.write_text(s); os.replace(t,p)
write(OUT/'configuration.json',json.dumps(cfg,indent=2))
dev='cuda' if torch.cuda.is_available() else 'cpu'
def norm(x): return torch.linalg.vector_norm(x,dim=-1).clamp_min(1e-8)
def cosine(a,b): return (a*b).sum(-1)/(norm(a)*norm(b))
def metrics(x):
 ca=x[:,1]; d=norm(ca[1:]-ca[:-1]); cn=norm(x[:-1,2]-x[1:,0]); i,j=torch.triu_indices(len(x),len(x),offset=3,device=x.device); dist=norm(ca[i]-ca[j]); return dict(mean_CA_distance_A=d.mean().item(),valid_CA_fraction=((d>=3)&(d<=4.5)).float().mean().item(),mean_peptide_CN_A=cn.mean().item(),peptide_CN_within_0_1A=((cn-1.335).abs()<=.1).float().mean().item(),radius_gyration_A=norm(ca-ca.mean(0)).square().mean().sqrt().item(),nonlocal_CA_pairs_below_3A=int((dist<3).sum()))
def refine(raw):
 x0=torch.tensor(raw,device=dev,dtype=torch.float32); x=x0.clone().requires_grad_(); opt=torch.optim.Adam([x],lr=cfg['lr']); L=len(x); i,j=torch.triu_indices(L,L,offset=3,device=dev); target=norm(x0[i,1]-x0[j,1]); near=target<12; ni,nj=i[near],j[near]; target=target[near]; ai,aj=torch.triu_indices(L*3,L*3,offset=1,device=dev); keep=(ai//3-aj//3).abs()>=2; ai,aj=ai[keep],aj[keep]
 def angle(a,b,c,degrees): return (cosine(a-b,c-b)-np.cos(np.deg2rad(degrees))).square().mean()
 def loss():
  n,ca,c=x.unbind(1); bond=(norm(n-ca)-1.458).square().mean()+(norm(c-ca)-1.525).square().mean()+(norm(c[:-1]-n[1:])-1.335).square().mean(); cad=(norm(ca[1:]-ca[:-1])-3.80).square().mean(); ang=angle(n,ca,c,111.2)+angle(ca[:-1],c[:-1],n[1:],116.2)+angle(c[:-1],n[1:],ca[1:],121.7)
  b= n[1:]-c[:-1]; u=torch.nn.functional.normalize(b,dim=-1); a=ca[:-1]-c[:-1]; d=ca[1:]-n[1:]; a=a-(a*u).sum(-1,keepdim=True)*u; d=d-(d*u).sum(-1,keepdim=True)*u; omega=(cosine(a,d)+1).square().mean()
  flat=x.reshape(-1,3); dd=norm(flat[ai]-flat[aj]); clash=torch.relu(2.6-dd).square().sum()/L; restraint=(x-x0).square().mean(); fold=(norm(ca[ni]-ca[nj])-target).square().mean() if len(ni) else x.sum()*0
  return 20*bond+3*cad+8*ang+2*omega+2*clash+.15*restraint+.1*fold
 initial=float(loss().detach()); best=initial; bestx=x0.clone()
 for k in range(cfg['iterations']):
  opt.zero_grad(); v=loss(); assert torch.isfinite(v); v.backward(); torch.nn.utils.clip_grad_norm_([x],10); opt.step()
  with torch.no_grad():
   x.sub_(x.mean((0,1))-x0.mean((0,1)))
   score=float(loss())
   if score<best: best=score; bestx=x.detach().clone()
 return bestx.cpu().numpy(),initial,best
AA=dict(zip('ACDEFGHIKLMNPQRSTVWY','ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR'.split()))
rows=[]
for p in tqdm(files,desc='Restrained backbone refinement'):
 with np.load(p,allow_pickle=False) as z: seq=str(z['sequence'].item()); raw=z['backbone']
 assert raw.shape==(len(seq),3,3) and np.isfinite(raw).all() and len(seq)>=4
 dst=OUT/p.name
 if not dst.exists():
  x,a,b=refine(raw); tmp=dst.with_suffix('.tmp.npz'); np.savez_compressed(tmp,sequence=seq,backbone=x,coords=x[:,1],initial_objective=a,final_objective=b); os.replace(tmp,dst)
 with np.load(dst,allow_pickle=False) as z: assert str(z['sequence'].item())==seq; x=z['backbone']; a=float(z['initial_objective']); b=float(z['final_objective'])
 assert np.isfinite(x).all() and x.shape==raw.shape
 lines=[]
 for j,(aa,xyz) in enumerate(zip(seq,x),1):
  for k,(atom,r) in enumerate(zip(('N','CA','C'),xyz)):
   lines.append(f'ATOM  {(j-1)*3+k+1:5d} {atom:^4s} {AA[aa]} A{j:4d}    {r[0]:8.3f}{r[1]:8.3f}{r[2]:8.3f}  1.00  0.00          {atom[0]:>2s}\n')
 write(dst.with_suffix('.pdb'),''.join(lines)+'TER\nEND\n')
 row=dict(ID=p.stem,Length=len(seq),initial_objective=a,final_objective=b,CA_displacement_RMS_A=float(np.sqrt(np.mean(np.sum((x[:,1]-raw[:,1])**2,axis=-1)))))
 for label,arr in [('raw',raw),('refined',x)]: row.update({label+'_'+k:v for k,v in metrics(torch.tensor(arr,device=dev)).items()})
 rows.append(row); write(OUT/'per_protein.csv',pd.DataFrame(rows).to_csv(index=False))
df=pd.DataFrame(rows); keys=list(metrics(torch.tensor(raw,device=dev))); summary=pd.DataFrame({label:{k:df[label+'_'+k].mean() for k in keys} for label in ['raw','refined']}); write(OUT/'summary.csv',summary.to_csv()); write(OUT/'generated.fasta',''.join(f'>{p.stem}\n'+str(np.load(p,allow_pickle=False)['sequence'].item())+'\n' for p in files)); write(OUT/'status.json',json.dumps({'completed':True,'count':len(rows),'all_atom':False,'independent_validation':False,'mean_CA_displacement_RMS_A':float(df.CA_displacement_RMS_A.mean())},indent=2)); print(summary); print('Mean CA displacement RMS:',df.CA_displacement_RMS_A.mean()); print('Saved:',OUT)
