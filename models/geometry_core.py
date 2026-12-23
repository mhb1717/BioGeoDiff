
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
AA='ACDEFGHIKLMNPQRSTVWY'
TASKS=['loc_cytoplasm','loc_nucleus','loc_extracellular','loc_cell_membrane','loc_mitochondrion','loc_endoplasmic_reticulum','loc_lysosome','loc_golgi_apparatus','loc_peroxisome','membrane_association','Solubility','Usability']
def center(x,mask):
    m=mask.unsqueeze(-1); return (x-(x*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1))*m
class EGNN(nn.Module):
    def __init__(self,d):
        super().__init__(); self.edge=nn.Sequential(nn.Linear(2*d+17,d),nn.SiLU(),nn.Linear(d,d),nn.SiLU()); self.node=nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,d)); self.coord=nn.Linear(d,1); self.norm=nn.LayerNorm(d); self.register_buffer('rbf',torch.linspace(0,4,16))
    def forward(self,h,x,b,i,j,mask):
        B,L,D=h.shape; flat=h.reshape(-1,D); xx=x.reshape(-1,3); a=b*L+i; c=b*L+j; delta=xx[a]-xx[c]; r=delta.square().sum(-1,keepdim=True).clamp_min(1e-8).sqrt(); rbf=torch.exp(-((r-self.rbf)*4)**2); msg=self.edge(torch.cat([flat[a],flat[c],rbf,(i-j).abs().float().unsqueeze(-1).clamp_max(32)/32],-1)); deg=torch.zeros(B*L,1,device=x.device).index_add_(0,a,torch.ones_like(r)); agg=torch.zeros_like(flat).index_add_(0,a,msg.to(flat.dtype))/deg.clamp_min(1); dx=torch.zeros_like(xx).index_add_(0,a,(delta/(1+r)*self.coord(msg).float()).to(xx.dtype))/deg.clamp_min(1); return self.norm(flat+self.node(torch.cat([flat,agg],-1))).reshape(B,L,D)*mask[...,None],center((xx+dx).reshape(B,L,3),mask)
class BioGeoDiff(nn.Module):
    # forward returns amino-acid logits and velocity, NOT epsilon noise.
    def __init__(self,d=256,T=1000):
        super().__init__(); self.T=T; self.token=nn.Embedding(21,d); self.pos=nn.Embedding(512,d); self.time=nn.Sequential(nn.Linear(64,d),nn.SiLU(),nn.Linear(d,d)); self.cond=nn.Sequential(nn.Linear(24,d),nn.SiLU(),nn.Linear(d,d)); self.geo=nn.ModuleList([EGNN(d) for _ in range(4)]); self.transformer=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,8,4*d,.1,batch_first=True,norm_first=True,activation='gelu'),4); self.head=nn.Linear(d,20); self.feedback=EGNN(d); self.register_buffer('abar',torch.cumprod(1-torch.linspace(.0001,.02,T),0))
    def forward(self,tokens,x,t,mask,p,pm):
        # Graph built exclusively from noisy coordinates, not clean target geometry.
        with torch.no_grad():
            dist=torch.cdist(x.float(),x.float()); valid=mask[:,:,None]&mask[:,None,:]; dist=dist.masked_fill(~valid,float('inf')); dist.diagonal(dim1=1,dim2=2).fill_(float('inf')); k=min(24,x.shape[1]-1); near=dist.topk(k,largest=False).indices; pos=torch.arange(x.shape[1],device=x.device); chain=(pos[:,None]-pos[None,:]).abs().eq(1); b,i,j=torch.where((torch.zeros_like(valid).scatter_(2,near,True)|chain[None])&valid&torch.isfinite(dist))
        freq=torch.exp(-math.log(10000)*torch.arange(32,device=x.device)/31); angle=t[:,None].float()*freq; h=self.token(tokens)+self.pos(torch.arange(x.shape[1],device=x.device))[None]+self.time(torch.cat([angle.sin(),angle.cos()],-1))[:,None]+self.cond(torch.cat([p*pm,pm],-1))[:,None]; y=x
        for layer in self.geo: h,y=layer(h,y,b,i,j,mask)
        h=self.transformer(h,src_key_padding_mask=~mask); h,y=self.feedback(h,y,b,i,j,mask); return self.head(h),center(y-x,mask)
    def loss(self,tokens,xyz,mask,p,pm,confidence):
        B=tokens.shape[0]; t=torch.randint(self.T,(B,),device=xyz.device)
        a=self.abar[t,None,None]; noise=center(torch.randn_like(xyz),mask)
        xt=center(a.sqrt()*xyz+(1-a).sqrt()*noise,mask)
        # Decouple sequence masking from the rapidly saturating coordinate schedule.
        rate=(t.float()+1)/self.T
        corrupted=(torch.rand_like(tokens,dtype=torch.float32)<rate[:,None])&mask
        inp=tokens.masked_fill(corrupted,20)
        keep=(torch.rand(B,1,device=xyz.device)>.15); pm=pm*keep
        logits,v=self(inp,xt,t,mask,p,pm)
        target=a.sqrt()*noise-(1-a).sqrt()*xyz
        ce=F.cross_entropy(logits.transpose(1,2),tokens,reduction='none')
        seq=(ce*corrupted).sum()/corrupted.sum().clamp_min(1)
        w=mask*confidence; mse=((v-target).square().mean(-1)*w).sum()/w.sum().clamp_min(1)
        # Velocity parameterization avoids division by tiny sqrt(alpha_bar).
        clean=center(a.sqrt()*xt-(1-a).sqrt()*v,mask)
        def distance_loss(offset):
            valid=mask[:,offset:]&mask[:,:-offset]
            weight=valid*torch.minimum(confidence[:,offset:],confidence[:,:-offset])
            pred=(clean[:,offset:]-clean[:,:-offset]).norm(dim=-1)
            true=(xyz[:,offset:]-xyz[:,:-offset]).norm(dim=-1)
            return (F.smooth_l1_loss(pred*10,true*10,reduction='none')*weight).sum()/weight.sum().clamp_min(1)
        bond=distance_loss(1); local=(distance_loss(2)+distance_loss(3)+distance_loss(4))/3
        total=seq+mse+0.2*bond+0.1*local
        return total,{'sequence_ce':seq.detach(),'velocity_mse':mse.detach(),'backbone_loss':bond.detach(),'local_geometry_loss':local.detach()}

def load_example(root,row):
    with np.load(root/row['Graph_path'],allow_pickle=False) as z:
        assert str(z['sequence'].item())==row['Sequence']; xyz=z['coords'].astype(np.float32); confidence=np.nan_to_num(z['plddt'].astype(np.float32),nan=0)/100
    # Observed properties only: no target sequence embedding or in-sample pseudo-label conditioning.
    p=np.array([row.get(t+'_observed',np.nan) for t in TASKS],dtype=np.float32); pm=np.isfinite(p); p=np.nan_to_num(p,nan=0); assert np.isin(p,[0,1]).all(); return np.array([AA.index(a) for a in row['Sequence']],dtype=np.int64),xyz,p,pm.astype(np.float32),confidence.clip(0,1)
def collate(examples):
    B=len(examples); L=max(len(e[0]) for e in examples); tokens=torch.zeros(B,L,dtype=torch.long); xyz=torch.zeros(B,L,3); mask=torch.zeros(B,L,dtype=torch.bool); conf=torch.zeros(B,L); p=[]; pm=[]
    for i,(s,x,v,m,c) in enumerate(examples):
        n=len(s); tokens[i,:n]=torch.from_numpy(s); xyz[i,:n]=torch.from_numpy(x); mask[i,:n]=True; conf[i,:n]=torch.from_numpy(c); p.append(v); pm.append(m)
    return tokens,center(xyz,mask)/10,mask,torch.tensor(np.stack(p)),torch.tensor(np.stack(pm)),conf
