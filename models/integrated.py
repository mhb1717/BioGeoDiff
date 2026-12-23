"""BioGeoDiff integrated geometry, backbone reconstruction and residual fusion."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from . import geometry_core as mod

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

class Fusion(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(40,128),nn.GELU(),nn.Linear(128,20)); nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,e,g): return e+self.net(torch.cat((e,g),-1))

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
