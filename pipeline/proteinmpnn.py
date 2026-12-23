from pathlib import Path
import subprocess, sys, json, os, hashlib
import numpy as np, pandas as pd, torch
from tqdm.auto import tqdm
from google.colab import drive
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"])
OUT=Path((ROOT/'results/final_revision_path.txt').read_text().strip())/'proteinmpnn'; OUT.mkdir(exist_ok=True)
assert torch.cuda.is_available(), 'Enable GPU'
repo=Path('/content/ProteinMPNN')
if not (repo/'protein_mpnn_utils.py').exists(): subprocess.run(['git','clone','https://github.com/dauparas/ProteinMPNN.git',str(repo)],check=True)
sys.path.insert(0,str(repo))
from protein_mpnn_utils import ProteinMPNN
weight=repo/'vanilla_model_weights/v_48_020.pt'
assert weight.exists(), weight
ck=torch.load(weight,map_location='cpu',weights_only=True)
model=ProteinMPNN(num_letters=21,node_features=128,edge_features=128,hidden_dim=128,num_encoder_layers=3,num_decoder_layers=3,augment_eps=0.,k_neighbors=ck['num_edges']).cuda().eval(); model.load_state_dict(ck['model_state_dict'])
D=ROOT/'dataset/final/biogeodiff_v2'; test=pd.read_parquet(D/'generative_test.parquet'); train=pd.read_parquet(D/'generative_train.parquet'); assert not set(test.Cluster_ID)&set(train.Cluster_ID)
AA='ACDEFGHIKLMNPQRSTVWYX'; config={'weight_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'test_sha256':hashlib.sha256((D/'generative_test.parquet').read_bytes()).hexdigest(),'seed':42,'protocol':'clean_backbone_autoregressive_teacher_forced_and_sampled_T0.1'}
path=OUT/'configuration.json'
if path.exists(): assert json.loads(path.read_text())==config,'Existing benchmark configuration differs'
else: path.write_text(json.dumps(config,indent=2))
records=OUT/'records'; records.mkdir(exist_ok=True)
with torch.inference_mode():
 for i,r in enumerate(tqdm(test.itertuples(index=False),total=len(test),desc='ProteinMPNN held-out')):
    dest=records/(r.Entry+'.json')
    if dest.exists(): continue
    with np.load(ROOT/'dataset/structures'/f'{r.Entry}.npz',allow_pickle=False) as z:
      seq=str(z['sequence'].item()); x=z['backbone_coords']; mask=z['backbone_mask']
    assert seq==r.Sequence and x.shape==(len(seq),4,3) and np.isfinite(x).all() and np.asarray(mask).all(),r.Entry
    L=len(seq); X=torch.tensor(x,dtype=torch.float32,device='cuda')[None]; S=torch.tensor([[AA.index(a) for a in seq]],device='cuda'); M=torch.ones((1,L),device='cuda'); idx=torch.arange(L,device='cuda')[None]; chain=torch.ones_like(idx); g=torch.Generator(device='cuda').manual_seed(42+i); noise=torch.randn((1,L),device='cuda',generator=g)
    logp=model(X,S,M,M,idx,chain,noise); ce=float(-logp.gather(-1,S[...,None]).sum()); torch.manual_seed(42+i)
    sample=model.sample(X,noise,S,M,chain,idx,mask=M,temperature=0.1,omit_AAs_np=np.array([0.]*20+[1.]),bias_AAs_np=np.zeros(21),chain_M_pos=M,pssm_coef=torch.zeros_like(M),pssm_bias=torch.zeros((1,L,21),device='cuda'),pssm_multi=0.,pssm_log_odds_flag=False,pssm_log_odds_mask=torch.ones((1,L,21),device='cuda'),pssm_bias_flag=False,bias_by_res=torch.zeros((1,L,21),device='cuda'))['S']
    result=dict(Entry=r.Entry,n=L,ce=ce,teacher_forced_correct=int((logp.argmax(-1)==S).sum()),sample_correct=int((sample==S).sum()),sample_sequence=''.join(AA[j] for j in sample[0].tolist()))
    tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(result)); os.replace(tmp,dest)
f=pd.DataFrame([json.loads((records/(e+'.json')).read_text()) for e in test.Entry]); f.to_csv(OUT/'per_protein.csv',index=False)
s=dict(proteins=len(f),residues=int(f.n.sum()),teacher_forced_accuracy=float(f.teacher_forced_correct.sum()/f.n.sum()),sampled_recovery=float(f.sample_correct.sum()/f.n.sum()),teacher_forced_perplexity=float(np.exp(f.ce.sum()/f.n.sum())),clean_backbone=True,pretraining_overlap_unknown=True,comparable_to_noisy_joint_generation=False)
(OUT/'STEP23_COMPLETE.json').write_text(json.dumps(s,indent=2)); print(json.dumps(s,indent=2)); print(OUT)
