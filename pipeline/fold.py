from pathlib import Path
import os, json, hashlib, gc, subprocess, sys, importlib.util
from google.colab import drive
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
for mod,pkg in [('Bio','biopython'),('transformers','transformers==4.48.3'),('accelerate','accelerate'),('huggingface_hub','huggingface_hub')]:
    if importlib.util.find_spec(mod) is None: subprocess.check_call([sys.executable,'-m','pip','install','-q',pkg])
import torch, pandas as pd, numpy as np
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from transformers import AutoTokenizer, EsmForProteinFolding
from huggingface_hub import HfApi
from tqdm.auto import tqdm
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"])
SRC=ROOT/'results/step30_integrated/c8224ff512f0740d346b'
assert json.loads((SRC/'status.json').read_text())['completed']
g=pd.read_csv(SRC/'generated.csv'); c=pd.read_csv(SRC/'controls.csv'); train=pd.read_parquet(ROOT/'dataset/final/biogeodiff_v2/generative_train.parquet').set_index('Entry')
assert len(g)==len(c)==100 and g.ID.is_unique and c.ID.is_unique
rows=[dict(ID=r.ID,Group='generated',Sequence=r.Sequence) for r in g.itertuples()]+[dict(ID='natural_'+r.ID,Group='natural',Sequence=train.loc[r.ID,'Sequence']) for r in c.itertuples()]
assert all(set(r['Sequence'])<=set('ACDEFGHIKLMNPQRSTVWY') for r in rows)
OUT=ROOT/'results/step32a_esmfold'/hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()[:20]; OUT.mkdir(parents=True,exist_ok=True)
def write(p,s):
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(s); os.replace(t,p)
revfile=OUT/'revision.txt'; rev=revfile.read_text().strip() if revfile.exists() else HfApi().model_info('facebook/esmfold_v1').sha
write(revfile,rev); write(OUT/'manifest.csv',pd.DataFrame(rows).to_csv(index=False))
parser=PDBParser(QUIET=True)
def validate(p,seq):
    res=[r for r in parser.get_structure('p',str(p)).get_residues() if r.id[0]==' ' and 'CA' in r]
    assert ''.join(seq1(r.resname) for r in res)==seq
    ca=np.array([r['CA'].coord for r in res]); conf=np.array([r['CA'].bfactor for r in res]); assert np.isfinite(ca).all() and np.isfinite(conf).all() and ((conf>=0)&(conf<=100)).all()
    return dict(mean_CA_plddt=float(conf.mean()),fraction_plddt_ge70=float((conf>=70).mean()),fraction_plddt_ge90=float((conf>=90).mean()))
assert torch.cuda.is_available(), 'GPU required'
model=None; results=[]
for r in tqdm(rows,desc='Independent ESMFold predictions'):
    p=OUT/(r['ID']+'.pdb'); seq=r['Sequence']
    try:
        if p.exists():
            try: metrics=validate(p,seq)
            except Exception: p.unlink()
        if not p.exists():
            if model is None:
                tok=AutoTokenizer.from_pretrained('facebook/esmfold_v1',revision=rev)
                gc.collect(); torch.cuda.empty_cache()
                model=EsmForProteinFolding.from_pretrained('facebook/esmfold_v1',revision=rev,low_cpu_mem_usage=True,device_map={'':0},torch_dtype=torch.float32).eval(); model.esm.half(); model.trunk.set_chunk_size(16)
            with torch.inference_mode():
                inp=tok(seq,return_tensors='pt',add_special_tokens=False)['input_ids'].cuda(); pred=model(inp,num_recycles=4); text=model.output_to_pdb(pred)[0]; del pred,inp
            write(p,text); metrics=validate(p,seq)
        results.append(dict(**r,Length=len(seq),success=True,**metrics))
    except Exception as e:
        results.append(dict(**r,Length=len(seq),success=False,error=str(e))); gc.collect(); torch.cuda.empty_cache()
    write(OUT/'per_protein.csv',pd.DataFrame(results).to_csv(index=False))
df=pd.DataFrame(results); ok=df[df.success]; cols=['mean_CA_plddt','fraction_plddt_ge70','fraction_plddt_ge90']; summary=ok.groupby('Group')[cols].agg(['mean','std','count']) if len(ok) else pd.DataFrame(); write(OUT/'summary.csv',summary.to_csv()); write(OUT/'status.json',json.dumps(dict(completed=len(ok)==200,success=int(len(ok)),expected=200,model='facebook/esmfold_v1',revision=rev,recycles=4,experimental_validation=False),indent=2)); print(summary); print('Success:',len(ok),'/200'); print('Saved:',OUT)
