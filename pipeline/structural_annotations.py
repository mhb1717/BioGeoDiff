# Step 13: parallel DSSP and relative accessibility; compatible with original checkpoints.
from pathlib import Path
import json, os, shutil, subprocess, sys, hashlib, tempfile, gzip
import numpy as np
import pandas as pd
from google.colab import drive
from tqdm.auto import tqdm
if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
ROOT=Path(__import__("os").environ["BIOGEODIFF_ROOT"]); D=ROOT/'dataset'; R=ROOT/'reports'; OUT=D/'properties/structural_annotations'; OUT.mkdir(parents=True,exist_ok=True)
# Enable only if potential energy is required; not folding free energy.
CALCULATE_ENERGY=False
PDB_ROOTS=[ROOT,ROOT.parent]
subprocess.run([sys.executable,'-m','pip','install','-q','biopython']+(['openmm','pdbfixer'] if CALCULATE_ENERGY else []),check=True)
if not shutil.which('mkdssp'): subprocess.run(['apt-get','-qq','update'],check=True); subprocess.run(['apt-get','-qq','install','-y','dssp'],check=True)
from Bio.PDB import PDBParser,DSSP
from Bio.SeqUtils import seq1
s12=json.loads((R/'human_property_prediction_statistics.json').read_text()); assert s12['completed']; h=pd.read_parquet(ROOT/s12['output']); assert h.Entry.is_unique
master=pd.read_csv(D/'processed/master_human_proteins.csv',low_memory=False); assert master.Entry.is_unique
cols=[c for c in master.columns if c in ['Gene Ontology (biological process)','Gene Ontology (molecular function)','Gene Ontology (cellular component)','EC number','Active site','Binding site','Metal binding','Subcellular location [CC]','GO biological process','Transmembrane','Intramembrane'] or c.startswith('Gene Ontology')]
annotations=master[['Entry']+cols].rename(columns={c:'UniProt_'+c for c in cols}); h=h.merge(annotations,on='Entry',how='left',validate='one_to_one')
# Discover original all-atom files; never reconstruct fake side chains from CA graphs.
paths={}
for base in PDB_ROOTS:
    for folder in ['pdb_new','renamed_pdb','dataset/raw','dataset/structures']:
        p=base/folder
        if not p.exists(): continue
        for f in p.rglob('*'):
            if f.name.endswith(('.pdb','.pdb.gz')):
                name=f.name.split('.pdb')[0]; acc=name.split('-')[1] if name.startswith('AF-') else name; paths.setdefault(acc,[]).append(f)
dssp_version=subprocess.check_output(['mkdssp','--version'],text=True).strip()
if CALCULATE_ENERGY:
    from pdbfixer import PDBFixer
    from openmm import app,unit,VerletIntegrator,Context,Platform
    ff=app.ForceField('amber14-all.xml','implicit/obc2.xml')
def energy(path):
    fixer=PDBFixer(filename=str(path)); fixer.findMissingResidues(); fixer.missingResidues={}; fixer.findNonstandardResidues(); fixer.replaceNonstandardResidues(); fixer.removeHeterogens(False); fixer.findMissingAtoms(); fixer.addMissingAtoms(); fixer.addMissingHydrogens(7.0)
    system=ff.createSystem(fixer.topology,nonbondedMethod=app.NoCutoff,constraints=None); integrator=VerletIntegrator(.001*unit.picoseconds)
    try: context=Context(system,integrator,Platform.getPlatformByName('CUDA'))
    except Exception: context=Context(system,integrator,Platform.getPlatformByName('CPU'))
    context.setPositions(fixer.positions); value=context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole); del context,integrator
    if not np.isfinite(value): raise ValueError('Nonfinite energy')
    return value,system.getNumParticles()
# Threads overlap Drive I/O and independent mkdssp subprocesses.
from concurrent.futures import ThreadPoolExecutor
import time
try: cores=len(os.sched_getaffinity(0))
except AttributeError: cores=os.cpu_count() or 2
WORKERS=max(1,min(cores,8))
if CALCULATE_ENERGY: WORKERS=1  # avoid concurrent GPU contexts
print(f'CPU cores: {cores}; parallel workers: {WORKERS}; energy: {CALCULATE_ENERGY}',flush=True)
def process_one(row):
    rec=dict(Entry=row.Entry,DSSP_status='original_PDB_missing',Energy_status='not_requested' if not CALCULATE_ENERGY else 'original_PDB_missing')
    for path in sorted(set(paths.get(row.Entry,[])),key=str,reverse=True):
        fingerprint=hashlib.sha256((str(path)+str(path.stat().st_size)+str(path.stat().st_mtime_ns)+row.Sequence+dssp_version+str(CALCULATE_ENERGY)).encode()).hexdigest(); cache=OUT/f'{row.Entry}_{fingerprint[:16]}.json'
        if cache.exists():
            try:
                saved=json.loads(cache.read_text())
                if saved.get('Entry')==row.Entry and saved.get('DSSP_status')=='success':
                    vals=[saved[k] for k in ('Helix_fraction','Sheet_fraction','Coil_fraction','Mean_relative_solvent_accessibility')]
                    if all(np.isfinite(vals)) and all(0<=v<=1+1e-8 for v in vals) and abs(sum(vals[:3])-1)<1e-6:
                        return saved, True
            except (ValueError, KeyError, OSError, TypeError): pass
        try:
            with tempfile.TemporaryDirectory(dir='/content') as tmp:
                local=Path(tmp)/'protein.pdb'; local.write_bytes(gzip.open(path,'rb').read() if path.suffix=='.gz' else path.read_bytes()); model=PDBParser(QUIET=True).get_structure(row.Entry,local)[0]
                chains=[c for c in model if ''.join(seq1(r.resname) for r in c if r.id[0]==' ' and 'CA' in r)==row.Sequence]; assert len(chains)==1,'No unique exact sequence chain'; chain=chains[0]
                # Require actual side-chain atoms for non-glycine residues.
                assert all('CB' in r for r in chain if r.id[0]==' ' and r.resname!='GLY' and 'CA' in r),'Missing side-chain CB atoms'
                # Verify coordinates against the matched Step 03 structure.
                with np.load(D/'structures'/f'{row.Entry}.npz',allow_pickle=False) as z: xyz=z['coords']
                ca=np.array([r['CA'].coord for r in chain if r.id[0]==' ' and 'CA' in r]); assert ca.shape==xyz.shape and np.allclose(ca,xyz,atol=.002,rtol=0),'Coordinates differ from verified structure'
                # DSSP requires HEADER for some versions.
                if not local.read_bytes().startswith(b'HEADER'): local.write_bytes(b'HEADER    PROTEIN\n'+local.read_bytes())
                d=DSSP(model,str(local),dssp='mkdssp'); vals=[d[k] for k in d.keys() if k[0]==chain.id]; assert len(vals)==len(row.Sequence),'Incomplete DSSP coverage'
                ss=[v[2] for v in vals]; n=len(ss); helix=sum(x in 'HGI' for x in ss)/n; sheet=sum(x in 'EB' for x in ss)/n
                rec.update(DSSP_status='success',DSSP_coverage=1.,Helix_fraction=helix,Sheet_fraction=sheet,Coil_fraction=1-helix-sheet,Mean_relative_solvent_accessibility=float(np.mean([v[3] for v in vals])),Original_PDB=str(path),DSSP_version=dssp_version)
                # Relative accessibility is not absolute SASA. Keep absolute SASA unknown.
                if CALCULATE_ENERGY:
                    try:
                        e,a=energy(local); rec.update(Energy_status='success',Potential_energy_kJ_mol=e,Potential_energy_per_atom_kJ_mol=e/a,Energy_atom_count=a,Energy_method='AMBER14 OBC2 single-point prepared structure pH7')
                    except Exception as exc: rec.update(Energy_status='failed',Energy_error=str(exc))
                temp=cache.with_suffix('.tmp'); temp.write_text(json.dumps(rec,allow_nan=False)); os.replace(temp,cache); break
        except Exception as exc: rec.update(DSSP_status='failed',DSSP_error=str(exc))
    return rec, False

records=[]; reused=0; rows=list(h.itertuples(index=False)); started=time.monotonic()
# Bounded batches avoid scheduling the entire dataset at once.
with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    with tqdm(total=len(rows),desc='All-atom annotations (parallel)') as progress:
        for start in range(0,len(rows),max(32,WORKERS*8)):
            for rec, cached in pool.map(process_one,rows[start:start+max(32,WORKERS*8)]):
                records.append(rec); reused+=int(cached); progress.update(1)
                progress.set_postfix(reused=reused, refresh=False)
                if len(records)%250==0:
                    tmp=OUT/'partial.tmp.parquet'; pd.DataFrame(records).to_parquet(tmp,index=False); os.replace(tmp,OUT/'partial.parquet')
print(f'Reused {reused} existing checkpoints; elapsed {(time.monotonic()-started)/60:.1f} min')
f=pd.DataFrame(records); f.to_csv(OUT/'structural_annotation_audit.csv',index=False)
for c in ['Helix_fraction','Sheet_fraction','Coil_fraction','Mean_relative_solvent_accessibility','Potential_energy_kJ_mol','Potential_energy_per_atom_kJ_mol']:
    if c not in f: f[c]=np.nan
    h=h.drop(columns=[c],errors='ignore')
h=h.merge(f,on='Entry',how='left',validate='one_to_one',suffixes=('','_step13'))
for c in ['Helix_fraction','Sheet_fraction','Coil_fraction','Mean_relative_solvent_accessibility','Potential_energy_kJ_mol','Potential_energy_per_atom_kJ_mol']: h[c+'_mask']=h[c].notna().astype('int8')
ok=h.DSSP_status.eq('success'); assert np.allclose(h.loc[ok,['Helix_fraction','Sheet_fraction','Coil_fraction']].sum(axis=1),1)
output=OUT/'human_structural_annotated.parquet'; tmp=output.with_suffix('.tmp.parquet'); h.to_parquet(tmp,index=False); os.replace(tmp,output)
stats=dict(processing_completed=True,human_proteins=len(h),DSSP_success=int(ok.sum()),DSSP_complete=bool(ok.all()),energy_requested=CALCULATE_ENERGY,energy_success=int(f.Energy_status.eq('success').sum()),UniProt_columns=cols,output=str(output.relative_to(ROOT)),Ramachandran_independent_validation_completed=False,absolute_SASA_completed=False,final_dataset_complete=False)
(R/'structural_annotation_statistics.json').write_text(json.dumps(stats,indent=2)); print(json.dumps(stats,indent=2)); print('BIOGEODIFF STEP 13 PROCESSING FINISHED; review missing properties before final integration')
