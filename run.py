#!/usr/bin/env python3
"""Explicit stage runner for the original BioGeoDiff V6 experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parent
STAGES = json.loads((REPO / "docs/stages.json").read_text())
PROV = json.loads((REPO / "reported_results/provenance.json").read_text())
# These two final scripts were generated in historical Colab memory and saved
# on the original Drive. Do not silently substitute earlier implementations.
DRIVE_SCRIPTS = {
    "rama-final": "scripts/BioGeoDiff_Step32B_FIX_V2.py",
    "xray-rama-final": "scripts/BioGeoDiff_Step32E3_FIX_V3.py",
}
BASE = "dataset/final/biogeodiff_v2"
SPLITS = [f"{BASE}/generative_{s}.parquet" for s in ("train", "validation", "test")]
MODEL_FILES = [PROV["geometry_initializer"], PROV["decoder_initializer"]]
ORIGINAL_CKPT = PROV["checkpoint_path"]
GEN = "results/step30_integrated/c8224ff512f0740d346b"
PRECHECKS = {
    "train": SPLITS[:2]+MODEL_FILES,
    "test": SPLITS+MODEL_FILES+[ORIGINAL_CKPT],
    "generate": SPLITS+MODEL_FILES+[ORIGINAL_CKPT],
    "ablation": [SPLITS[2],ORIGINAL_CKPT,"results/step29_integrated/67e14f5c54e8b4f365db/per_protein.csv"],
    "refine": [f"{GEN}/generated.csv",f"{GEN}/status.json"],
    "fold": [SPLITS[0],f"{GEN}/generated.csv",f"{GEN}/controls.csv",f"{GEN}/status.json"],
    "properties": [SPLITS[0],f"{GEN}/generated.csv",f"{GEN}/controls.csv"],
}
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()
def root_path(value):
    if not value:
        raise SystemExit("Supply --root or set BIOGEODIFF_ROOT to your original experiment data directory.")
    root=Path(value).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Experiment directory not found: {root}")
    if root==REPO or REPO in root.parents:
        raise SystemExit("Use a separate data directory, outside the public repository.")
    return root
def check(root, deep=False):
    check_list=SPLITS+MODEL_FILES+[ORIGINAL_CKPT]
    missing=[p for p in check_list if not (root/p).is_file()]
    print("Integrated model artifact preflight:")
    for p in check_list:
        print(f"  {'MISSING' if p in missing else 'FOUND  '} {p}")
    errors=list(missing)
    core=REPO/"models/geometry_core.py"
    if sha(core)!=PROV["extracted_base_source_sha256"]:
        errors.append("bundled geometry source checksum mismatch")
    for path,key in [(ORIGINAL_CKPT,"checkpoint_sha256"),(PROV["generation_path"],"generation_csv_sha256")]:
        p=root/path
        if p.is_file():
            actual=sha(p)
            good=actual==PROV[key]
            print(f"  {'MATCH' if good else 'MISMATCH'} SHA-256: {path}")
            if not good: errors.append(path+" (hash mismatch)")
    if deep and not any(x in missing for x in SPLITS):
        import pandas as pd
        from itertools import combinations
        sets={}
        for s,expected in (("train",7468),("validation",1242),("test",1252)):
            df=pd.read_parquet(root/f"{BASE}/generative_{s}.parquet")
            assert {"Entry","Sequence","Split","Cluster_ID"} <= set(df.columns)
            assert len(df)==expected and df.Entry.is_unique and df.Split.eq(s).all()
            assert df.Cluster_ID.notna().all() and df.Sequence.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+").all()
            if s=="test": assert df.Sequence.str.len().sum()==314810
            sets[s]=(set(df.Cluster_ID),set(df.Sequence))
            bad=[id for id in df.Entry if not (root/"dataset/structures"/(str(id)+".npz")).is_file()]
            print(f"  {s}: {len(df)} proteins, {len(bad)} missing structure NPZs")
            if bad: errors.append(s+" missing structure files")
        for a,b in combinations(sets,2):
            assert not sets[a][0]&sets[b][0], f"Cluster overlap: {a}/{b}"
            assert not sets[a][1]&sets[b][1], f"Exact-sequence overlap: {a}/{b}"
        print("  Split counts, residue count and split-level homology/exact-sequence separation checks passed.")
    for k,p in DRIVE_SCRIPTS.items():
        print(f"  {'FOUND' if (root/p).exists() else 'NOT INCLUDED'} final historical script: {p}")
    if errors:
        print("Preflight failed: restore the authentic original artifacts. No substitute data are used.")
        return 1
    print("Core artifacts found; model/checkpoint compatibility is additionally checked by the historical scripts.")
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["list","check","collect-checkpoints","restore-checkpoints"]+list(STAGES)+list(DRIVE_SCRIPTS))
    p.add_argument("--root",default=os.environ.get("BIOGEODIFF_ROOT"))
    p.add_argument("--deep",action="store_true",help="For check: also validate split tables and presence of per-protein structure NPZs.")
    p.add_argument("--confirm-training",action="store_true",help="Required for stages that train models or resume checkpoints.")
    args=p.parse_args()
    if args.stage=="list":
        for k,v in STAGES.items():
            print(f"{k:26} {v['description']}")
        print("collect-checkpoints         Copy real original weights into checkpoints/")
        print("restore-checkpoints         Restore collected weights into the experiment root")
        for k,v in DRIVE_SCRIPTS.items(): print(f"{k:26} Requires original Drive script: {v}")
        return 0
    root=root_path(args.root)
    if args.stage=="check": return check(root,args.deep)
    if args.stage in {"collect-checkpoints","restore-checkpoints"}:
        from checkpoint_manager import transfer
        transfer(root, export=args.stage=="collect-checkpoints")
        return 0
    if args.stage in {"train","property-train","toxicity-train"} and not args.confirm_training:
        raise SystemExit("Training writes/resumes checkpoints. Use a separate working data copy and add --confirm-training.")
    for name in PRECHECKS.get(args.stage,[]):
        if not (root/name).is_file():
            raise SystemExit(f"Missing required original input: {name}")
    if args.stage in {"test","generate","ablation"} and sha(root/ORIGINAL_CKPT)!=PROV["checkpoint_sha256"]:
        raise SystemExit("The checkpoint is not the archived Integrated V6 checkpoint. This release does not silently substitute new models.")
    # Existing-source files contain older Drive paths. They are not automatically
    # run on a different root; the user must check the paths before executing.
    if args.stage in DRIVE_SCRIPTS:
        f=root/DRIVE_SCRIPTS[args.stage]
        if not f.is_file():
            raise SystemExit(f"Missing exact historical script: {f}. See docs/REPRODUCIBILITY.md.")
        raise SystemExit(f"Historical generated script is available at {f}. Review its original paths and run it in the mounted Colab session; this wrapper does not rewrite that external file.")
    env=os.environ.copy()
    env.update(BIOGEODIFF_ROOT=str(root),PYTHONUNBUFFERED="1",MPLBACKEND="Agg")
    f=REPO/STAGES[args.stage]["path"]
    print(f"Running {args.stage}: {f.relative_to(REPO)}\nData root: {root}",flush=True)
    return subprocess.call([sys.executable,str(f)], env=env, cwd=REPO)
if __name__=="__main__":
    raise SystemExit(main())
