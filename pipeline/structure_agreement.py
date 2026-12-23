# ============================================================
# BIOGEODIFF V6
# STEP 32D — RMSD AND TM-SCORE EVALUATION
# ============================================================

from pathlib import Path
import sys
import subprocess
import json
import hashlib
import numpy as np
import pandas as pd

from tqdm.auto import tqdm
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

try:
    from tmtools import tm_align
except ImportError:
    subprocess.check_call([
        sys.executable, "-m", "pip",
        "install", "-q", "tmtools"
    ])
    from tmtools import tm_align

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

RAW = ROOT / (
    "results/step30_integrated/"
    "c8224ff512f0740d346b"
)

REFINED = ROOT / (
    "results/step30b_refinement/"
    "ceb2ac0cb6dcb7c6b620"
)

FOLDED = ROOT / (
    "results/step32a_esmfold/"
    "9f6e98bd8671ac19d658"
)

STRUCTURES = ROOT / "dataset/structures"

OUT = ROOT / "results/step32d_structural_comparison"
OUT.mkdir(parents=True, exist_ok=True)

CACHE = OUT / "checkpoints"
CACHE.mkdir(exist_ok=True)

print("=" * 70)
print("BIOGEODIFF — RMSD AND TM-SCORE EVALUATION")
print("=" * 70)

for path in [RAW, REFINED, FOLDED, STRUCTURES]:
    assert path.exists(), f"Missing: {path}"

# ============================================================
# 1. LOAD VERIFIED MANIFEST
# ============================================================

MANIFEST = (
    ROOT / "results/step32b_fix_ramachandran/"
    "structure_manifest.csv"
)

manifest = pd.read_csv(MANIFEST)

assert len(manifest) == 400
assert not manifest.duplicated(
    ["Group", "ID"]
).any()

groups = {
    group: data.set_index("ID")
    for group, data in manifest.groupby("Group")
}

for group, data in groups.items():
    assert len(data) == 100
    print(group, len(data))

parser = PDBParser(QUIET=True)

# ============================================================
# 2. STRUCTURE LOADING
# ============================================================

def load_pdb(path, expected_sequence):

    structure = parser.get_structure(
        "protein", str(path)
    )

    models = list(structure.get_models())

    assert len(models) == 1

    residues = [
        r for r in models[0].get_residues()
        if r.id[0] == " " and "CA" in r
    ]

    sequence = "".join(
        seq1(r.resname) for r in residues
    )

    assert sequence == expected_sequence, (
        f"Sequence mismatch: {path}"
    )

    coords = np.asarray(
        [r["CA"].coord for r in residues],
        dtype=np.float64
    )

    assert coords.shape == (len(sequence), 3)
    assert np.isfinite(coords).all()

    return coords


def load_native(accession, expected_sequence):

    path = STRUCTURES / f"{accession}.npz"

    assert path.exists(), f"Missing: {path}"

    with np.load(path, allow_pickle=False) as data:

        sequence = str(data["sequence"].item())

        assert sequence == expected_sequence, (
            f"Native sequence mismatch: {accession}"
        )

        coords = np.asarray(
            data["coords"],
            dtype=np.float64
        )

    assert coords.shape == (len(sequence), 3)
    assert np.isfinite(coords).all()

    return coords


def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

# ============================================================
# 3. KABSCH ALIGNMENT
# ============================================================

def kabsch_metrics(a, b):

    assert a.shape == b.shape

    a0 = a - a.mean(axis=0)
    b0 = b - b.mean(axis=0)

    u, _, vt = np.linalg.svd(a0.T @ b0)

    correction = np.eye(3)

    correction[-1, -1] = np.sign(
        np.linalg.det(u @ vt)
    )

    rotation = u @ correction @ vt

    aligned = a0 @ rotation

    distances = np.linalg.norm(
        aligned - b0,
        axis=1
    )

    return {
        "CA_RMSD_A": float(
            np.sqrt(np.mean(distances ** 2))
        ),

        "Mean_CA_deviation_A":
            float(distances.mean()),

        "Median_CA_deviation_A":
            float(np.median(distances)),

        "Fraction_CA_within_2A":
            float((distances <= 2).mean()),

        "Fraction_CA_within_4A":
            float((distances <= 4).mean()),

        "Fraction_CA_within_8A":
            float((distances <= 8).mean())
    }

# ============================================================
# 4. BUILD 400 STRUCTURAL COMPARISONS
# ============================================================

pairs = []

raw = groups["raw_generated"]
refined = groups["refined_generated"]
folded = groups["refolded_generated"]
natural = groups["refolded_natural"]

assert set(raw.index) == set(refined.index)
assert set(raw.index) == set(folded.index)

for protein_id in raw.index:

    sequence = str(raw.loc[protein_id, "Sequence"])

    assert sequence == str(
        refined.loc[protein_id, "Sequence"]
    )

    assert sequence == str(
        folded.loc[protein_id, "Sequence"]
    )

    raw_path = raw.loc[protein_id, "PDB_path"]

    refined_path = refined.loc[
        protein_id, "PDB_path"
    ]

    folded_path = folded.loc[
        protein_id, "PDB_path"
    ]

    for comparison, path_a, path_b in [

        (
            "raw_vs_refined",
            raw_path,
            refined_path
        ),

        (
            "raw_vs_esmfold",
            raw_path,
            folded_path
        ),

        (
            "refined_vs_esmfold",
            refined_path,
            folded_path
        )
    ]:

        pairs.append({
            "ID": protein_id,
            "Comparison": comparison,
            "Sequence": sequence,
            "Length": len(sequence),
            "Path_A": str(path_a),
            "Path_B": str(path_b),
            "Native_A": False
        })

for protein_id, row in natural.iterrows():

    accession = str(protein_id).removeprefix(
        "natural_"
    )

    sequence = str(row.Sequence)

    pairs.append({
        "ID": protein_id,
        "Comparison": "natural_alphafold_vs_esmfold",
        "Sequence": sequence,
        "Length": len(sequence),
        "Path_A": str(
            STRUCTURES / f"{accession}.npz"
        ),
        "Path_B": str(row.PDB_path),
        "Native_A": True,
        "Accession": accession
    })

pairs = pd.DataFrame(pairs)

assert len(pairs) == 400

pairs.to_csv(
    OUT / "comparison_manifest.csv",
    index=False
)

print("\nCOMPARISON GROUPS")
print(pairs.Comparison.value_counts())

# ============================================================
# 5. SMOKE TEST
# ============================================================

row = pairs.iloc[0]

coords = load_pdb(
    row.Path_A, row.Sequence
)

identity = kabsch_metrics(coords, coords)

assert identity["CA_RMSD_A"] < 1e-6

tm_identity = tm_align(
    coords,
    coords,
    row.Sequence,
    row.Sequence
)

assert tm_identity.tm_norm_chain1 > 0.999

print("\nKabsch identity test: PASSED")
print("TM-align identity test: PASSED")

# ============================================================
# 6. PAIRWISE STRUCTURAL EVALUATION
# ============================================================

def evaluate(row):

    fingerprint = hashlib.sha256(
        (
            "STEP32D_V1"
            + row.Comparison
            + row.Sequence
            + file_hash(row.Path_A)
            + file_hash(row.Path_B)
        ).encode()
    ).hexdigest()[:20]

    checkpoint = CACHE / (
        f"{row.Comparison}_{row.ID}_"
        f"{fingerprint}.json"
    )

    if checkpoint.exists():

        saved = json.loads(
            checkpoint.read_text()
        )

        if saved.get("success"):
            return saved

    if row.Native_A:

        a = load_native(
            row.Accession,
            row.Sequence
        )

    else:

        a = load_pdb(
            row.Path_A,
            row.Sequence
        )

    b = load_pdb(
        row.Path_B,
        row.Sequence
    )

    metrics = kabsch_metrics(a, b)

    tm = tm_align(
        a,
        b,
        row.Sequence,
        row.Sequence
    )

    aligned_count = sum(
        x != "-" and y != "-"
        for x, y in zip(tm.seqxA, tm.seqyA)
    )

    result = {
        "ID": row.ID,
        "Comparison": row.Comparison,
        "Length": row.Length,

        **metrics,

        "TM_score_chain1":
            float(tm.tm_norm_chain1),

        "TM_score_chain2":
            float(tm.tm_norm_chain2),

        "TM_align_RMSD_A":
            float(tm.rmsd),

        "TM_aligned_residues":
            int(aligned_count),

        "TM_alignment_coverage":
            float(aligned_count / row.Length),

        "Sequence_identity_verified": True,

        "success": True
    }

    for key in [
        "TM_score_chain1",
        "TM_score_chain2",
        "TM_alignment_coverage"
    ]:

        assert 0 <= result[key] <= 1.000001

    for key in [
        "CA_RMSD_A",
        "TM_align_RMSD_A"
    ]:

        assert np.isfinite(result[key])
        assert result[key] >= 0

    temporary = checkpoint.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(result)
    )

    temporary.replace(checkpoint)

    return result

# ============================================================
# 7. RUN ALL COMPARISONS
# ============================================================

results = []
errors = []

for row in tqdm(
    pairs.itertuples(index=False),
    total=len(pairs),
    desc="Structural comparisons"
):

    try:

        results.append(evaluate(row))

    except Exception as error:

        errors.append({
            "ID": row.ID,
            "Comparison": row.Comparison,
            "Error": str(error)
        })

df = pd.DataFrame(results)

df.to_csv(
    OUT / "per_protein.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["ID", "Comparison", "Error"]
).to_csv(
    OUT / "failed_comparisons.csv",
    index=False
)

assert not df.empty

# ============================================================
# 8. GROUP-LEVEL STATISTICS
# ============================================================

summary_rows = []

for group, data in df.groupby("Comparison"):

    summary_rows.append({

        "Comparison": group,

        "Proteins": len(data),

        "Mean_CA_RMSD_A":
            data.CA_RMSD_A.mean(),

        "SD_CA_RMSD_A":
            data.CA_RMSD_A.std(),

        "Median_CA_RMSD_A":
            data.CA_RMSD_A.median(),

        "Mean_TM_score":
            data.TM_score_chain1.mean(),

        "SD_TM_score":
            data.TM_score_chain1.std(),

        "Median_TM_score":
            data.TM_score_chain1.median(),

        "Mean_TM_align_RMSD_A":
            data.TM_align_RMSD_A.mean(),

        "Mean_TM_alignment_coverage":
            data.TM_alignment_coverage.mean(),

        "Pct_TM_score_ge_0_5":
            100 * (
                data.TM_score_chain1 >= 0.5
            ).mean(),

        "Pct_TM_score_below_0_3":
            100 * (
                data.TM_score_chain1 < 0.3
            ).mean(),

        "Mean_pct_CA_within_2A":
            100 * data.Fraction_CA_within_2A.mean(),

        "Mean_pct_CA_within_4A":
            100 * data.Fraction_CA_within_4A.mean()
    })

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUT / "summary.csv",
    index=False
)

# ============================================================
# 9. PAIRED REFINEMENT COMPARISON
# ============================================================

before = df[
    df.Comparison == "raw_vs_esmfold"
]

after = df[
    df.Comparison == "refined_vs_esmfold"
]

paired = before.merge(
    after,
    on="ID",
    suffixes=("_raw", "_refined"),
    validate="one_to_one"
)

paired["Delta_RMSD_A"] = (
    paired.CA_RMSD_A_refined
    - paired.CA_RMSD_A_raw
)

paired["Delta_TM_score"] = (
    paired.TM_score_chain1_refined
    - paired.TM_score_chain1_raw
)

paired.to_csv(
    OUT / "paired_refinement_comparison.csv",
    index=False
)

paired_summary = {

    "Matched_proteins": len(paired),

    "Mean_delta_RMSD_A":
        float(paired.Delta_RMSD_A.mean()),

    "Mean_delta_TM_score":
        float(paired.Delta_TM_score.mean()),

    "Proteins_with_lower_RMSD":
        int((paired.Delta_RMSD_A < 0).sum()),

    "Proteins_with_higher_TM_score":
        int((paired.Delta_TM_score > 0).sum())
}

(OUT / "paired_summary.json").write_text(
    json.dumps(paired_summary, indent=2)
)

# ============================================================
# 10. FINAL STATUS
# ============================================================

status = {

    "step": "32D",

    "expected_comparisons": 400,

    "successful_comparisons": len(df),

    "failed_comparisons": len(errors),

    "completed": len(df) == 400,

    "kabsch_identity_test_passed": True,

    "tm_align_identity_test_passed": True,

    "sequence_identity_verified": True,

    "paired_refinement_comparison_completed":
        len(paired) == 100,

    "natural_reference":
        "AlphaFoldDB predicted structures",

    "experimental_reference": False,

    "independent_experimental_validation": False,

    "original_structures_modified": False
}

(OUT / "STEP32D_STATUS.json").write_text(
    json.dumps(status, indent=2)
)

print("\n" + "=" * 70)
print("STRUCTURAL COMPARISON RESULTS")
print("=" * 70)

print(
    summary.round(6).to_string(index=False)
)

print("\nPAIRED REFINEMENT COMPARISON")

print(json.dumps(paired_summary, indent=2))

print("\n" + "=" * 70)
print("STEP 32D — FINAL STATUS")
print("=" * 70)

print(json.dumps(status, indent=2))

print("\nSaved:", OUT)