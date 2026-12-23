# ============================================================
# BIOGEODIFF V6
# STEP 32A-FIX — ESMFOLD pLDDT SCALE AUDIT
# ============================================================

from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

from tqdm.auto import tqdm
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

SOURCE = ROOT / "results/step32a_esmfold"

OUT = ROOT / "results/step32a_fix_plddt"
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED = 200

# Set explicitly to "0-1" or "0-100" only if verified
# against the original model/export implementation.
CONFIRMED_SCALE = None

print("=" * 70)
print("BIOGEODIFF — ESMFOLD pLDDT SCALE AUDIT")
print("=" * 70)

assert SOURCE.exists(), f"Missing directory: {SOURCE}"

# ============================================================
# 1. LOCATE COMPLETED ESMFOLD RUN
# ============================================================

runs = []

for status_path in SOURCE.rglob("status.json"):

    try:

        status = json.loads(status_path.read_text())
        folder = status_path.parent

        if (
            status.get("completed") is True
            and (folder / "manifest.csv").exists()
        ):

            runs.append(folder)

    except Exception:
        continue

assert len(runs) == 1, (
    f"Expected one completed ESMFold run, found {len(runs)}. "
    f"Available runs: {runs}"
)

RUN = runs[0]

manifest = pd.read_csv(RUN / "manifest.csv")

assert len(manifest) == EXPECTED
assert manifest.ID.is_unique

assert {
    "ID", "Group", "Sequence"
}.issubset(manifest.columns)

print("Source run:", RUN)
print("Expected structures:", len(manifest))

# ============================================================
# 2. INDEX EXISTING PDB STRUCTURES
# ============================================================

pdb_index = {}

for path in RUN.rglob("*.pdb"):

    pdb_index.setdefault(path.stem, []).append(path)

parser = PDBParser(QUIET=True)

rows = []
errors = []
residue_values = {}

# ============================================================
# 3. READ ORIGINAL CA CONFIDENCE VALUES
# ============================================================

for row in tqdm(
    manifest.itertuples(index=False),
    total=len(manifest),
    desc="Auditing PDB confidence"
):

    protein_id = str(row.ID)
    sequence = str(row.Sequence)

    try:

        candidates = pdb_index.get(protein_id, [])

        if len(candidates) != 1:

            raise ValueError(
                f"Expected one PDB, found {len(candidates)}"
            )

        path = candidates[0]

        structure = parser.get_structure(
            protein_id,
            str(path)
        )

        models = list(structure.get_models())

        if len(models) != 1:
            raise ValueError("Unexpected model count")

        residues = [
            residue
            for residue in models[0].get_residues()
            if residue.id[0] == " "
            and "CA" in residue
        ]

        pdb_sequence = "".join(
            seq1(r.resname) for r in residues
        )

        if pdb_sequence != sequence:
            raise ValueError("PDB sequence mismatch")

        values = np.array(
            [
                r["CA"].get_bfactor()
                for r in residues
            ],
            dtype=np.float64
        )

        if len(values) != len(sequence):
            raise ValueError("Residue count mismatch")

        if not np.isfinite(values).all():
            raise ValueError("Nonfinite confidence")

        if values.min() < 0 or values.max() > 100:
            raise ValueError("Invalid confidence range")

        residue_values[protein_id] = values

        rows.append({
            "ID": protein_id,
            "Group": row.Group,
            "Length": len(sequence),
            "PDB_path": str(path),
            "PDB_sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest(),
            "Raw_mean": values.mean(),
            "Raw_min": values.min(),
            "Raw_max": values.max()
        })

    except Exception as error:

        errors.append({
            "ID": protein_id,
            "Group": row.Group,
            "Error": str(error)
        })

audit = pd.DataFrame(rows)

pd.DataFrame(
    errors,
    columns=["ID", "Group", "Error"]
).to_csv(
    OUT / "failed_structures.csv",
    index=False
)

audit.to_csv(
    OUT / "raw_confidence_audit.csv",
    index=False
)

assert len(audit) == EXPECTED, (
    f"Only {len(audit)}/{EXPECTED} structures passed."
)

all_values = np.concatenate(
    list(residue_values.values())
)

raw_min = float(all_values.min())
raw_max = float(all_values.max())

print("\nRAW CONFIDENCE DISTRIBUTION")

print("Minimum:", raw_min)
print("Maximum:", raw_max)
print("Mean:", float(all_values.mean()))
print("Median:", float(np.median(all_values)))

# ============================================================
# 4. DETERMINE APPARENT CONFIDENCE SCALE
# ============================================================

if CONFIRMED_SCALE is not None:

    assert CONFIRMED_SCALE in {"0-1", "0-100"}

    detected_scale = CONFIRMED_SCALE
    scale_verified = True

else:

    if raw_max <= 1.0:

        detected_scale = "0-1"

    else:

        detected_scale = "0-100"

    # Range-based inference is not independent verification.
    scale_verified = False

factor = 100.0 if detected_scale == "0-1" else 1.0

print("\nCONFIDENCE SCALE")

print("Apparent scale:", detected_scale)
print("Conversion factor:", factor)
print("Independently verified:", scale_verified)

# ============================================================
# 5. RECALCULATE PER-PROTEIN CONFIDENCE
# ============================================================

corrected_rows = []

for row in audit.itertuples(index=False):

    values = residue_values[row.ID] * factor

    assert values.min() >= 0
    assert values.max() <= 100

    corrected_rows.append({

        "ID": row.ID,
        "Group": row.Group,
        "Length": row.Length,

        "Mean_pLDDT": float(values.mean()),
        "Median_pLDDT": float(np.median(values)),
        "SD_pLDDT": float(values.std()),

        "Min_pLDDT": float(values.min()),
        "Max_pLDDT": float(values.max()),

        "Residues_below_50": int(
            (values < 50).sum()
        ),

        "Residues_50_to_70": int(
            ((values >= 50) & (values < 70)).sum()
        ),

        "Residues_70_to_90": int(
            ((values >= 70) & (values < 90)).sum()
        ),

        "Residues_ge_90": int(
            (values >= 90).sum()
        ),

        "Fraction_pLDDT_lt50": float(
            (values < 50).mean()
        ),

        "Fraction_pLDDT_ge70": float(
            (values >= 70).mean()
        ),

        "Fraction_pLDDT_ge90": float(
            (values >= 90).mean()
        )
    })

results = pd.DataFrame(corrected_rows)

results.to_csv(
    OUT / "per_protein_corrected.csv",
    index=False
)

# ============================================================
# 6. GROUP-LEVEL STATISTICS
# ============================================================

summary_rows = []

for group, data in results.groupby("Group"):

    pooled = np.concatenate([
        residue_values[protein_id] * factor
        for protein_id in data.ID
    ])

    summary_rows.append({

        "Group": group,
        "Proteins": len(data),
        "Residues": len(pooled),

        "Mean_pLDDT": data.Mean_pLDDT.mean(),
        "SD_pLDDT": data.Mean_pLDDT.std(),
        "Median_pLDDT": data.Mean_pLDDT.median(),

        "Pooled_mean_pLDDT": pooled.mean(),

        "Pooled_pct_below_50":
            100 * (pooled < 50).mean(),

        "Pooled_pct_50_to_70":
            100 * (
                (pooled >= 50) & (pooled < 70)
            ).mean(),

        "Pooled_pct_70_to_90":
            100 * (
                (pooled >= 70) & (pooled < 90)
            ).mean(),

        "Pooled_pct_ge90":
            100 * (pooled >= 90).mean(),

        "Pooled_pct_ge70":
            100 * (pooled >= 70).mean(),

        "Mean_protein_pct_ge70":
            100 * data.Fraction_pLDDT_ge70.mean(),

        "Mean_protein_pct_ge90":
            100 * data.Fraction_pLDDT_ge90.mean()
    })

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUT / "summary_corrected.csv",
    index=False
)

# ============================================================
# 7. CONFIDENCE DISTRIBUTION QUALITY CONTROL
# ============================================================

confidence_columns = [
    "Pooled_pct_below_50",
    "Pooled_pct_50_to_70",
    "Pooled_pct_70_to_90",
    "Pooled_pct_ge90"
]

assert np.allclose(
    summary[confidence_columns].sum(axis=1),
    100.0,
    atol=1e-6
)

assert results.Mean_pLDDT.between(0, 100).all()

assert (
    results.Fraction_pLDDT_ge90
    <= results.Fraction_pLDDT_ge70
).all()

# ============================================================
# 8. SAVE FINAL STATUS
# ============================================================

status = {

    "step": "32A-FIX",

    "audit_completed": True,

    "source_run": str(RUN),

    "expected_structures": EXPECTED,

    "successful_structures": len(results),

    "failed_structures": len(errors),

    "raw_minimum": raw_min,

    "raw_maximum": raw_max,

    "apparent_scale": detected_scale,

    "conversion_factor": factor,

    "scale_independently_verified": scale_verified,

    "statistics_recalculated": True,

    "confidence_distribution_QC_passed": True,

    "original_PDB_files_modified": False,

    "ESMFold_inference_repeated": False,

    "experimental_structure_validation": False,

    "publication_ready": scale_verified
}

(OUT / "STEP32A_FIX_STATUS.json").write_text(
    json.dumps(status, indent=2)
)

print("\n" + "=" * 70)
print("CORRECTED ESMFOLD CONFIDENCE RESULTS")
print("=" * 70)

print(
    summary.round(6).to_string(index=False)
)

print("\n" + "=" * 70)
print("STEP 32A-FIX — FINAL STATUS")
print("=" * 70)

print(json.dumps(status, indent=2))

if not scale_verified:

    print(
        "\nIMPORTANT: Confidence scale inferred from "
        "stored values. Verify against the original "
        "ESMFold export implementation before publication."
    )

print("\nSaved:", OUT)