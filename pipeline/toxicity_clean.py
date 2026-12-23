# ============================================================
# BIOGEODIFF V6
# STEP 33B.2 — TOXICITY LABEL EXTRACTION AND CLEANING
# ============================================================

from pathlib import Path
from Bio import SeqIO
import pandas as pd
import numpy as np
import hashlib
import json
import re
from google.colab import drive

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

BASE = Path(__import__("os").environ["BIOGEODIFF_ROOT"]).parent

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

SOURCE = BASE / "toxicity"

OUT = ROOT / "dataset/toxicity_v2"
OUT.mkdir(parents=True, exist_ok=True)

REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

AA = set("ACDEFGHIKLMNPQRSTVWY")

SPLITS = [
    "train",
    "valid",
    "test",
    "independent"
]

# ============================================================
# 1. EXTRACT ACTUAL LABELS
# ============================================================

rows = []
rejected = []

for split in SPLITS:

    path = SOURCE / f"{split}.fasta"

    assert path.exists(), path

    for record in SeqIO.parse(path, "fasta"):

        sequence = str(record.seq).upper().strip()
        header = record.description.strip()

        match = re.fullmatch(
            r"(\S+)\s+([01])",
            header
        )

        if not match:

            rejected.append({
                "Split": split,
                "Header": header,
                "Reason": "Unrecognized binary label"
            })

            continue

        if not sequence or not set(sequence) <= AA:

            rejected.append({
                "Split": split,
                "Header": header,
                "Reason": "Invalid sequence"
            })

            continue

        accession = match.group(1)
        label = int(match.group(2))

        sequence_id = hashlib.sha256(
            sequence.encode()
        ).hexdigest()

        rows.append({
            "Entry": accession,
            "Sequence_ID": sequence_id,
            "Sequence": sequence,
            "Length": len(sequence),
            "Label": label,
            "Original_split": split,
            "Split": split,
            "Header": header
        })

df = pd.DataFrame(rows)

assert not df.empty

print("=" * 70)
print("ACTUAL BINARY LABEL DISTRIBUTION")
print("=" * 70)

print(
    pd.crosstab(
        df.Split,
        df.Label,
        margins=True
    ).to_string()
)

assert set(df.Label.unique()) == {0, 1}, (
    "Both binary classes are required."
)

# ============================================================
# 2. REMOVE CONFLICTING LABELS
# ============================================================

conflict_ids = (

    df.groupby("Sequence_ID")["Label"]

    .nunique()

    .loc[lambda x: x > 1]

    .index

)

conflicts = df[
    df.Sequence_ID.isin(conflict_ids)
].copy()

df = df[
    ~df.Sequence_ID.isin(conflict_ids)
].copy()

conflicts.to_csv(
    OUT / "conflicting_labels.csv",
    index=False
)

print("\nConflicting sequences:", len(conflict_ids))

# ============================================================
# 3. PREVENT EXACT SEQUENCE LEAKAGE
# ============================================================

# Preserve independent evaluation sequences first.
# Then preserve test, validation and training sequences.

priority = {
    "independent": 0,
    "test": 1,
    "valid": 2,
    "train": 3
}

df["Priority"] = df.Split.map(priority)

df = df.sort_values(
    ["Priority", "Sequence_ID", "Entry"]
)

duplicate_mask = df.duplicated(
    "Sequence_ID",
    keep="first"
)

removed = df[duplicate_mask].copy()

df = df[~duplicate_mask].copy()

df = df.drop(
    columns=["Priority"]
).reset_index(drop=True)

removed.to_csv(
    OUT / "removed_exact_overlaps.csv",
    index=False
)

assert df.Sequence_ID.is_unique

print(
    "Removed exact duplicates:",
    len(removed)
)

# ============================================================
# 4. LENGTH DISTRIBUTION AND CLASS BALANCE
# ============================================================

summary = []

for split in SPLITS:

    subset = df[df.Split == split]

    assert len(subset) > 0
    assert subset.Label.nunique() == 2, (
        f"Missing binary class in {split}"
    )

    for label in [0, 1]:

        g = subset[subset.Label == label]

        summary.append({
            "Split": split,
            "Label": label,
            "Count": len(g),
            "Fraction": len(g) / len(subset),
            "Min_length": int(g.Length.min()),
            "Max_length": int(g.Length.max()),
            "Mean_length": float(g.Length.mean()),
            "Median_length": float(g.Length.median()),
            "Length_40_512": int(
                g.Length.between(40, 512).sum()
            ),
            "Length_40_512_fraction": float(
                g.Length.between(40, 512).mean()
            )
        })

summary = pd.DataFrame(summary)

print("\nCLEANED DATASET STATISTICS")

print(
    summary.to_string(index=False)
)

# ============================================================
# 5. CHECK GENERATED PROTEIN LENGTH COVERAGE
# ============================================================

GEN = (
    ROOT / "results/step30_integrated/"
    "c8224ff512f0740d346b/generated.csv"
)

generated = pd.read_csv(GEN)

assert len(generated) == 100

generated_lengths = generated.Sequence.str.len()

train = df[df.Split == "train"]

length_report = {
    "generated_count": len(generated),
    "generated_min_length": int(
        generated_lengths.min()
    ),
    "generated_max_length": int(
        generated_lengths.max()
    ),
    "generated_mean_length": float(
        generated_lengths.mean()
    ),
    "training_min_length": int(
        train.Length.min()
    ),
    "training_max_length": int(
        train.Length.max()
    ),
    "training_mean_length": float(
        train.Length.mean()
    ),
    "training_length_40_512": int(
        train.Length.between(40, 512).sum()
    ),
    "generated_within_training_length_range": int(
        generated_lengths.between(
            train.Length.min(),
            train.Length.max()
        ).sum()
    )
}

print("\nGENERATED PROTEIN LENGTH COVERAGE")

print(json.dumps(length_report, indent=2))

# ============================================================
# 6. FINAL EXACT OVERLAP AUDIT
# ============================================================

overlap_audit = []

for i, a in enumerate(SPLITS):

    sa = set(
        df.loc[df.Split == a, "Sequence_ID"]
    )

    for b in SPLITS[i + 1:]:

        sb = set(
            df.loc[df.Split == b, "Sequence_ID"]
        )

        overlap = len(sa & sb)

        overlap_audit.append({
            "Split_A": a,
            "Split_B": b,
            "Exact_overlap": overlap
        })

        assert overlap == 0

audit = pd.DataFrame(overlap_audit)

print("\nFINAL EXACT OVERLAP AUDIT")

print(audit.to_string(index=False))

# ============================================================
# 7. SAVE DATASETS AND FASTA FILES
# ============================================================

df.to_parquet(
    OUT / "toxicity_cleaned.parquet",
    index=False
)

summary.to_csv(
    OUT / "class_distribution.csv",
    index=False
)

audit.to_csv(
    OUT / "exact_overlap_audit.csv",
    index=False
)

pd.DataFrame(
    rejected,
    columns=["Split", "Header", "Reason"]
).to_csv(
    OUT / "rejected_sequences.csv",
    index=False
)

for split in SPLITS:

    subset = df[df.Split == split]

    subset.to_parquet(
        OUT / f"toxicity_{split}.parquet",
        index=False
    )

    with open(
        OUT / f"toxicity_{split}.fasta", "w"
    ) as f:

        for row in subset.itertuples():

            f.write(
                f">{row.Sequence_ID}\n"
                f"{row.Sequence}\n"
            )

# Unified FASTA for subsequent MMseqs2 analysis.

with open(
    OUT / "toxicity_all.fasta", "w"
) as f:

    for row in df.itertuples():

        f.write(
            f">{row.Sequence_ID}\n"
            f"{row.Sequence}\n"
        )

# ============================================================
# 8. SAVE FINAL STATUS
# ============================================================

status = {
    "processing_completed": True,
    "original_sequences": len(rows),
    "cleaned_sequences": len(df),
    "rejected_records": len(rejected),
    "conflicting_sequence_ids": len(conflict_ids),
    "removed_exact_duplicates": len(removed),
    "binary_labels_extracted": True,
    "both_classes_present": True,
    "label_semantics_verified": False,
    "exact_overlap_audit_passed": True,
    "homology_overlap_audit_completed": False,
    "model_trained": False,
    "split_counts": {
        k: int(v)
        for k, v in df.Split.value_counts().items()
    },
    "class_counts": {
        str(k): int(v)
        for k, v in df.Label.value_counts().items()
    },
    "length_report": length_report
}

(OUT / "STEP33B2_COMPLETE.json").write_text(
    json.dumps(status, indent=2)
)

(REPORTS / "toxicity_dataset_statistics.json").write_text(
    json.dumps(status, indent=2)
)

print("\n" + "=" * 70)
print("STEP 33B.2 — FINAL STATUS")
print("=" * 70)

print(json.dumps(status, indent=2))

print("\nSaved:", OUT)