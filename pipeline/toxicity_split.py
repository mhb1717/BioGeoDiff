# ============================================================
# BIOGEODIFF V6
# STEP 33B.3 — HOMOLOGY-AWARE TOXICITY DATASET AUDIT
# MMseqs2 + persistent recovery + leakage prevention
# ============================================================

from pathlib import Path
import os
import sys
import json
import shutil
import hashlib
import subprocess
import pandas as pd
import numpy as np

from google.colab import drive

# ============================================================
# 1. GOOGLE DRIVE AND PATHS
# ============================================================

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

SOURCE = ROOT / "dataset/toxicity_v2"

OUT = SOURCE / "homology_aware"

REPORTS = ROOT / "reports"

LOCAL = Path("/content/toxicity_mmseqs")

for folder in [OUT, REPORTS, LOCAL]:
    folder.mkdir(parents=True, exist_ok=True)

THREADS = min(8, os.cpu_count() or 2)

MIN_IDENTITY = 0.30
MIN_COVERAGE = 0.80
SENSITIVITY = 7.5

SPLITS = [
    "train",
    "valid",
    "test",
    "independent"
]

PRIORITY = {
    "independent": 0,
    "test": 1,
    "valid": 2,
    "train": 3
}

print("=" * 70)
print("BIOGEODIFF — TOXICITY HOMOLOGY AUDIT")
print("=" * 70)

print("CPU threads:", THREADS)

# ============================================================
# 2. INSTALL MMSEQS2
# ============================================================

if not shutil.which("mmseqs"):

    print("Installing MMseqs2...")

    env = dict(
        os.environ,
        DEBIAN_FRONTEND="noninteractive"
    )

    subprocess.check_call(
        ["apt-get", "update", "-qq"],
        env=env
    )

    subprocess.check_call(
        ["apt-get", "install", "-y", "-qq", "mmseqs2"],
        env=env
    )

MMSEQS = shutil.which("mmseqs")

assert MMSEQS, "MMseqs2 installation failed"

VERSION = subprocess.check_output(
    [MMSEQS, "version"],
    text=True
).strip()

print("MMseqs2 version:", VERSION)

# ============================================================
# 3. LOAD CLEANED DATASET
# ============================================================

source_status = json.loads(
    (SOURCE / "STEP33B2_COMPLETE.json").read_text()
)

assert source_status["processing_completed"]
assert source_status["exact_overlap_audit_passed"]

df = pd.read_parquet(
    SOURCE / "toxicity_cleaned.parquet"
)

assert len(df) == 22339
assert df.Sequence_ID.is_unique
assert set(df.Label.unique()) == {0, 1}
assert set(df.Split.unique()) == set(SPLITS)

print("\nOriginal cleaned dataset:")

print(
    pd.crosstab(
        df.Split,
        df.Label,
        margins=True
    ).to_string()
)

# ============================================================
# 4. EXPERIMENT FINGERPRINT
# ============================================================

configuration = {
    "pipeline": "33B3_homology_v1",
    "mmseqs_version": VERSION,
    "identity": MIN_IDENTITY,
    "coverage": MIN_COVERAGE,
    "coverage_mode": 0,
    "sensitivity": SENSITIVITY,
    "max_seqs": 10000,
    "priority": PRIORITY,
    "dataset_sha256": hashlib.sha256(
        (SOURCE / "toxicity_cleaned.parquet").read_bytes()
    ).hexdigest()
}

KEY = hashlib.sha256(
    json.dumps(
        configuration,
        sort_keys=True
    ).encode()
).hexdigest()[:20]

OUT = OUT / KEY
OUT.mkdir(parents=True, exist_ok=True)

LOCAL = LOCAL / KEY
LOCAL.mkdir(parents=True, exist_ok=True)


def atomic_write(path, text):

    path = Path(path)

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    tmp.write_text(text)

    os.replace(tmp, path)


atomic_write(
    OUT / "configuration.json",
    json.dumps(configuration, indent=2)
)

print("\nExperiment:", KEY)
print("Output:", OUT)

# ============================================================
# 5. CREATE LOCAL FASTA
# ============================================================

FASTA = LOCAL / "toxicity_all.fasta"

with open(FASTA, "w") as f:

    for row in df.itertuples():

        f.write(
            f">{row.Sequence_ID}\n"
            f"{row.Sequence}\n"
        )

# ============================================================
# 6. MMSEQS2 EXECUTION HELPER
# ============================================================

def run_mmseqs(arguments, log_name):

    command = [
        MMSEQS,
        *map(str, arguments)
    ]

    print("\nRunning:")
    print(" ".join(command), flush=True)

    with open(OUT / log_name, "w") as log:

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        for line in process.stdout:

            log.write(line)
            log.flush()

            print(line, end="", flush=True)

        code = process.wait()

    if code != 0:

        raise RuntimeError(
            f"MMseqs2 failed. See {OUT / log_name}"
        )

# ============================================================
# 7. ALL-VERSUS-ALL HOMOLOGY SEARCH
# ============================================================

HITS = OUT / "homology_hits.tsv"

SEARCH_STATUS = OUT / "search_complete.json"

reuse = False

if HITS.exists() and SEARCH_STATUS.exists():

    previous = json.loads(
        SEARCH_STATUS.read_text()
    )

    actual_hash = hashlib.sha256(
        HITS.read_bytes()
    ).hexdigest()

    reuse = (
        previous.get("completed")
        and previous.get("sha256") == actual_hash
    )

if reuse:

    print("\nReusing verified homology search.")

else:

    LOCAL_HITS = LOCAL / "homology_hits.tsv"

    LOCAL_HITS.unlink(missing_ok=True)

    TMP = LOCAL / "search_tmp"

    if TMP.exists():
        shutil.rmtree(TMP)

    run_mmseqs(
        [
            "easy-search",
            FASTA,
            FASTA,
            LOCAL_HITS,
            TMP,

            "--min-seq-id",
            MIN_IDENTITY,

            "-c",
            MIN_COVERAGE,

            "--cov-mode",
            "0",

            "-s",
            SENSITIVITY,

            "--max-seqs",
            "10000",

            "--threads",
            THREADS,

            "--split-memory-limit",
            "2G",

            "--format-output",
            "query,target,fident,qcov,tcov,evalue,bits"
        ],
        "mmseqs_search.log"
    )

    assert LOCAL_HITS.exists()

    temporary = OUT / "homology_hits.tsv.tmp"

    shutil.copy2(
        LOCAL_HITS,
        temporary
    )

    os.replace(temporary, HITS)

    atomic_write(
        SEARCH_STATUS,
        json.dumps({
            "completed": True,
            "sha256": hashlib.sha256(
                HITS.read_bytes()
            ).hexdigest()
        }, indent=2)
    )

# ============================================================
# 8. IDENTIFY CROSS-SPLIT HOMOLOGY
# ============================================================

columns = [
    "query",
    "target",
    "fident",
    "qcov",
    "tcov",
    "evalue",
    "bits"
]

split_map = dict(
    zip(df.Sequence_ID, df.Split)
)

label_map = dict(
    zip(df.Sequence_ID, df.Label)
)

sequence_ids = set(df.Sequence_ID)

cross_hits = []

self_hits = set()

total_hits = 0

for chunk in pd.read_csv(
    HITS,
    sep="\t",
    names=columns,
    chunksize=250000
):

    total_hits += len(chunk)

    assert set(chunk["query"]) <= sequence_ids
    assert set(chunk["target"]) <= sequence_ids

    self_hits.update(
        chunk.loc[
            chunk["query"] == chunk["target"],
            "query"
        ]
    )

    # Explicit threshold verification.
    # MMseqs2 fident, qcov and tcov are fractions.

    chunk = chunk[
        (chunk.fident >= MIN_IDENTITY - 1e-6)
        & (chunk.qcov >= MIN_COVERAGE - 1e-6)
        & (chunk.tcov >= MIN_COVERAGE - 1e-6)
        & (chunk["query"] != chunk["target"])
    ].copy()

    chunk["Query_split"] = (
        chunk["query"].map(split_map)
    )

    chunk["Target_split"] = (
        chunk["target"].map(split_map)
    )

    chunk = chunk[
        chunk.Query_split != chunk.Target_split
    ].copy()

    if len(chunk):

        chunk["Query_label"] = (
            chunk["query"].map(label_map)
        )

        chunk["Target_label"] = (
            chunk["target"].map(label_map)
        )

        cross_hits.append(chunk)

print("\nTotal MMseqs2 hits:", total_hits)
print("Sequences with self hits:", len(self_hits))
print(
    "Sequences without self hits:",
    len(df) - len(self_hits)
)

if cross_hits:

    cross = pd.concat(
        cross_hits,
        ignore_index=True
    )

else:

    cross = pd.DataFrame(
        columns=columns + [
            "Query_split",
            "Target_split",
            "Query_label",
            "Target_label"
        ]
    )

cross.to_parquet(
    OUT / "cross_split_homology_before.parquet",
    index=False
)

print("\nCross-split directed hits:", len(cross))

# ============================================================
# 9. QUARANTINE LOWER-PRIORITY SEQUENCES
# ============================================================

# Preserve independent evaluation first,
# followed by test, validation and training.

quarantine = set()

reasons = []

for row in cross.itertuples(index=False):

    query_priority = PRIORITY[row.Query_split]

    target_priority = PRIORITY[row.Target_split]

    if query_priority > target_priority:

        remove_id = row.query
        protected_id = row.target

    else:

        remove_id = row.target
        protected_id = row.query

    quarantine.add(remove_id)

    reasons.append({
        "Removed_Sequence_ID": remove_id,
        "Protected_Sequence_ID": protected_id,
        "Removed_split": split_map[remove_id],
        "Protected_split": split_map[protected_id],
        "Sequence_identity": row.fident,
        "Query_coverage": row.qcov,
        "Target_coverage": row.tcov
    })

# Conservatively quarantine sequences with no self hit.
# Very short sequences may not be searchable reliably.

unsearchable = sequence_ids - self_hits

quarantine.update(unsearchable)

for sequence_id in sorted(unsearchable):

    reasons.append({
        "Removed_Sequence_ID": sequence_id,
        "Removed_split": split_map[sequence_id],
        "Reason": "No MMseqs2 self hit"
    })

removed = df[
    df.Sequence_ID.isin(quarantine)
].copy()

clean = df[
    ~df.Sequence_ID.isin(quarantine)
].copy()

removed["Original_split"] = removed.Split

removed["Split"] = "homology_quarantine"

assert len(clean) + len(removed) == len(df)

pd.DataFrame(reasons).to_csv(
    OUT / "quarantine_reasons.csv",
    index=False
)

removed.to_parquet(
    OUT / "homology_quarantine.parquet",
    index=False
)

print("\nQuarantined sequences:", len(removed))
print("Retained sequences:", len(clean))

# ============================================================
# 10. FINAL CROSS-SPLIT AUDIT
# ============================================================

retained_ids = set(clean.Sequence_ID)

remaining_hits = cross[
    cross["query"].isin(retained_ids)
    & cross["target"].isin(retained_ids)
].copy()

remaining_hits.to_parquet(
    OUT / "cross_split_homology_after.parquet",
    index=False
)

assert len(remaining_hits) == 0, (
    "Detected cross-split homology remains."
)

assert clean.Sequence_ID.is_unique

audit = []

for i, a in enumerate(SPLITS):

    sa = set(
        clean.loc[
            clean.Split == a,
            "Sequence_ID"
        ]
    )

    for b in SPLITS[i + 1:]:

        sb = set(
            clean.loc[
                clean.Split == b,
                "Sequence_ID"
            ]
        )

        exact = len(sa & sb)

        homologous = remaining_hits[
            (
                (remaining_hits.Query_split == a)
                & (remaining_hits.Target_split == b)
            )
            |
            (
                (remaining_hits.Query_split == b)
                & (remaining_hits.Target_split == a)
            )
        ]

        audit.append({
            "Split_A": a,
            "Split_B": b,
            "Exact_overlap": exact,
            "Detected_homology_overlap": len(homologous)
        })

        assert exact == 0
        assert len(homologous) == 0

audit = pd.DataFrame(audit)

audit.to_csv(
    OUT / "final_overlap_audit.csv",
    index=False
)

print("\nFINAL LEAKAGE AUDIT")
print(audit.to_string(index=False))

# ============================================================
# 11. CLASS DISTRIBUTION AFTER QUARANTINE
# ============================================================

summary = []

for split in SPLITS:

    before = df[df.Split == split]
    after = clean[clean.Split == split]

    for label in [0, 1]:

        b = before[before.Label == label]
        a = after[after.Label == label]

        summary.append({
            "Split": split,
            "Label": label,
            "Before": len(b),
            "After": len(a),
            "Removed": len(b) - len(a),
            "Retention_percent": (
                100 * len(a) / len(b)
                if len(b) else 0
            ),
            "Length_40_512": int(
                a.Length.between(40, 512).sum()
            ),
            "Mean_length": (
                float(a.Length.mean())
                if len(a) else None
            )
        })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "homology_class_distribution.csv",
    index=False
)

print("\nHOMOLOGY-AWARE CLASS DISTRIBUTION")

print(summary.to_string(index=False))

# ============================================================
# 12. SAVE FINAL DATASETS
# ============================================================

clean.to_parquet(
    OUT / "toxicity_homology_cleaned.parquet",
    index=False
)

both_classes = True

for split in SPLITS:

    subset = clean[
        clean.Split == split
    ].copy()

    subset.to_parquet(
        OUT / f"toxicity_{split}.parquet",
        index=False
    )

    if subset.Label.nunique() != 2:

        both_classes = False

        print(
            "WARNING: Missing class after audit:",
            split
        )

    with open(
        OUT / f"toxicity_{split}.fasta",
        "w"
    ) as f:

        for row in subset.itertuples():

            f.write(
                f">{row.Sequence_ID}\n"
                f"{row.Sequence}\n"
            )

with open(
    OUT / "toxicity_all.fasta",
    "w"
) as f:

    for row in clean.itertuples():

        f.write(
            f">{row.Sequence_ID}\n"
            f"{row.Sequence}\n"
        )

# ============================================================
# 13. TRAINING READINESS
# ============================================================

train = clean[
    clean.Split == "train"
]

class_counts = train.Label.value_counts()

class_weights = {}

if both_classes:

    class_weights = {
        str(label): float(
            len(train) / (2 * class_counts[label])
        )
        for label in [0, 1]
    }

# ============================================================
# 14. FINAL STATUS
# ============================================================

status = {
    "processing_completed": True,

    "original_sequences": len(df),

    "retained_sequences": len(clean),

    "quarantined_sequences": len(removed),

    "unsearchable_sequences": len(unsearchable),

    "retention_percent": (
        100 * len(clean) / len(df)
    ),

    "sequence_identity_threshold": MIN_IDENTITY,

    "bidirectional_coverage_threshold": MIN_COVERAGE,

    "mmseqs_version": VERSION,

    "total_search_hits": total_hits,

    "cross_split_hits_before": len(cross),

    "cross_split_hits_after": len(remaining_hits),

    "exact_overlap_audit_passed": True,

    "detected_homology_audit_passed": True,

    "both_classes_in_all_splits": both_classes,

    "label_semantics_verified": False,

    "remote_homology_exclusion_guaranteed": False,

    "training_class_weights": class_weights,

    "training_ready_pending_label_verification": (
        both_classes
    ),

    "split_counts": {
        str(k): int(v)
        for k, v in clean.Split.value_counts().items()
    },

    "class_counts": {
        str(k): int(v)
        for k, v in clean.Label.value_counts().items()
    },

    "output": str(OUT)
}

atomic_write(
    OUT / "STEP33B3_COMPLETE.json",
    json.dumps(status, indent=2)
)

atomic_write(
    REPORTS / "toxicity_homology_statistics.json",
    json.dumps(status, indent=2)
)

atomic_write(
    SOURCE / "homology_aware_path.txt",
    str(OUT)
)

print("\n" + "=" * 70)
print("STEP 33B.3 — FINAL STATUS")
print("=" * 70)

print(json.dumps(status, indent=2))

print("\nFINAL CLASS DISTRIBUTION")

print(
    pd.crosstab(
        clean.Split,
        clean.Label,
        margins=True
    ).to_string()
)

print("\nSaved:", OUT)

print("\nSTEP 33B.3 FINISHED")