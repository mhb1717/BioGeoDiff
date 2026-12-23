# ============================================================
# BIOGEODIFF V6
# STEP 33B.4 — ESM-2 TOXICITY FEATURE EXTRACTION
# Frozen pretrained embeddings + persistent recovery
# ============================================================

from pathlib import Path
import os
import sys
import json
import hashlib
import subprocess
import importlib.util
import numpy as np
import pandas as pd
import torch

from tqdm.auto import tqdm
from google.colab import drive

# ============================================================
# 1. GOOGLE DRIVE AND PATHS
# ============================================================

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

SOURCE = ROOT / "dataset/toxicity_v2"

HOMOLOGY = Path(
    (SOURCE / "homology_aware_path.txt")
    .read_text().strip()
)

REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "facebook/esm2_t12_35M_UR50D"

DIM = 480
WINDOW = 1022
OVERLAP = 128
STRIDE = WINDOW - OVERLAP

SHARD_SIZE = 128
TOKEN_BUDGET = 4096

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("BIOGEODIFF — TOXICITY ESM-2 EMBEDDINGS")
print("=" * 70)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ============================================================
# 2. DEPENDENCIES
# ============================================================

for package in ["transformers", "huggingface_hub"]:

    if importlib.util.find_spec(package) is None:

        subprocess.check_call([
            sys.executable,
            "-m", "pip", "install", "-q",
            package
        ])

from transformers import AutoTokenizer, EsmModel
from huggingface_hub import HfApi

# ============================================================
# 3. LOAD HOMOLOGY-AUDITED DATASET
# ============================================================

status = json.loads(
    (HOMOLOGY / "STEP33B3_COMPLETE.json")
    .read_text()
)

assert status["processing_completed"]
assert status["exact_overlap_audit_passed"]
assert status["detected_homology_audit_passed"]
assert status["both_classes_in_all_splits"]

df = pd.read_parquet(
    HOMOLOGY / "toxicity_homology_cleaned.parquet"
)

assert len(df) == 18609
assert df.Sequence_ID.is_unique

AA = set("ACDEFGHIKLMNPQRSTVWY")

assert df.Sequence.map(
    lambda s: bool(s) and set(s) <= AA
).all()

assert (
    df.Sequence.str.len() == df.Length
).all()

assert all(
    hashlib.sha256(s.encode()).hexdigest() == sid
    for s, sid in zip(df.Sequence, df.Sequence_ID)
)

df = df.sort_values(
    ["Length", "Sequence_ID"]
).reset_index(drop=True)

print("\nDataset distribution:")

print(
    pd.crosstab(
        df.Split,
        df.Label,
        margins=True
    ).to_string()
)

# ============================================================
# 4. PIN PRETRAINED MODEL REVISION
# ============================================================

MODEL_DIR = SOURCE / "esm2_embeddings"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REVISION_FILE = MODEL_DIR / "model_revision.txt"

if REVISION_FILE.exists():

    REVISION = REVISION_FILE.read_text().strip()

else:

    REVISION = HfApi().model_info(
        MODEL_NAME
    ).sha

    assert REVISION

    REVISION_FILE.write_text(REVISION)

print("\nModel:", MODEL_NAME)
print("Revision:", REVISION)

# ============================================================
# 5. EXPERIMENT CONFIGURATION
# ============================================================

configuration = {
    "pipeline": "33B4_ESM2_v1",
    "model": MODEL_NAME,
    "model_revision": REVISION,
    "embedding_dimension": DIM,
    "window": WINDOW,
    "overlap": OVERLAP,
    "pooling": "overlap_averaged_residue_mean",
    "precision": "float32",
    "shard_size": SHARD_SIZE,
    "dataset_sha256": hashlib.sha256(
        (
            HOMOLOGY /
            "toxicity_homology_cleaned.parquet"
        ).read_bytes()
    ).hexdigest()
}

KEY = hashlib.sha256(
    json.dumps(
        configuration,
        sort_keys=True
    ).encode()
).hexdigest()[:20]

OUT = MODEL_DIR / KEY
SHARDS = OUT / "shards"

for folder in [OUT, SHARDS]:
    folder.mkdir(parents=True, exist_ok=True)


def atomic_write(path, content):

    path = Path(path)

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    tmp.write_text(content)

    os.replace(tmp, path)


atomic_write(
    OUT / "configuration.json",
    json.dumps(configuration, indent=2)
)

print("\nOutput:", OUT)

# ============================================================
# 6. LOAD FROZEN ESM-2
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    revision=REVISION
)

model = EsmModel.from_pretrained(
    MODEL_NAME,
    revision=REVISION,
    add_pooling_layer=False
)

model = model.to(
    device=DEVICE,
    dtype=torch.float32
)

model.eval()

for parameter in model.parameters():
    parameter.requires_grad_(False)

assert model.config.hidden_size == DIM

print(
    "Model parameters:",
    sum(p.numel() for p in model.parameters())
)

print(
    "Trainable parameters:",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)

# ============================================================
# 7. CREATE OVERLAPPING SEQUENCE WINDOWS
# ============================================================

def make_windows(sequence):

    length = len(sequence)

    if length <= WINDOW:

        return [(0, sequence)]

    starts = list(
        range(
            0,
            length - WINDOW + 1,
            STRIDE
        )
    )

    last = length - WINDOW

    if starts[-1] != last:
        starts.append(last)

    return [
        (start, sequence[start:start + WINDOW])
        for start in starts
    ]

# ============================================================
# 8. BATCHED ESM-2 INFERENCE
# ============================================================

@torch.inference_mode()
def infer_batch(sequences):

    tokens = tokenizer(
        sequences,
        return_tensors="pt",
        padding=True,
        truncation=False,
        add_special_tokens=True
    )

    tokens = {
        k: v.to(DEVICE)
        for k, v in tokens.items()
    }

    output = model(**tokens)

    hidden = output.last_hidden_state

    embeddings = []

    for i, sequence in enumerate(sequences):

        length = len(sequence)

        # Exclude BOS, EOS and padding.

        residue_embedding = hidden[
            i, 1:length + 1
        ].float().cpu().numpy()

        assert residue_embedding.shape == (
            length, DIM
        )

        assert np.isfinite(
            residue_embedding
        ).all()

        embeddings.append(
            residue_embedding
        )

    return embeddings


def safe_infer(sequences):

    try:

        return infer_batch(sequences)

    except torch.cuda.OutOfMemoryError:

        if DEVICE.type != "cuda":
            raise

    torch.cuda.empty_cache()

    if len(sequences) == 1:

        raise RuntimeError(
            "Insufficient GPU memory for a single window. "
            "Restart using a larger GPU or CPU."
        )

    middle = len(sequences) // 2

    return (
        safe_infer(sequences[:middle])
        + safe_infer(sequences[middle:])
    )

# ============================================================
# 9. EMBED A COMPLETE SHARD
# ============================================================

def embed_shard(records):

    windows = []

    accumulators = []
    coverage = []

    for i, row in enumerate(records):

        sequence = row["Sequence"]

        accumulators.append(
            np.zeros(
                (len(sequence), DIM),
                dtype=np.float32
            )
        )

        coverage.append(
            np.zeros(
                len(sequence),
                dtype=np.int32
            )
        )

        for start, fragment in make_windows(sequence):

            windows.append({
                "protein": i,
                "start": start,
                "sequence": fragment
            })

    windows.sort(
        key=lambda x: len(x["sequence"])
    )

    cursor = 0

    while cursor < len(windows):

        batch = []
        max_length = 0

        while cursor < len(windows):

            item = windows[cursor]

            new_max = max(
                max_length,
                len(item["sequence"]) + 2
            )

            if (
                batch
                and new_max * (len(batch) + 1)
                > TOKEN_BUDGET
            ):

                break

            batch.append(item)

            max_length = new_max
            cursor += 1

        outputs = safe_infer([
            item["sequence"]
            for item in batch
        ])

        for item, embedding in zip(batch, outputs):

            i = item["protein"]

            start = item["start"]

            end = start + len(item["sequence"])

            accumulators[i][start:end] += embedding

            coverage[i][start:end] += 1

    pooled = []

    for i, row in enumerate(records):

        assert (coverage[i] > 0).all()

        residue_embeddings = (
            accumulators[i]
            / coverage[i][:, None]
        )

        embedding = residue_embeddings.mean(
            axis=0
        ).astype(np.float32)

        assert embedding.shape == (DIM,)
        assert np.isfinite(embedding).all()

        pooled.append(embedding)

    return np.stack(pooled)

# ============================================================
# 10. VALIDATE EXISTING SHARDS
# ============================================================

def valid_shard(path, expected_ids):

    if not path.exists():
        return False

    try:

        with np.load(
            path,
            allow_pickle=False
        ) as data:

            ids = data["Sequence_ID"].astype(str)

            x = data["embeddings"]

            fingerprint = str(
                data["fingerprint"].item()
            )

            return (

                fingerprint == KEY

                and np.array_equal(
                    ids,
                    expected_ids
                )

                and x.shape == (
                    len(expected_ids), DIM
                )

                and x.dtype == np.float32

                and np.isfinite(x).all()
            )

    except Exception:

        return False

# ============================================================
# 11. REAL-PROTEIN SMOKE TEST
# ============================================================

print("\nRunning embedding smoke test...")

smoke = df.iloc[[0]].to_dict("records")

smoke_x = embed_shard(smoke)

assert smoke_x.shape == (1, DIM)

print("Smoke test PASSED")
print("Embedding shape:", smoke_x.shape)
print("Embedding norm:", float(np.linalg.norm(smoke_x)))

# ============================================================
# 12. PERSISTENT FEATURE EXTRACTION
# ============================================================

index_rows = []

total_shards = (
    len(df) + SHARD_SIZE - 1
) // SHARD_SIZE

reused_shards = 0
computed_shards = 0

progress = tqdm(
    total=len(df),
    desc="ESM-2 protein embeddings",
    unit="protein"
)

for shard_id in range(total_shards):

    start = shard_id * SHARD_SIZE

    end = min(
        start + SHARD_SIZE,
        len(df)
    )

    subset = df.iloc[start:end]

    ids = subset.Sequence_ID.to_numpy(
        dtype=str
    )

    path = SHARDS / (
        f"shard_{shard_id:05d}.npz"
    )

    if valid_shard(path, ids):

        reused_shards += 1

    else:

        records = subset.to_dict("records")

        x = embed_shard(records)

        assert x.shape == (
            len(subset), DIM
        )

        tmp = path.with_suffix(".npz.tmp")

        with open(tmp, "wb") as f:

            np.savez_compressed(
                f,
                Sequence_ID=ids,
                embeddings=x,
                fingerprint=np.array(KEY)
            )

        os.replace(tmp, path)

        assert valid_shard(path, ids)

        computed_shards += 1

    for local_row, row in enumerate(
        subset.itertuples()
    ):

        index_rows.append({
            "Sequence_ID": row.Sequence_ID,
            "Entry": row.Entry,
            "Split": row.Split,
            "Label": int(row.Label),
            "Length": int(row.Length),
            "Embedding_shard": str(path),
            "Embedding_row": local_row,
            "Embedding_dimension": DIM
        })

    progress.update(len(subset))

    progress.set_postfix(
        computed=computed_shards,
        reused=reused_shards
    )

    atomic_write(
        OUT / "progress.json",
        json.dumps({
            "completed_proteins": len(index_rows),
            "expected_proteins": len(df),
            "completed_shards": shard_id + 1,
            "expected_shards": total_shards
        }, indent=2)
    )

progress.close()

# ============================================================
# 13. BUILD EMBEDDING INDEX
# ============================================================

index = pd.DataFrame(index_rows)

assert len(index) == len(df)

assert index.Sequence_ID.is_unique

assert set(index.Sequence_ID) == set(
    df.Sequence_ID
)

index.to_parquet(
    OUT / "embedding_index.parquet",
    index=False
)

# ============================================================
# 14. EXPORT CLASSIFIER-READY DATASETS
# ============================================================

SPLITS = [
    "train",
    "valid",
    "test",
    "independent"
]

summary = []

for split in SPLITS:

    subset = index[
        index.Split == split
    ].reset_index(drop=True)

    X = np.empty(
        (len(subset), DIM),
        dtype=np.float32
    )

    for shard_path, group in subset.groupby(
        "Embedding_shard"
    ):

        with np.load(
            shard_path,
            allow_pickle=False
        ) as data:

            positions = group.Embedding_row.to_numpy()

            actual_ids = data["Sequence_ID"][
                positions
            ].astype(str)

            assert np.array_equal(
                actual_ids,
                group.Sequence_ID.to_numpy(dtype=str)
            )

            X[group.index.to_numpy()] = (
                data["embeddings"][positions]
            )

    y = subset.Label.to_numpy(
        dtype=np.int64
    )

    lengths = subset.Length.to_numpy(
        dtype=np.int32
    )

    assert np.isfinite(X).all()
    assert set(np.unique(y)) == {0, 1}

    destination = OUT / (
        f"toxicity_{split}.npz"
    )

    temporary = destination.with_suffix(
        ".npz.tmp"
    )

    with open(temporary, "wb") as f:

        np.savez_compressed(
            f,
            X=X,
            y=y,
            Length=lengths,
            Sequence_ID=subset.Sequence_ID.to_numpy(
                dtype=str
            )
        )

    os.replace(
        temporary,
        destination
    )

    summary.append({
        "Split": split,
        "Proteins": len(subset),
        "Embedding_dimension": X.shape[1],
        "Label_0": int((y == 0).sum()),
        "Label_1": int((y == 1).sum()),
        "Finite_embeddings": int(
            np.isfinite(X).all(axis=1).sum()
        ),
        "Mean_embedding_norm": float(
            np.linalg.norm(
                X, axis=1
            ).mean()
        )
    })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "embedding_summary.csv",
    index=False
)

# ============================================================
# 15. FINAL STATUS
# ============================================================

final_status = {
    "completed": True,
    "embedding_extraction_completed": True,
    "proteins": len(index),
    "expected_proteins": len(df),
    "embedding_dimension": DIM,
    "model": MODEL_NAME,
    "model_revision": REVISION,
    "model_frozen": True,
    "total_shards": total_shards,
    "reused_shards": reused_shards,
    "computed_shards": computed_shards,
    "all_embeddings_finite": True,
    "homology_audit_passed": True,
    "label_semantics_verified": False,
    "classifier_trained": False,
    "output": str(OUT),
    "split_counts": {
        str(k): int(v)
        for k, v in index.Split.value_counts().items()
    }
}

atomic_write(
    OUT / "STEP33B4_COMPLETE.json",
    json.dumps(final_status, indent=2)
)

atomic_write(
    SOURCE / "esm2_embedding_path.txt",
    str(OUT)
)

atomic_write(
    REPORTS / "toxicity_embedding_statistics.json",
    json.dumps(final_status, indent=2)
)

print("\n" + "=" * 70)
print("STEP 33B.4 — EMBEDDING EXTRACTION RESULTS")
print("=" * 70)

print(summary.to_string(index=False))

print("\nFINAL STATUS")

print(json.dumps(final_status, indent=2))

print("\nSaved:", OUT)

print("\nSTEP 33B.4 FINISHED")