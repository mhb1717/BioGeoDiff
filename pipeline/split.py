
# =====================================================================
# BIOGEODIFF V2
# STEP 06 - COMPLETE HOMOLOGY-AWARE DATASET SPLITTING
# Manuscript: BioGeoDiff revision
#
# Runtime: GPU + CPU Hybrid
# Clustering: CPU
# Cross-split similarity screening: GPU
# =====================================================================

from pathlib import Path
from datetime import datetime, timezone
from IPython.display import display

import pandas as pd
import numpy as np
import subprocess
import shutil
import json
import time
import os
import gc

START_TIME = time.time()

# =====================================================================
# 1. PROJECT CONFIGURATION
# =====================================================================

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

DATASET = ROOT / "dataset"
HETERO = DATASET / "heterogeneous"
REGISTRY = HETERO / "registry"
SPLITS = DATASET / "splits"
REPORTS = ROOT / "reports"

OUTPUT = SPLITS / "homology_aware"

# Mount Google Drive if necessary.

if not ROOT.exists():

    from google.colab import drive

    drive.mount("/content/drive")

assert ROOT.exists(), f"Project directory not found: {ROOT}"

# Use local Colab storage for intensive MMseqs2 operations.

WORK = Path("/content/biogeodiff_step06")

for folder in [
    OUTPUT,
    WORK,
    REPORTS
]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42

MIN_IDENTITY = 0.30
MIN_COVERAGE = 0.80

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

THREADS = max(
    1,
    min(os.cpu_count() or 2, 8)
)

USE_GPU = True

CLUSTER_SENSITIVITY = 7.5
AUDIT_MAX_SEQS = 10000

rng = np.random.default_rng(SEED)

print("=" * 80)
print("BIOGEODIFF V2 - HOMOLOGY-AWARE SPLITTING")
print("GPU + CPU HYBRID RUNTIME")
print("=" * 80)

print("Project:", ROOT)
print("CPU threads:", THREADS)
print("GPU acceleration:", USE_GPU)
print("Sequence identity:", MIN_IDENTITY)
print("Alignment coverage:", MIN_COVERAGE)

# =====================================================================
# 2. INSTALL GPU-ENABLED MMSEQS2
# =====================================================================

print("[1/15] Installing CPU and optional GPU MMseqs2")
import hashlib
import uuid
CACHE = OUTPUT / "checkpoints_v3"
CACHE.mkdir(parents=True, exist_ok=True)
(OUTPUT / "STEP06_COMPLETE.json").unlink(missing_ok=True)
LOGS = CACHE / "logs"
LOGS.mkdir(exist_ok=True)

def run_logged(cmd, name):
    cmd = list(map(str, cmd))
    log = LOGS / (name + ".log")
    print("Running:", " ".join(cmd), flush=True)
    with log.open("a") as f:
        f.write("\n" + " ".join(cmd) + "\n")
        f.flush()
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1) as proc:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                print(line, end="", flush=True)
            returncode = proc.wait()
    if returncode:
        print(log.read_text(errors="replace")[-12000:])
        raise RuntimeError(f"MMseqs2 failed ({returncode}); see {log}")

def install(kind):
    folder = Path("/content/mmseqs2_" + kind + "_v3")
    folder.mkdir(exist_ok=True)
    exe = folder / "mmseqs/bin/mmseqs"
    if not exe.exists():
        archive = folder / "download.tar.gz"
        suffix = "gpu" if kind == "gpu" else "avx2"
        run_logged(["wget", "-q", "https://mmseqs.com/latest/mmseqs-linux-" + suffix + ".tar.gz", "-O", archive], "install_" + kind)
        run_logged(["tar", "-xzf", archive, "-C", folder], "extract_" + kind)
    version = subprocess.check_output([str(exe), "version"], text=True).strip()
    return exe, version

CPU_BIN, MMSEQS_VERSION = install("cpu")
GPU_BIN = None
GPU_VERSION = None
GPU_INFO = "Unavailable"
try:
    GPU_INFO = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True).strip()
    GPU_BIN, GPU_VERSION = install("gpu")
except Exception as exc:
    print("GPU unavailable; CPU fallback:", exc)
USE_GPU = GPU_BIN is not None
MMSEQS_BIN = CPU_BIN
print("CPU version:", MMSEQS_VERSION, "GPU version:", GPU_VERSION)

# Commit completed checkpoints atomically; validate contents before reuse.
def atomic_copy(src, dst):
    dst = Path(dst)
    tmp = dst.with_name(dst.name + ".partial")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)

def atomic_json(data, dst):
    tmp = dst.with_name(dst.name + ".partial")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, dst)

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

# =====================================================================
# 3. LOAD HETEROGENEOUS DATASETS
# =====================================================================

print("\n[2/15] LOADING DATASETS")
print("-" * 80)

registry = pd.read_parquet(
    REGISTRY / "unified_protein_registry.parquet"
)

multitask = pd.read_parquet(
    HETERO / "biogeodiff_multitask_observed.parquet"
)

human = pd.read_parquet(
    HETERO / "human_property_annotation_targets.parquet"
)

observations = pd.read_parquet(
    HETERO / "all_supervised_observations.parquet"
)

benchmarks = pd.read_parquet(
    HETERO / "all_benchmark_observations.parquet"
)

TASK_COLUMNS = [
    "loc_cytoplasm",
    "loc_nucleus",
    "loc_extracellular",
    "loc_cell_membrane",
    "loc_mitochondrion",
    "loc_endoplasmic_reticulum",
    "loc_lysosome",
    "loc_golgi_apparatus",
    "loc_peroxisome",
    "membrane_association",
    "Solubility",
    "Usability"
]

MASK_COLUMNS = [
    f"{c}_mask" for c in TASK_COLUMNS
]

assert registry["Sequence_ID"].is_unique
assert multitask["Sequence_ID"].is_unique
assert human["Entry"].is_unique

assert registry["Sequence_ID"].notna().all()
assert registry["Sequence"].notna().all()

assert registry["Sequence"].str.len().gt(0).all()

assert not registry["Sequence_ID"].astype(str).str.contains(
    r"\s", regex=True
).any()

# Ensure consistent identifier types.

for df in [
    registry,
    multitask,
    human,
    observations,
    benchmarks
]:

    assert df["Sequence_ID"].notna().all()

    df["Sequence_ID"] = (
        df["Sequence_ID"].astype(str)
    )

assert registry["Sequence_ID"].is_unique
assert multitask["Sequence_ID"].is_unique

registry_ids = set(registry["Sequence_ID"])

for name, df in [
    ("multitask", multitask),
    ("human", human),
    ("observations", observations),
    ("benchmarks", benchmarks)
]:

    missing_ids = (
        set(df["Sequence_ID"]) - registry_ids
    )

    assert not missing_ids, (
        f"{name}: {len(missing_ids)} sequences "
        "missing from unified registry."
    )

print("Unique sequences:", len(registry))
print("Human proteins:", len(human))
print("Supervised observations:", len(observations))
print("Benchmark observations:", len(benchmarks))
print("Total residues:", f"{registry['Length'].sum():,}")

# =====================================================================
# 4. CREATE LOCAL FASTA
# =====================================================================

print("\n[3/15] PREPARING FASTA")
print("-" * 80)

FASTA = WORK / "unified_sequences.fasta"

def write_fasta(df, path):

    with open(path, "w") as f:

        for row in df.itertuples(index=False):

            f.write(f">{row.Sequence_ID}\n")

            sequence = row.Sequence

            for i in range(0, len(sequence), 80):

                f.write(
                    sequence[i:i + 80] + "\n"
                )

write_fasta(
    registry[
        ["Sequence_ID", "Sequence"]
    ],
    FASTA
)

print("FASTA records:", len(registry))

print(
    "FASTA size:",
    round(FASTA.stat().st_size / 1024**2, 2),
    "MB"
)

# =====================================================================
# 5. MMSEQS2 HOMOLOGY CLUSTERING
# =====================================================================

print("\n[4/15] MMSEQS2 HOMOLOGY CLUSTERING")
print("-" * 80)

CLUSTER_START = time.time()

CLUSTER_PREFIX = WORK / "protein_clusters"
CLUSTER_TMP = WORK / "cluster_tmp"

CLUSTER_TSV = Path(
    str(CLUSTER_PREFIX) + "_cluster.tsv"
)

# Execute exclusively on local Colab storage. Persist completed artifacts only.
config = {"fasta_sha256": digest(FASTA), "identity": MIN_IDENTITY,
          "coverage": MIN_COVERAGE, "sensitivity": CLUSTER_SENSITIVITY,
          "cpu_version": MMSEQS_VERSION, "cluster_mode": 0, "cluster_max_seqs": 300}
key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
RUN = CACHE / key
RUN.mkdir(exist_ok=True)
atomic_json(config, RUN / "config.json")
LOCAL_CLUSTER = WORK / ("cluster_" + key)
LOCAL_CLUSTER.mkdir(exist_ok=True)
CLUSTER_TMP = LOCAL_CLUSTER / "tmp"
CLUSTER_PREFIX = LOCAL_CLUSTER / "protein_clusters"
LOCAL_TSV = Path(str(CLUSTER_PREFIX) + "_cluster.tsv")
CLUSTER_TSV = RUN / "protein_clusters_cluster.tsv"
MARKER = RUN / "clustering_complete.json"
command = [str(CPU_BIN), "easy-cluster", str(FASTA), str(CLUSTER_PREFIX),
           str(CLUSTER_TMP), "--min-seq-id", str(MIN_IDENTITY), "-c", str(MIN_COVERAGE),
           "--cov-mode", "0", "--cluster-mode", "0", "--alignment-mode", "3",
           "-s", str(CLUSTER_SENSITIVITY), "--threads", str(THREADS),
           "--split-memory-limit", "2G", "--remove-tmp-files", "0", "--max-seqs", "300"]
def valid_clusters(path):
    try:
        c = pd.read_csv(path, sep="\t", header=None, dtype=str)
        return c.shape[1] == 2 and c[1].is_unique and set(c[1]) == registry_ids and set(c[0]) <= registry_ids
    except Exception:
        return False
try:
    recovered = valid_clusters(CLUSTER_TSV) and json.loads(MARKER.read_text())["sha256"] == digest(CLUSTER_TSV)
except Exception:
    recovered = False
if recovered:
    print("Resuming: verified Drive clustering checkpoint found")
else:
    print("Local execution directory:", LOCAL_CLUSTER, flush=True)
    run_logged(command, "clustering_local_" + key)
    if not valid_clusters(LOCAL_TSV):
        raise RuntimeError("Clustering output incomplete or invalid")
    atomic_copy(LOCAL_TSV, CLUSTER_TSV)
    atomic_json({"sha256": digest(CLUSTER_TSV)}, MARKER)
    print("Completed clustering saved to Drive:", CLUSTER_TSV, flush=True)

assert CLUSTER_TSV.exists()

clusters = pd.read_csv(
    CLUSTER_TSV,
    sep="\t",
    header=None,
    names=[
        "Cluster_ID",
        "Sequence_ID"
    ],
    dtype=str
)

assert clusters["Sequence_ID"].is_unique

assert set(clusters["Sequence_ID"]) == set(
    registry["Sequence_ID"]
)

clusters.to_csv(
    OUTPUT / "mmseqs2_clusters.tsv",
    sep="\t",
    index=False
)

CLUSTER_MINUTES = (
    time.time() - CLUSTER_START
) / 60

print("\nClustering completed.")

print("Total clustered sequences:", len(clusters))

print(
    "Unique homology clusters:",
    clusters["Cluster_ID"].nunique()
)

print(
    "Clustering elapsed time:",
    round(CLUSTER_MINUTES, 2),
    "minutes"
)

gc.collect()

# =====================================================================
# 6. MERGE HOMOLOGY CLUSTERS
# =====================================================================

print("\n[5/15] MERGING HOMOLOGY CLUSTERS")
print("-" * 80)

registry = registry.drop(
    columns=[
        "Homology_cluster",
        "Cluster_ID",
        "Split",
        "External_cluster"
    ],
    errors="ignore"
)

registry = registry.merge(
    clusters,
    on="Sequence_ID",
    how="left",
    validate="one_to_one"
)

assert registry["Cluster_ID"].notna().all()

cluster_sizes = (
    registry.groupby("Cluster_ID")
    .size()
    .rename("Cluster_size")
    .reset_index()
)

cluster_sizes.to_csv(
    REPORTS / "homology_cluster_sizes.csv",
    index=False
)

print("Cluster size distribution:")

print(
    cluster_sizes["Cluster_size"].describe(
        percentiles=[
            0.50,
            0.75,
            0.90,
            0.95,
            0.99
        ]
    )
)

print(
    "Singleton clusters:",
    cluster_sizes["Cluster_size"].eq(1).sum()
)

print(
    "Largest cluster:",
    cluster_sizes["Cluster_size"].max()
)

# =====================================================================
# 7. PROTECT EXTERNAL BENCHMARK CLUSTERS
# =====================================================================

print("\n[6/15] PROTECTING EXTERNAL BENCHMARKS")
print("-" * 80)

benchmark_ids = set(
    benchmarks["Sequence_ID"]
)

external_clusters = set(
    registry.loc[
        registry["Sequence_ID"].isin(
            benchmark_ids
        ),
        "Cluster_ID"
    ]
)

registry["External_cluster"] = (
    registry["Cluster_ID"]
    .isin(external_clusters)
    .astype(np.int8)
)

print(
    "Unique benchmark sequences:",
    len(benchmark_ids)
)

print(
    "Reserved benchmark clusters:",
    len(external_clusters)
)

print(
    "Sequences in reserved clusters:",
    registry["External_cluster"].sum()
)

# Every member of a benchmark-containing
# cluster is excluded from model development.

# =====================================================================
# 8. PREPARE CLUSTER-LEVEL SPLIT FEATURES
# =====================================================================

print("\n[7/15] PREPARING CLUSTER-LEVEL FEATURES")
print("-" * 80)

split_features = multitask[
    ["Sequence_ID"]
    + TASK_COLUMNS
    + MASK_COLUMNS
    + ["Supervised_candidate"]
].copy()

allocation = registry[
    [
        "Sequence_ID",
        "Cluster_ID",
        "External_cluster",
        "Is_human_target",
        "Has_structure"
    ]
].merge(
    split_features,
    on="Sequence_ID",
    how="left",
    validate="one_to_one"
)

allocation["Sequence_count"] = 1

allocation["Supervised_candidate"] = (
    allocation["Supervised_candidate"]
    .fillna(0)
    .astype(np.int8)
)

for task in TASK_COLUMNS:

    allocation[f"{task}_positive"] = (
        allocation[task].eq(1).astype(int)
    )

    allocation[f"{task}_negative"] = (
        allocation[task].eq(0).astype(int)
    )

FEATURE_COLUMNS = [
    "Sequence_count",
    "Is_human_target",
    "Has_structure",
    "Supervised_candidate"
]

for task in TASK_COLUMNS:

    FEATURE_COLUMNS.extend([
        f"{task}_positive",
        f"{task}_negative"
    ])

internal_allocation = allocation.loc[
    allocation["External_cluster"].eq(0)
].copy()

cluster_features = (
    internal_allocation
    .groupby("Cluster_ID")[FEATURE_COLUMNS]
    .sum()
    .reset_index()
)

assert len(cluster_features) > 0

print(
    "Internal clusters available:",
    len(cluster_features)
)

print(
    "Internal sequences available:",
    len(internal_allocation)
)

# =====================================================================
# 9. GROUPED MULTI-TASK STRATIFIED SPLITTING
# =====================================================================

print("\n[8/15] ASSIGNING TRAIN/VALIDATION/TEST")
print("-" * 80)

SPLIT_NAMES = [
    "train",
    "validation",
    "test"
]

RATIOS = np.array([
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO
])

assert np.isclose(RATIOS.sum(), 1.0)

feature_matrix = cluster_features[
    FEATURE_COLUMNS
].to_numpy(dtype=np.float64)

feature_totals = feature_matrix.sum(axis=0)

target_matrix = (
    RATIOS[:, None]
    * feature_totals[None, :]
)

assigned_matrix = np.zeros_like(
    target_matrix
)

# Normalize features so abundant classes
# do not completely dominate rare classes.

normalizer = np.maximum(
    feature_totals,
    1.0
)

feature_weights = np.ones(
    len(FEATURE_COLUMNS)
)

feature_weights[0] = 4.0
feature_weights[1] = 2.0
feature_weights[2] = 2.0
feature_weights[3] = 3.0

# Allocate large and rare-label-rich
# clusters first.

priority = (
    feature_matrix / normalizer
).sum(axis=1)

random_tiebreak = rng.random(
    len(cluster_features)
)

order = np.lexsort(
    (
        random_tiebreak,
        -priority
    )
)

cluster_assignments = {}

cluster_ids = cluster_features[
    "Cluster_ID"
].to_numpy()

# Precompute denominator for efficiency.

target_denominator = np.maximum(feature_totals[None, :], 1.0)

for index in order:

    vector = feature_matrix[index]

    scores = []

    for split_index in range(3):

        candidate = assigned_matrix.copy()

        candidate[split_index] += vector

        relative_error = (
            candidate - target_matrix
        ) / target_denominator

        cost = np.sum(
            relative_error**2
            * feature_weights[None, :]
        )

        scores.append(cost)

    chosen = int(np.argmin(scores))

    assigned_matrix[chosen] += vector

    cluster_id = cluster_ids[index]

    cluster_assignments[cluster_id] = (
        SPLIT_NAMES[chosen]
    )

# Assign external benchmark clusters.

for cluster_id in external_clusters:

    cluster_assignments[cluster_id] = (
        "external_holdout"
    )

registry["Split"] = registry[
    "Cluster_ID"
].map(cluster_assignments)

assert registry["Split"].notna().all()

print("\nInitial split distribution:")

print(
    registry["Split"]
    .value_counts()
    .to_string()
)

del allocation
del internal_allocation
del split_features
del feature_matrix

gc.collect()

# =====================================================================
# 10. GPU-ACCELERATED CROSS-SPLIT SIMILARITY AUDIT
# =====================================================================

print("\n[9/15] GPU CROSS-SPLIT SIMILARITY AUDIT")
print("-" * 80)

AUDIT_START = time.time()

# Clustering is not assumed to guarantee
# that every cross-split sequence pair
# satisfies the selected thresholds.
#
# Search development sequences against
# all held-out sequences independently.

audit_query = registry.loc[
    registry["Split"].isin(
        ["train", "validation", "test"]
    ),
    ["Sequence_ID", "Sequence"]
].copy()

audit_target = registry.loc[
    registry["Split"].isin(
        [
            "validation",
            "test",
            "external_holdout"
        ]
    ),
    ["Sequence_ID", "Sequence"]
].copy()

QUERY_FASTA = WORK / "audit_query.fasta"
TARGET_FASTA = WORK / "audit_target.fasta"

AUDIT_TSV = WORK / "cross_split_hits.tsv"
AUDIT_TMP = WORK / "audit_tmp"

QUERY_DB = WORK / "audit_query_db"
TARGET_DB = WORK / "audit_target_db"
TARGET_GPU_DB = WORK / "audit_target_gpu_db"
RESULT_DB = WORK / "audit_result_db"

# Persist independent query batches. A disconnect repeats only an unfinished batch.
write_fasta(audit_query, QUERY_FASTA)
write_fasta(audit_target, TARGET_FASTA)
audit_key = hashlib.sha256(json.dumps({"query": digest(QUERY_FASTA), "target": digest(TARGET_FASTA), "config": config, "gpu_version": GPU_VERSION, "max_seqs": AUDIT_MAX_SEQS, "batch_size": 1000, "split_hash": hashlib.sha256(registry[["Sequence_ID", "Split"]].to_csv(index=False).encode()).hexdigest()}, sort_keys=True).encode()).hexdigest()[:20]
AUDIT_CACHE = RUN / ("audit_" + audit_key)
AUDIT_CACHE.mkdir(exist_ok=True)
audit_command = []
backends = set()
BATCH_SIZE = 1000
for start in range(0, len(audit_query), BATCH_SIZE):
    batch = start // BATCH_SIZE
    saved = AUDIT_CACHE / f"batch_{batch:04d}.tsv"
    marker = saved.with_suffix(".json")
    if saved.exists() and marker.exists():
        try:
            meta = json.loads(marker.read_text())
            if meta["sha256"] == digest(saved):
                backends.add(meta["backend"])
                print("Recovered audit batch", batch, flush=True)
                continue
        except Exception:
            pass
    batch_dir = WORK / f"batch_{batch:04d}"
    if batch_dir.exists():
        shutil.rmtree(batch_dir)
    batch_dir.mkdir()
    qf = batch_dir / "query.fasta"
    write_fasta(audit_query.iloc[start:start+BATCH_SIZE], qf)
    for backend in (["GPU", "CPU"] if USE_GPU else ["CPU"]):
        exe = GPU_BIN if backend == "GPU" else CPU_BIN
        attempt = batch_dir / backend
        attempt.mkdir()
        qdb, tdb, rdb = [attempt / n for n in ("qdb", "tdb", "rdb")]
        local_tsv = attempt / "hits.tsv"
        try:
            run_logged([exe, "createdb", qf, qdb], f"audit_{batch}_{backend}")
            run_logged([exe, "createdb", TARGET_FASTA, tdb], f"audit_{batch}_{backend}")
            if backend == "GPU":
                padded = attempt / "padded"
                run_logged([exe, "makepaddedseqdb", tdb, padded], f"audit_{batch}_{backend}")
                tdb = padded
            audit_command = [str(exe), "search", str(qdb), str(tdb), str(rdb), str(attempt / "tmp"), "--min-seq-id", str(MIN_IDENTITY), "-c", str(MIN_COVERAGE), "--cov-mode", "0", "--alignment-mode", "3", "--max-seqs", str(AUDIT_MAX_SEQS), "--threads", str(THREADS)]
            audit_command += ["--gpu", "1"] if backend == "GPU" else ["-s", str(CLUSTER_SENSITIVITY), "--split-memory-limit", "2G"]
            run_logged(audit_command, f"audit_{batch}_{backend}")
            run_logged([exe, "convertalis", qdb, tdb, rdb, local_tsv, "--format-output", "query,target,pident,qcov,tcov,evalue", "--threads", THREADS], f"audit_{batch}_{backend}")
            if local_tsv.stat().st_size:
                split_lookup = registry.set_index("Sequence_ID")["Split"].to_dict()
                filtered = attempt / "cross_only.tsv"
                with local_tsv.open() as inp, filtered.open("w") as out:
                    for line in inp:
                        q, t, *_ = line.rstrip("\n").split("\t")
                        if split_lookup[q] != split_lookup[t]:
                            out.write(line)
                local_tsv = filtered
            atomic_copy(local_tsv, saved)
            atomic_json({"sha256": digest(saved), "backend": backend, "command": audit_command}, marker)
            backends.add(backend)
            shutil.rmtree(batch_dir)
            break
        except Exception as exc:
            print("Audit attempt failed:", exc)
            if backend == "CPU":
                raise
    print(f"Saved audit batch {batch+1}/{(len(audit_query)+BATCH_SIZE-1)//BATCH_SIZE}", flush=True)
with AUDIT_TSV.open("wb") as out:
    for batch in range((len(audit_query)+BATCH_SIZE-1)//BATCH_SIZE):
        with (AUDIT_CACHE / f"batch_{batch:04d}.tsv").open("rb") as inp:
            shutil.copyfileobj(inp, out)
AUDIT_BACKEND = "+".join(sorted(backends))
print("Actual audit backend:", AUDIT_BACKEND)

# ---------------------------------------------------------------------
# 10F. LOAD SIMILARITY SEARCH RESULTS
# ---------------------------------------------------------------------

audit_columns = [
    "Query",
    "Target",
    "Identity_percent",
    "Query_coverage",
    "Target_coverage",
    "E_value"
]

if AUDIT_TSV.stat().st_size > 0:

    hits = pd.read_csv(
        AUDIT_TSV,
        sep="\t",
        header=None,
        names=audit_columns,
        dtype={
            "Query": str,
            "Target": str
        }
    )

else:

    hits = pd.DataFrame(
        columns=audit_columns
    )

print(
    "Total detected cross-split similarity hits:",
    f"{len(hits):,}"
)

# ---------------------------------------------------------------------
# 10G. MAP SEQUENCES TO DATASET SPLITS
# ---------------------------------------------------------------------

split_map = registry.set_index(
    "Sequence_ID"
)["Split"].to_dict()

cluster_map = registry.set_index(
    "Sequence_ID"
)["Cluster_ID"].to_dict()

hits["Query_split"] = hits[
    "Query"
].map(split_map)

hits["Target_split"] = hits[
    "Target"
].map(split_map)

assert hits["Query_split"].notna().all()
assert hits["Target_split"].notna().all()

# ---------------------------------------------------------------------
# 10H. IDENTIFY CROSS-SPLIT HOMOLOGS
# ---------------------------------------------------------------------

cross_hits = hits.loc[
    hits["Query_split"].ne(
        hits["Target_split"]
    )
].copy()

cross_hits.to_csv(
    REPORTS / "cross_split_similarity_hits.csv",
    index=False
)

AUDIT_MINUTES = (
    time.time() - AUDIT_START
) / 60

print(
    "Detected cross-split similarity hits:",
    f"{len(cross_hits):,}"
)

print(
    "GPU audit elapsed time:",
    round(AUDIT_MINUTES, 2),
    "minutes"
)

if len(cross_hits) > 0:

    print("\nCross-split similarity distribution:")

    display(
        cross_hits.groupby(
            [
                "Query_split",
                "Target_split"
            ]
        ).size().reset_index(
            name="Similarity_hits"
        )
    )

del audit_query
del audit_target
del hits

gc.collect()

print("\nSimilarity audit completed.")

# =====================================================================
# 11. QUARANTINE RESIDUAL CROSS-SPLIT HOMOLOGS
# =====================================================================

print("\n[10/15] RESIDUAL HOMOLOGY QUARANTINE")
print("-" * 80)

# Preserve the external benchmarks.
#
# When a cross-split match is detected,
# quarantine the lower-priority development
# cluster rather than moving a benchmark
# sequence into training.

SPLIT_PRIORITY = {
    "train": 0,
    "validation": 1,
    "test": 2,
    "external_holdout": 3
}

quarantine_clusters = set()

for row in cross_hits.itertuples(index=False):

    q_priority = SPLIT_PRIORITY[
        row.Query_split
    ]

    t_priority = SPLIT_PRIORITY[
        row.Target_split
    ]

    if q_priority < t_priority:

        quarantine_clusters.add(
            cluster_map[row.Query]
        )

    elif t_priority < q_priority:

        quarantine_clusters.add(
            cluster_map[row.Target]
        )

assert not (
    quarantine_clusters
    & external_clusters
)

registry.loc[
    registry["Cluster_ID"].isin(
        quarantine_clusters
    ),
    "Split"
] = "homology_quarantine"

print(
    "Quarantined clusters:",
    len(quarantine_clusters)
)

print(
    "Quarantined sequences:",
    registry["Split"]
    .eq("homology_quarantine")
    .sum()
)

# Verify that no previously detected
# cross-split hit remains between active splits.

final_split_map = registry.set_index(
    "Sequence_ID"
)["Split"].to_dict()

cross_hits["Final_query_split"] = (
    cross_hits["Query"].map(final_split_map)
)

cross_hits["Final_target_split"] = (
    cross_hits["Target"].map(final_split_map)
)

active_splits = {
    "train",
    "validation",
    "test",
    "external_holdout"
}

remaining_hits = cross_hits.loc[
    cross_hits["Final_query_split"].isin(
        active_splits
    )
    & cross_hits["Final_target_split"].isin(
        active_splits
    )
    & cross_hits["Final_query_split"].ne(
        cross_hits["Final_target_split"]
    )
]

assert len(remaining_hits) == 0

cross_hits.to_csv(
    REPORTS /
    "cross_split_similarity_quarantine_audit.csv",
    index=False
)

print(
    "Remaining detected active cross-split hits:",
    len(remaining_hits)
)

# Ensure quarantine has not removed
# an entire development partition.

for split in SPLIT_NAMES:

    assert registry["Split"].eq(split).any(), (
        f"Empty partition after quarantine: {split}"
    )

# =====================================================================
# 12. ASSIGN SPLITS TO ALL DATASETS
# =====================================================================

print("\n[11/15] ASSIGNING FINAL DATASET SPLITS")
print("-" * 80)

split_mapping = registry[
    [
        "Sequence_ID",
        "Cluster_ID",
        "Split"
    ]
].copy()

def attach_splits(df):

    original_count = len(df)

    df = df.drop(
        columns=[
            "Split",
            "Cluster_ID",
            "Homology_cluster"
        ],
        errors="ignore"
    )

    df = df.merge(
        split_mapping,
        on="Sequence_ID",
        how="left",
        validate="many_to_one"
    )

    assert df["Split"].notna().all()
    assert len(df) == original_count

    return df


multitask = attach_splits(multitask)
human = attach_splits(human)
observations = attach_splits(observations)
benchmarks = attach_splits(benchmarks)

# Recalculate eligibility after clustering.

multitask["Supervised_eligible"] = (
    multitask["Available_labels"].gt(0)
    & multitask["Supervised_candidate"].eq(1)
    & multitask["Split"].isin(
        ["train", "validation", "test"]
    )
).astype(np.int8)

assert benchmarks["Split"].eq(
    "external_holdout"
).all()

assert len(human) == 20049

# =====================================================================
# 13. EXPORT TRAINING, VALIDATION AND TEST DATASETS
# =====================================================================

print("\n[12/15] EXPORTING FINAL SPLIT DATASETS")
print("-" * 80)

registry.to_parquet(
    OUTPUT / "unified_registry_with_splits.parquet",
    index=False
)

multitask.to_parquet(
    OUTPUT / "multitask_with_splits.parquet",
    index=False
)

human.to_parquet(
    OUTPUT / "human_targets_with_splits.parquet",
    index=False
)

observations.to_parquet(
    OUTPUT / "observations_with_splits.parquet",
    index=False
)

benchmarks.to_parquet(
    OUTPUT / "external_benchmarks.parquet",
    index=False
)

for split in [
    "train",
    "validation",
    "test"
]:

    # Unique-sequence multi-task view.

    subset = multitask.loc[
        multitask["Split"].eq(split)
        & multitask["Supervised_eligible"].eq(1)
    ].copy()

    subset.to_parquet(
        OUTPUT / f"property_{split}.parquet",
        index=False
    )

    # Original assay-specific observations.

    obs_subset = observations.loc[
        observations["Split"].eq(split)
    ].copy()

    obs_subset.to_parquet(
        OUTPUT / f"observations_{split}.parquet",
        index=False
    )

    # Human structure targets.

    human_subset = human.loc[
        human["Split"].eq(split)
    ].copy()

    human_subset.to_parquet(
        OUTPUT / f"human_{split}.parquet",
        index=False
    )

    print(
        f"{split:12s} | "
        f"Property sequences: {len(subset):7,d} | "
        f"Observations: {len(obs_subset):7,d} | "
        f"Human targets: {len(human_subset):6,d} | "
        f"Human structures: "
        f"{int(human_subset['Has_structure'].sum()):6,d}"
    )

human.loc[
    human["Split"].eq("external_holdout")
].to_parquet(
    OUTPUT / "human_external_holdout.parquet",
    index=False
)

human.loc[
    human["Split"].eq("homology_quarantine")
].to_parquet(
    OUTPUT / "human_homology_quarantine.parquet",
    index=False
)

registry.loc[
    registry["Split"].eq("homology_quarantine")
].to_parquet(
    OUTPUT / "homology_quarantine.parquet",
    index=False
)

gc.collect()

# =====================================================================
# 14. EXPORT SPLIT-SPECIFIC FASTA FILES
# =====================================================================

print("\n[13/15] EXPORTING FASTA FILES")
print("-" * 80)

for split in [
    "train",
    "validation",
    "test",
    "external_holdout",
    "homology_quarantine"
]:

    subset = registry.loc[
        registry["Split"].eq(split),
        ["Sequence_ID", "Sequence"]
    ]

    write_fasta(
        subset,
        OUTPUT / f"{split}.fasta"
    )

    print(
        split,
        "| Sequences:",
        len(subset)
    )

# =====================================================================
# 15. PROPERTY DISTRIBUTION ANALYSIS
# =====================================================================

print("\n[14/15] PROPERTY DISTRIBUTION ANALYSIS")
print("-" * 80)

coverage_records = []

for split in [
    "train",
    "validation",
    "test"
]:

    subset = multitask.loc[
        multitask["Split"].eq(split)
        & multitask["Supervised_eligible"].eq(1)
    ]

    for task in TASK_COLUMNS:

        known = int(
            subset[task].notna().sum()
        )

        positive = int(
            subset[task].eq(1).sum()
        )

        negative = int(
            subset[task].eq(0).sum()
        )

        coverage_records.append({

            "Split": split,

            "Property": task,

            "Total_sequences": len(subset),

            "Known": known,

            "Positive": positive,

            "Source_negative": negative,

            "Unknown": len(subset) - known,

            "Positive_percent": (
                100 * positive / known
                if known > 0
                else np.nan
            ),

            "Coverage_percent": (
                100 * known / len(subset)
                if len(subset) > 0
                else np.nan
            )
        })

coverage = pd.DataFrame(
    coverage_records
)

coverage.to_csv(
    REPORTS / "homology_split_property_coverage.csv",
    index=False
)

print("\nProperty label counts by split:")

display(
    coverage.pivot(
        index="Property",
        columns="Split",
        values="Known"
    )
)

print("\nPositive class counts by split:")

display(
    coverage.pivot(
        index="Property",
        columns="Split",
        values="Positive"
    )
)

print("\nNegative class counts by split:")

display(
    coverage.pivot(
        index="Property",
        columns="Split",
        values="Source_negative"
    )
)

# Identify classes that cannot be evaluated
# reliably because one class is absent.

missing_classes = coverage.loc[
    coverage["Positive"].eq(0)
    | coverage["Source_negative"].eq(0)
].copy()

missing_classes.to_csv(
    REPORTS / "homology_split_missing_classes.csv",
    index=False
)

if len(missing_classes) > 0:

    print("\nWARNING: Some split/task combinations")
    print("have missing positive or negative classes.")

    display(missing_classes)

else:

    print(
        "\nPASS: All development split/task "
        "combinations contain both classes."
    )

# =====================================================================
# 16. FINAL LEAKAGE AND QUALITY CONTROL
# =====================================================================

print("\n[15/15] FINAL QUALITY CONTROL")
print("-" * 80)

# Every cluster belongs to exactly one split.

assert (
    registry.groupby("Cluster_ID")[
        "Split"
    ].nunique().max() == 1
)

# Every sequence belongs to exactly one split.

assert registry["Sequence_ID"].is_unique

# Exact sequence identifier overlap checks.

train_ids = set(
    registry.loc[
        registry["Split"].eq("train"),
        "Sequence_ID"
    ]
)

validation_ids = set(
    registry.loc[
        registry["Split"].eq("validation"),
        "Sequence_ID"
    ]
)

test_ids = set(
    registry.loc[
        registry["Split"].eq("test"),
        "Sequence_ID"
    ]
)

external_ids = set(
    registry.loc[
        registry["Split"].eq("external_holdout"),
        "Sequence_ID"
    ]
)

quarantine_ids = set(
    registry.loc[
        registry["Split"].eq("homology_quarantine"),
        "Sequence_ID"
    ]
)

assert not train_ids & validation_ids
assert not train_ids & test_ids
assert not validation_ids & test_ids

assert not train_ids & external_ids
assert not validation_ids & external_ids
assert not test_ids & external_ids

assert not train_ids & benchmark_ids
assert not validation_ids & benchmark_ids
assert not test_ids & benchmark_ids

assert benchmark_ids.issubset(external_ids)

assert not quarantine_ids & (
    train_ids
    | validation_ids
    | test_ids
    | external_ids
)

assert (
    len(train_ids)
    + len(validation_ids)
    + len(test_ids)
    + len(external_ids)
    + len(quarantine_ids)
    == len(registry)
)

# Check actual amino acid sequences,
# not only sequence identifiers.

exact_sequence_split_counts = (
    registry.groupby("Sequence")["Split"]
    .nunique()
)

assert exact_sequence_split_counts.max() == 1, (
    "Identical amino acid sequences occur "
    "in different partitions."
)

# Verify all human proteins are preserved.

assert len(human) == 20049

assert human["Entry"].is_unique

# Verify external benchmark cluster protection.

assert registry.loc[
    registry["Cluster_ID"].isin(
        external_clusters
    ),
    "Split"
].eq("external_holdout").all()

# Verify binary observed labels and masks.

for task in TASK_COLUMNS:

    assert multitask[task].dropna().isin(
        [0, 1]
    ).all()

    assert (
        multitask[f"{task}_mask"]
        == multitask[task].notna().astype(int)
    ).all()

# Verify Available_labels consistency.

assert (
    multitask["Available_labels"]
    == multitask[TASK_COLUMNS]
    .notna()
    .sum(axis=1)
).all()

# Verify previously detected cross-split hits.

assert len(remaining_hits) == 0

print("PASS: Unique sequence identifiers")
print("PASS: Homology cluster separation")
print("PASS: Exact sequence identifier separation")
print("PASS: Actual amino acid sequence separation")
print("PASS: External benchmark protection")
print("PASS: Detected residual similarity quarantine")
print("PASS: Human protein preservation")
print("PASS: Missing-label mask consistency")
print("PASS: Available-label count consistency")
print("PASS: Complete registry accounting")

# =====================================================================
# 17. FINAL DATASET SUMMARY
# =====================================================================

summary_records = []

TOTAL_INTERNAL_ACTIVE = (
    len(train_ids)
    + len(validation_ids)
    + len(test_ids)
)

for split in [
    "train",
    "validation",
    "test",
    "external_holdout",
    "homology_quarantine"
]:

    r = registry.loc[
        registry["Split"].eq(split)
    ]

    m = multitask.loc[
        multitask["Split"].eq(split)
    ]

    h = human.loc[
        human["Split"].eq(split)
    ]

    summary_records.append({

        "Split": split,

        "Unique_sequences": len(r),

        "Homology_clusters":
            r["Cluster_ID"].nunique(),

        "Labeled_sequences": int(
            m["Available_labels"].gt(0).sum()
        ),

        "Supervised_eligible": int(
            m["Supervised_eligible"].sum()
        ),

        "Human_proteins": len(h),

        "Human_structures": int(
            h["Has_structure"].sum()
        ),

        "Mean_sequence_length": (
            round(r["Length"].mean(), 2)
            if len(r) > 0
            else np.nan
        ),

        "Total_residues": int(
            r["Length"].sum()
        ),

        "Registry_percent": round(
            100 * len(r) / len(registry),
            4
        ),

        "Internal_active_percent": (
            round(
                100 * len(r) / TOTAL_INTERNAL_ACTIVE,
                4
            )
            if split in SPLIT_NAMES
            and TOTAL_INTERNAL_ACTIVE > 0
            else np.nan
        )
    })

summary = pd.DataFrame(
    summary_records
)

summary.to_csv(
    REPORTS / "homology_split_summary.csv",
    index=False
)

# =====================================================================
# 18. SAVE EXPERIMENT CONFIGURATION
# =====================================================================

elapsed_minutes = (
    time.time() - START_TIME
) / 60

stats = {

    "manuscript": "BioGeoDiff revision",

    "dataset_version": "BioGeoDiff_V2",

    "processing_date": datetime.now(
        timezone.utc
    ).isoformat(),

    # Computational environment.

    "runtime": "GPU_CPU_Hybrid",

    "gpu_enabled": USE_GPU,

    "gpu_information": GPU_INFO,

    "cpu_threads": THREADS,

    "mmseqs_version": MMSEQS_VERSION,

    "mmseqs_executable": str(MMSEQS_BIN),

    "clustering_backend": "CPU",

    "similarity_audit_backend": AUDIT_BACKEND,

    "gpu_padded_database": "GPU" in backends,

    # Homology parameters.

    "minimum_sequence_identity":
        MIN_IDENTITY,

    "minimum_alignment_coverage":
        MIN_COVERAGE,

    "coverage_mode": 0,

    "cluster_mode": 0,
    "cluster_max_seqs": 300,

    "alignment_mode": 3,

    "clustering_sensitivity":
        CLUSTER_SENSITIVITY,

    "search_sensitivity":
        "GPU_native_prefilter_or_CPU_7.5",

    "audit_max_seqs":
        AUDIT_MAX_SEQS,

    "random_seed": SEED,

    # Requested partition ratios.

    "requested_train_ratio":
        TRAIN_RATIO,

    "requested_validation_ratio":
        VAL_RATIO,

    "requested_test_ratio":
        TEST_RATIO,

    # Actual partition ratios after quarantine.

    "actual_train_ratio": (
        len(train_ids) / TOTAL_INTERNAL_ACTIVE
    ),

    "actual_validation_ratio": (
        len(validation_ids) / TOTAL_INTERNAL_ACTIVE
    ),

    "actual_test_ratio": (
        len(test_ids) / TOTAL_INTERNAL_ACTIVE
    ),

    # Dataset accounting.

    "total_unique_sequences":
        int(len(registry)),

    "total_homology_clusters":
        int(registry["Cluster_ID"].nunique()),

    "human_proteins_preserved":
        int(len(human)),

    "human_structures_preserved":
        int(human["Has_structure"].sum()),

    "external_benchmark_records":
        int(len(benchmarks)),

    "external_benchmark_unique_sequences":
        int(len(benchmark_ids)),

    "external_reserved_clusters":
        int(len(external_clusters)),

    "external_holdout_sequences":
        int(len(external_ids)),

    # Similarity screening and quarantine.

    "detected_cross_split_hits":
        int(len(cross_hits)),

    "quarantined_clusters":
        int(len(quarantine_clusters)),

    "quarantined_sequences":
        int(len(quarantine_ids)),

    "remaining_detected_cross_split_hits":
        int(len(remaining_hits)),

    # Final development datasets.

    "train_unique_sequences":
        int(len(train_ids)),

    "validation_unique_sequences":
        int(len(validation_ids)),

    "test_unique_sequences":
        int(len(test_ids)),

    "train_supervised_sequences":
        int(
            multitask.loc[
                multitask["Split"].eq("train"),
                "Supervised_eligible"
            ].sum()
        ),

    "validation_supervised_sequences":
        int(
            multitask.loc[
                multitask["Split"].eq("validation"),
                "Supervised_eligible"
            ].sum()
        ),

    "test_supervised_sequences":
        int(
            multitask.loc[
                multitask["Split"].eq("test"),
                "Supervised_eligible"
            ].sum()
        ),

    # Quality-control results.

    "homology_screening_completed": True,

    "exact_overlap_check_passed": True,

    "actual_sequence_overlap_check_passed": True,

    "detected_cross_split_audit_passed": True,

    "independent_post_quarantine_search_performed": False,

    "external_benchmark_protection_passed": True,

    "missing_label_mask_check_passed": True,

    "missing_class_combinations":
        int(len(missing_classes)),

    "property_model_trained": False,

    # Computational performance.

    "clustering_elapsed_minutes":
        round(CLUSTER_MINUTES, 2),

    "gpu_audit_elapsed_minutes":
        round(AUDIT_MINUTES, 2),

    "elapsed_minutes":
        round(elapsed_minutes, 2)
}

with open(
    REPORTS / "homology_split_statistics.json",
    "w"
) as f:

    json.dump(
        stats,
        f,
        indent=4
    )

# Save the actual MMseqs2 commands
# for experimental reproducibility.

command_records = {

    "clustering_command": command,

    "last_similarity_search_command":
        audit_command,

    "mmseqs_version":
        MMSEQS_VERSION,

    "gpu_information":
        GPU_INFO
}

with open(
    REPORTS / "homology_mmseqs_commands.json",
    "w"
) as f:

    json.dump(
        command_records,
        f,
        indent=4
    )

# =====================================================================
# 19. DISPLAY COMPLETE RESULTS
# =====================================================================

print("\n" + "=" * 80)
print("BIOGEODIFF STEP 06 QUALITY CONTROL PASSED")
print("GPU + CPU HYBRID RUNTIME")
print("=" * 80)

for key, value in stats.items():

    print(f"{key}: {value}")

print("\nFINAL SPLIT SUMMARY")
print("-" * 80)

display(summary)

print("\nHUMAN STRUCTURE DISTRIBUTION")
print("-" * 80)

display(
    human.groupby("Split").agg(
        Human_proteins=("Entry", "count"),
        Structures=("Has_structure", "sum"),
        Unique_sequences=(
            "Sequence_ID",
            "nunique"
        )
    ).reset_index()
)

print("\nACTUAL DEVELOPMENT SPLIT RATIOS")
print("-" * 80)

print(
    "Train:",
    round(
        100 * len(train_ids)
        / TOTAL_INTERNAL_ACTIVE,
        2
    ),
    "%"
)

print(
    "Validation:",
    round(
        100 * len(validation_ids)
        / TOTAL_INTERNAL_ACTIVE,
        2
    ),
    "%"
)

print(
    "Test:",
    round(
        100 * len(test_ids)
        / TOTAL_INTERNAL_ACTIVE,
        2
    ),
    "%"
)

print("\nGENERATED DATASET FILES")
print("-" * 80)

for path in sorted(OUTPUT.iterdir()):

    if path.is_file():

        print(
            path.name,
            "|",
            round(
                path.stat().st_size / 1024**2,
                3
            ),
            "MB"
        )

print("\nReports directory:", REPORTS)
print("Dataset directory:", OUTPUT)

# ---------------------------------------------------------------------
# COMPUTATIONAL PERFORMANCE SUMMARY
# ---------------------------------------------------------------------

print("\n" + "=" * 80)
print("COMPUTATIONAL PERFORMANCE SUMMARY")
print("=" * 80)

print("Runtime: GPU + CPU Hybrid")

print("GPU:", GPU_INFO)

print("MMseqs2 version:", MMSEQS_VERSION)

print("CPU threads:", THREADS)

print("Clustering backend: CPU")

print("Similarity screening backend:", AUDIT_BACKEND)

print(
    "CPU clustering time:",
    round(CLUSTER_MINUTES, 2),
    "minutes"
)

print(
    "GPU similarity audit time:",
    round(AUDIT_MINUTES, 2),
    "minutes"
)

print(
    "Total execution time:",
    round(elapsed_minutes, 2),
    "minutes"
)

print("\nFinal GPU status:")

if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi"], check=False)

print("\nAll final quality-control assertions passed.")

print(
    "\nNEXT STEP: "
    "Structural and biophysical descriptor construction"
)

print("=" * 80)

gc.collect()

atomic_json(stats, OUTPUT / "STEP06_COMPLETE.json")
print("Persistent completion marker saved.")
