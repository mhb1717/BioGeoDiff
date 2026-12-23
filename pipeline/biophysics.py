# =====================================================================
# BIOGEODIFF V2
# STEP 07 - GPU ACCELERATED BIOPHYSICAL DATASET CONSTRUCTION
# Manuscript: BioGeoDiff revision
#
# Runtime: Google Colab GPU
#
# CPU: File loading, Biopython, KDTree, dataset auditing
# GPU: Structural geometry, graph distances, backbone torsions
#
# No synthetic labels
# No random biological properties
# No dummy energy values
# No fabricated experimental results
# =====================================================================

from pathlib import Path
from datetime import datetime, timezone
from IPython.display import display
from google.colab import drive

import sys
import subprocess
import importlib.util
import hashlib
import json
import time
import gc
import os

import numpy as np
import pandas as pd
import torch

from scipy.spatial import cKDTree
from tqdm.auto import tqdm

START_TIME = time.time()

# =====================================================================
# 1. MOUNT GOOGLE DRIVE
# =====================================================================

drive.mount("/content/drive")

# =====================================================================
# 2. INSTALL SCIENTIFIC LIBRARIES
# =====================================================================

if importlib.util.find_spec("Bio") is None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "biopython"
        ],
        check=True
    )

import Bio
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# =====================================================================
# 3. GPU CONFIGURATION
# =====================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU fallback"
DTYPE = torch.float64

torch.cuda.empty_cache()

print("=" * 80)
print("BIOGEODIFF V2 - GPU BIOPHYSICAL DATASET")
print("=" * 80)

print("PyTorch:", torch.__version__)
print("Biopython:", Bio.__version__)
print("NumPy:", np.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", GPU_NAME)

gpu_memory = (
    torch.cuda.get_device_properties(0).total_memory / 1024**3
    if torch.cuda.is_available() else 0.0
)

print(f"GPU memory: {gpu_memory:.2f} GB")

# =====================================================================
# 4. PROJECT CONFIGURATION
# =====================================================================

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

DATASET = ROOT / "dataset"

STRUCTURES = DATASET / "structures"
HETERO = DATASET / "heterogeneous"
SPLITS = DATASET / "splits" / "homology_aware"

PROPERTIES = DATASET / "properties"
ENERGETICS = DATASET / "energetics"
REPORTS = ROOT / "reports"

OUTPUT = DATASET / "biophysical"
TORSIONS = OUTPUT / "backbone_torsions"

CHECKPOINTS = (
    OUTPUT / "gpu_processing_checkpoints"
)

for folder in [
    OUTPUT,
    TORSIONS,
    PROPERTIES,
    ENERGETICS,
    REPORTS,
    CHECKPOINTS
]:
    folder.mkdir(
        parents=True,
        exist_ok=True
    )

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"

CONTACT_THRESHOLD = 10.0
CA_PROXIMITY_THRESHOLD = 3.0

CHECKPOINT_INTERVAL = 50

# Set True only if you explicitly want to
# recalculate an already completed Step 7.

FORCE_RECOMPUTE = False

# =====================================================================
# 5. REQUIRED INPUT FILES
# =====================================================================

required_files = {

    "unified_registry":
        HETERO / "registry/unified_protein_registry.parquet",

    "original_human":
        HETERO / "human_property_annotation_targets.parquet",

    "human":
        SPLITS / "human_targets_with_splits.parquet",

    "registry":
        SPLITS / "unified_registry_with_splits.parquet",

    "multitask":
        SPLITS / "multitask_with_splits.parquet",

    "train":
        SPLITS / "property_train.parquet",

    "validation":
        SPLITS / "property_validation.parquet",

    "test":
        SPLITS / "property_test.parquet",

    "benchmarks":
        SPLITS / "external_benchmarks.parquet",

    "split_statistics":
        REPORTS / "homology_split_statistics.json"
}

FINAL_OUTPUT = (
    OUTPUT / "human_biophysical_dataset.parquet"
)

FINAL_REPORT = (
    REPORTS / "biophysical_dataset_statistics.json"
)

print("\n[1/12] CHECKING DATASET FILES")
print("-" * 80)

missing_files = []

for name, path in required_files.items():

    if path.is_file():

        print(
            "FOUND:",
            name,
            "|",
            f"{path.stat().st_size / 1024**2:.2f} MB"
        )

    else:

        print("MISSING:", path)
        missing_files.append(str(path))

if missing_files:
    raise FileNotFoundError(
        "Required dataset files are missing:\n"
        + "\n".join(missing_files)
    )

# =====================================================================
# 6. LOAD DATASETS
# =====================================================================

print("\n[2/12] LOADING EXISTING DATASETS")
print("-" * 80)

human = pd.read_parquet(
    required_files["human"]
)

original_human = pd.read_parquet(
    required_files["original_human"]
)

registry = pd.read_parquet(
    required_files["registry"]
)

original_registry = pd.read_parquet(
    required_files["unified_registry"]
)

multitask = pd.read_parquet(
    required_files["multitask"]
)

property_train = pd.read_parquet(
    required_files["train"]
)

property_val = pd.read_parquet(
    required_files["validation"]
)

property_test = pd.read_parquet(
    required_files["test"]
)

benchmarks = pd.read_parquet(
    required_files["benchmarks"]
)

with open(required_files["split_statistics"]) as f:
    split_stats = json.load(f)

print("Human proteins:", len(human))
print("Unified sequences:", len(registry))
print("Multitask records:", len(multitask))

# =====================================================================
# 7. COMPLETE DATASET INTEGRITY AUDIT
# =====================================================================

print("\n[3/12] DATASET INTEGRITY AUDIT")
print("-" * 80)

def sequence_hash(sequence):

    return hashlib.sha256(
        sequence.encode("utf-8")
    ).hexdigest()


assert split_stats.get(
    "homology_screening_completed"
) is True, "Homology screening not completed"

assert human["Entry"].is_unique
assert registry["Sequence_ID"].is_unique
assert multitask["Sequence_ID"].is_unique

assert set(human["Entry"]) == set(
    original_human["Entry"]
)

assert set(registry["Sequence_ID"]) == set(
    original_registry["Sequence_ID"]
)

assert registry["Sequence"].notna().all()

assert registry["Sequence"].str.fullmatch(
    f"[{STANDARD_AA}]+"
).all()

assert registry["Sequence"].str.len().eq(
    registry["Length"]
).all()

assert registry["Sequence"].map(
    sequence_hash
).eq(
    registry["Sequence_ID"]
).all()

assert human["Sequence"].map(
    sequence_hash
).eq(
    human["Sequence_ID"]
).all()

assert human["Sequence"].str.len().eq(
    human["Length"]
).all()

assert registry["Cluster_ID"].notna().all()
assert registry["Split"].notna().all()

cluster_split_counts = (
    registry.groupby("Cluster_ID")["Split"]
    .nunique()
)

assert cluster_split_counts.max() == 1

# Exact sequence leakage checks.

split_sets = {

    "train":
        set(property_train["Sequence_ID"]),

    "validation":
        set(property_val["Sequence_ID"]),

    "test":
        set(property_test["Sequence_ID"]),

    "external":
        set(benchmarks["Sequence_ID"])
}

split_names = list(split_sets)

for i, name1 in enumerate(split_names):

    for name2 in split_names[i + 1:]:

        overlap = (
            split_sets[name1]
            & split_sets[name2]
        )

        assert not overlap, (
            f"Leakage detected: {name1} / {name2}"
        )

split_mapping = registry.set_index(
    "Sequence_ID"
)["Split"]

for df, name in [

    (property_train, "train"),
    (property_val, "validation"),
    (property_test, "test")

]:

    assert df["Sequence_ID"].is_unique

    assert df["Sequence_ID"].map(
        split_mapping
    ).eq(name).all()

assert human["Sequence_ID"].map(
    split_mapping
).eq(human["Split"]).all()
assert benchmarks["Sequence_ID"].map(split_mapping).eq("external_holdout").all()
assert split_stats.get("detected_cross_split_audit_passed") is True, "Step 06 similarity audit not verified"

# Discover actual property labels and masks.

TASK_COLUMNS = [

    column
    for column in multitask.columns

    if f"{column}_mask" in multitask.columns

    and (
        column.startswith("loc_")

        or column in [
            "membrane_association",
            "Solubility",
            "Usability"
        ]
    )
]

if not TASK_COLUMNS:
    raise RuntimeError(
        "No recognized observed property tasks found."
    )

for task in TASK_COLUMNS:

    assert multitask[task].dropna().isin(
        [0, 1]
    ).all()

    assert multitask[f"{task}_mask"].eq(
        multitask[task].notna().astype(int)
    ).all()

print("PASS: Human accession preservation")
print("PASS: Unique sequence identifiers")
print("PASS: Sequence SHA256 verification")
print("PASS: Sequence length verification")
print("PASS: Standard amino acid validation")
print("PASS: Exact split separation")
print("PASS: Cluster-level split separation")
print("PASS: External benchmark exclusion")
print("PASS: Observed labels and masks")

print("\nProperty tasks:", TASK_COLUMNS)

print("\nProperty dataset sizes:")

for name, ids in split_sets.items():
    print(name, ":", len(ids))

print("\nHuman split distribution:")

display(
    human["Split"]
    .value_counts()
    .to_frame("Protein_count")
)

# =====================================================================
# 8. STRUCTURE FILE AUDIT
# =====================================================================

print("\n[4/12] STRUCTURE FILE AUDIT")
print("-" * 80)

available_files = {

    path.stem: path

    for path in STRUCTURES.glob("*.npz")
}

missing_structures = human.loc[
    ~human["Entry"].isin(available_files)
].copy()

missing_structures.to_csv(
    REPORTS / "step07_missing_structures.csv",
    index=False
)

print("Expected proteins:", len(human))
print("Available NPZ files:", len(available_files))
print("Missing structures:", len(missing_structures))

if len(missing_structures):
    raise RuntimeError(
        "Missing NPZ files. Check Drive synchronization."
    )

# =====================================================================
# 9. CHECK WHETHER STEP 07 ALREADY FINISHED
# =====================================================================

def verify_existing_dataset():

    if FORCE_RECOMPUTE:
        return False

    if not FINAL_OUTPUT.exists():
        return False

    if not FINAL_REPORT.exists():
        return False

    try:

        existing = pd.read_parquet(
            FINAL_OUTPUT
        )

        with open(FINAL_REPORT) as f:
            existing_stats = json.load(f)

        assert existing_stats.get("input_fingerprint") == INPUT_FINGERPRINT
        assert len(existing) == len(human)
        assert existing["Entry"].is_unique

        assert set(existing["Entry"]) == set(
            human["Entry"]
        )

        reference = human.set_index("Entry").sort_index()
        saved = existing.set_index("Entry").sort_index()

        for column in [
            "Sequence",
            "Sequence_ID",
            "Length",
            "Split"
        ]:

            pd.testing.assert_series_equal(
                reference[column],
                saved[column],
                check_dtype=False
            )

        for column in human.columns:

            if column.endswith("_observed"):

                pd.testing.assert_series_equal(
                    reference[column],
                    saved[column],
                    check_dtype=False
                )

        assert existing_stats.get(
            "sequence_descriptor_calculation_completed"
        ) is True

        assert existing_stats.get(
            "structural_descriptor_calculation_completed"
        ) is True

        assert existing_stats.get(
            "sequence_feature_failures"
        ) == 0

        assert existing_stats.get(
            "structure_feature_failures"
        ) == 0

        assert existing["Structure_QC_passed"].eq(1).all()

        assert existing[
            "Sequence_features_available"
        ].eq(1).all()

        assert existing[
            "Graph_radius_complete"
        ].eq(1).all()

        assert existing[
            "Energy_score"
        ].isna().all()

        existing_torsions = {
            p.stem
            for p in TORSIONS.glob("*.npz")
        }

        assert set(human["Entry"]).issubset(
            existing_torsions
        )

        print("\nExisting Step 07 dataset passed checks.")

        return True

    except Exception as e:

        print(
            "Existing dataset requires recalculation:",
            str(e)
        )

        return False




# =====================================================================
# 10. SCIENTIFIC CALCULATION FUNCTIONS
# =====================================================================

def safe_mean(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    values = values[np.isfinite(values)]

    return (
        float(values.mean())
        if len(values)
        else np.nan
    )


def safe_std(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    values = values[np.isfinite(values)]

    return (
        float(values.std())
        if len(values)
        else np.nan
    )


def scalar_string(value):

    value = np.asarray(value)

    if value.size == 1:

        item = value.item()

        if isinstance(item, bytes):
            return item.decode("utf-8")

        return str(item)

    return "".join(

        item.decode("utf-8")
        if isinstance(item, bytes)
        else str(item)

        for item in value.ravel().tolist()
    )


def calculate_sequence_features(sequence):

    if not sequence:
        raise ValueError("Empty sequence")

    if not set(sequence).issubset(
        set(STANDARD_AA)
    ):
        raise ValueError("Invalid amino acid")

    analysis = ProteinAnalysis(sequence)

    length = len(sequence)
    counts = analysis.count_amino_acids()

    features = {

        "Length": length,

        "Molecular_weight_Da":
            analysis.molecular_weight(),

        "Isoelectric_point":
            analysis.isoelectric_point(),

        "Aromaticity":
            analysis.aromaticity(),

        "GRAVY":
            analysis.gravy(),

        "Instability_index":
            analysis.instability_index(),

        "Charge_pH7":
            analysis.charge_at_pH(7.0),

        "Hydrophobic_fraction":
            sum(counts[a] for a in "AVILMFWY") / length,

        "Positive_residue_fraction":
            sum(counts[a] for a in "KR") / length,

        "Negative_residue_fraction":
            sum(counts[a] for a in "DE") / length,

        "Polar_uncharged_fraction":
            sum(counts[a] for a in "STNQ") / length,

        "Cysteine_fraction":
            counts["C"] / length,

        "Proline_fraction":
            counts["P"] / length,

        "Glycine_fraction":
            counts["G"] / length
    }

    for aa in STANDARD_AA:

        features[f"AA_{aa}_fraction"] = (
            counts[aa] / length
        )

    frequencies = np.array([

        counts[aa] / length

        for aa in STANDARD_AA
    ])

    positive = frequencies[frequencies > 0]

    features["Sequence_entropy_bits"] = float(

        -np.sum(
            positive * np.log2(positive)
        )
    )

    return features


# =====================================================================
# 11. GPU GEOMETRIC FUNCTIONS
# =====================================================================

def gpu_tensor(array, dtype=DTYPE):

    return torch.as_tensor(
        array,
        dtype=dtype,
        device=DEVICE
    )


def gpu_dihedral(p0, p1, p2, p3):

    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2

    norm = torch.linalg.vector_norm(
        b1,
        dim=-1,
        keepdim=True
    )

    unit_b1 = (
        b1 / norm.clamp_min(1e-12)
    )

    v = b0 - (

        (b0 * unit_b1).sum(
            dim=-1,
            keepdim=True
        ) * unit_b1
    )

    w = b2 - (

        (b2 * unit_b1).sum(
            dim=-1,
            keepdim=True
        ) * unit_b1
    )

    x = (v * w).sum(dim=-1)

    y = (

        torch.cross(
            unit_b1,
            v,
            dim=-1
        ) * w

    ).sum(dim=-1)

    angles = torch.rad2deg(
        torch.atan2(y, x)
    )

    valid = (

        (norm.squeeze(-1) > 1e-8)

        & (
            torch.linalg.vector_norm(
                v, dim=-1
            ) > 1e-8
        )

        & (
            torch.linalg.vector_norm(
                w, dim=-1
            ) > 1e-8
        )
    )

    return torch.where(

        valid,

        angles,

        torch.full_like(
            angles,
            float("nan")
        )
    )


@torch.inference_mode()
def gpu_backbone_geometry(backbone, mask):

    length = backbone.shape[0]

    N = backbone[:, 0]
    CA = backbone[:, 1]
    C = backbone[:, 2]
    O = backbone[:, 3]

    phi = torch.full(
        (length,),
        float("nan"),
        dtype=DTYPE,
        device=DEVICE
    )

    psi = torch.full_like(
        phi,
        float("nan")
    )

    omega = torch.full_like(
        phi,
        float("nan")
    )

    cn_distance = torch.linalg.vector_norm(
        C[:-1] - N[1:],
        dim=-1
    )

    valid_cn = (
        mask[:-1, 2]
        & mask[1:, 0]
    )

    connected = (

        valid_cn

        & torch.isfinite(cn_distance)

        & (cn_distance >= 1.0)

        & (cn_distance <= 1.8)
    )

    phi_valid = (

        connected

        & mask[1:, 0]

        & mask[1:, 1]

        & mask[1:, 2]
    )

    psi_valid = (

        connected

        & mask[:-1, 0]

        & mask[:-1, 1]

        & mask[:-1, 2]
    )

    omega_valid = (

        connected

        & mask[:-1, 1]

        & mask[1:, 1]
    )

    phi_values = gpu_dihedral(
        C[:-1],
        N[1:],
        CA[1:],
        C[1:]
    )

    psi_values = gpu_dihedral(
        N[:-1],
        CA[:-1],
        C[:-1],
        N[1:]
    )

    omega_values = gpu_dihedral(
        CA[:-1],
        C[:-1],
        N[1:],
        CA[1:]
    )

    phi[1:] = torch.where(
        phi_valid,
        phi_values,
        float("nan")
    )

    psi[:-1] = torch.where(
        psi_valid,
        psi_values,
        float("nan")
    )

    omega[:-1] = torch.where(
        omega_valid,
        omega_values,
        float("nan")
    )

    n_ca = torch.linalg.vector_norm(
        N - CA,
        dim=-1
    )[mask[:, 0] & mask[:, 1]]

    ca_c = torch.linalg.vector_norm(
        CA - C,
        dim=-1
    )[mask[:, 1] & mask[:, 2]]

    c_o = torch.linalg.vector_norm(
        C - O,
        dim=-1
    )[mask[:, 2] & mask[:, 3]]

    return {

        "phi":
            phi.cpu().numpy(),

        "psi":
            psi.cpu().numpy(),

        "omega":
            omega.cpu().numpy(),

        "connected":
            connected.cpu().numpy(),

        "valid_cn":
            valid_cn.cpu().numpy(),

        "cn_distance":
            cn_distance.cpu().numpy(),

        "n_ca":
            n_ca.cpu().numpy(),

        "ca_c":
            ca_c.cpu().numpy(),

        "c_o":
            c_o.cpu().numpy()
    }


# =====================================================================
# 12. GPU STRUCTURAL FEATURE EXTRACTION
# =====================================================================

@torch.inference_mode()
def calculate_structure_features(
    accession,
    sequence,
    path
):

    length = len(sequence)

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        required_keys = [

            "sequence",
            "coords",
            "backbone_coords",
            "backbone_mask",
            "plddt",
            "edge_index",
            "edge_distance"
        ]

        missing_keys = [

            key
            for key in required_keys

            if key not in data.files
        ]

        if missing_keys:

            raise ValueError(
                f"Missing NPZ keys: {missing_keys}"
            )

        stored_sequence = scalar_string(
            data["sequence"]
        )

        if stored_sequence != sequence:
            raise ValueError("Sequence mismatch")

        if "Entry" in data.files:

            stored_entry = scalar_string(
                data["Entry"]
            )

            if stored_entry != accession:
                raise ValueError("Accession mismatch")

        coords = np.asarray(
            data["coords"],
            dtype=np.float64
        )

        backbone = np.asarray(
            data["backbone_coords"],
            dtype=np.float64
        )

        mask = np.asarray(
            data["backbone_mask"],
            dtype=bool
        )

        plddt = np.asarray(
            data["plddt"],
            dtype=np.float64
        ).reshape(-1)

        edge_index = np.asarray(
            data["edge_index"]
        )

        edge_distance = np.asarray(
            data["edge_distance"],
            dtype=np.float64
        ).reshape(-1)

    # ------------------------------------------------
    # Structural integrity checks
    # ------------------------------------------------

    if coords.shape != (length, 3):
        raise ValueError("Invalid CA shape")

    if backbone.shape != (length, 4, 3):
        raise ValueError("Invalid backbone shape")

    if mask.shape != (length, 4):
        raise ValueError("Invalid backbone mask")

    if not np.isfinite(coords).all():
        raise ValueError("Nonfinite CA coordinates")

    if not np.isfinite(backbone[mask]).all():
        raise ValueError("Nonfinite backbone coordinates")

    if not mask[:, 1].all():
        raise ValueError("Missing CA atoms")

    if not np.allclose(
        coords,
        backbone[:, 1],
        atol=1e-3,
        rtol=0
    ):
        raise ValueError("CA coordinate mismatch")

    if len(plddt) != length:
        raise ValueError("pLDDT length mismatch")

    valid_plddt = plddt[
        np.isfinite(plddt)
    ]

    if (

        (valid_plddt < 0).any()

        or (valid_plddt > 100).any()

    ):
        raise ValueError("Invalid pLDDT range")

    # ------------------------------------------------
    # Graph integrity checks
    # ------------------------------------------------

    if (

        edge_index.ndim != 2

        or edge_index.shape[0] != 2

    ):
        raise ValueError("Invalid edge shape")

    if not np.issubdtype(
        edge_index.dtype,
        np.integer
    ):
        raise ValueError("Noninteger graph indices")

    edge_count = edge_index.shape[1]

    if len(edge_distance) != edge_count:
        raise ValueError("Edge distance mismatch")

    source = edge_index[0].astype(np.int64)
    destination = edge_index[1].astype(np.int64)

    if edge_count:

        if (

            edge_index.min() < 0

            or edge_index.max() >= length

        ):
            raise ValueError("Invalid edge indices")

        if np.any(source == destination):
            raise ValueError("Unexpected self-loops")

        encoded = (
            source * length + destination
        )

        reverse = (
            destination * length + source
        )

        if len(np.unique(encoded)) != edge_count:
            raise ValueError("Duplicate graph edges")

        if not np.array_equal(
            np.sort(encoded),
            np.sort(reverse)
        ):
            raise ValueError("Nonbidirectional graph")

    # ------------------------------------------------
    # Transfer real coordinates to GPU
    # ------------------------------------------------

    xyz_gpu = gpu_tensor(coords)

    backbone_gpu = gpu_tensor(backbone)

    mask_gpu = gpu_tensor(
        mask,
        dtype=torch.bool
    )

    source_gpu = gpu_tensor(
        source,
        dtype=torch.long
    )

    destination_gpu = gpu_tensor(
        destination,
        dtype=torch.long
    )

    # ------------------------------------------------
    # GPU graph distance calculations
    # ------------------------------------------------

    if edge_count:

        calculated_distances = (
            torch.linalg.vector_norm(

                xyz_gpu[source_gpu]
                - xyz_gpu[destination_gpu],

                dim=-1

            ).cpu().numpy()
        )

        if not np.allclose(

            calculated_distances,

            edge_distance,

            atol=1e-3,

            rtol=1e-4

        ):
            raise ValueError("Graph distance inconsistency")

        if (
            calculated_distances
            > CONTACT_THRESHOLD + 1e-3
        ).any():
            raise ValueError("Graph radius violation")

        degrees = torch.bincount(

            source_gpu,

            minlength=length

        ).cpu().numpy()

    else:

        degrees = np.zeros(
            length,
            dtype=np.int64
        )

    # ------------------------------------------------
    # CPU spatial search for exact graph completeness
    # ------------------------------------------------

    tree = cKDTree(coords)

    expected_pairs = tree.query_pairs(

        r=CONTACT_THRESHOLD,

        output_type="ndarray"
    )

    expected_edges = np.concatenate([

        expected_pairs[:, 0] * length
        + expected_pairs[:, 1],

        expected_pairs[:, 1] * length
        + expected_pairs[:, 0]

    ]).astype(np.int64)

    stored_edges = (
        source * length + destination
    )

    # Compare exact graph membership, allowing only rounding at 10 A.
    missing = np.setdiff1d(expected_edges, stored_edges)
    extra = np.setdiff1d(stored_edges, expected_edges)
    def boundary_only(encoded):
        distances = np.linalg.norm(coords[encoded // length] - coords[encoded % length], axis=1)
        return bool(np.all(np.abs(distances - CONTACT_THRESHOLD) <= 1e-3))
    graph_complete = boundary_only(missing) and boundary_only(extra)

    # ------------------------------------------------
    # GPU structural geometry
    # ------------------------------------------------

    centroid = xyz_gpu.mean(dim=0)

    centered = xyz_gpu - centroid

    radius_of_gyration = torch.sqrt(

        centered.square()
        .sum(dim=-1)
        .mean()
    ).item()

    gyration_tensor = (
        centered.T @ centered
    ) / length

    eigenvalues = torch.linalg.eigvalsh(

        gyration_tensor

    ).clamp_min(0)

    eigenvalues = eigenvalues.cpu().numpy()

    eigen_sum = eigenvalues.sum()

    anisotropy = (

        1.5 * np.sum(eigenvalues**2)
        / eigen_sum**2 - 0.5

        if eigen_sum > 0

        else np.nan
    )

    ca_distances = torch.linalg.vector_norm(

        xyz_gpu[1:] - xyz_gpu[:-1],

        dim=-1

    ).cpu().numpy()

    # ------------------------------------------------
    # GPU backbone torsion calculations
    # ------------------------------------------------

    geometry = gpu_backbone_geometry(

        backbone_gpu,

        mask_gpu
    )

    phi = geometry["phi"]
    psi = geometry["psi"]
    omega = geometry["omega"]

    connected = geometry["connected"]
    valid_cn = geometry["valid_cn"]

    cn_distance = geometry["cn_distance"]

    valid_torsions = (

        np.isfinite(phi)

        & np.isfinite(psi)
    )

    # ------------------------------------------------
    # Nonlocal CA proximity screening
    # Not an all-atom clash score
    # ------------------------------------------------

    close_pairs = tree.query_pairs(

        r=CA_PROXIMITY_THRESHOLD,

        output_type="ndarray"
    )

    nonlocal_pairs = close_pairs[

        np.abs(

            close_pairs[:, 0]

            - close_pairs[:, 1]

        ) > 2
    ]

    proximity_count = len(nonlocal_pairs)

    # ------------------------------------------------
    # Save genuine residue-level torsions
    # ------------------------------------------------

    torsion_path = (
        TORSIONS / f"{accession}.npz"
    )

    temporary_path = (
        TORSIONS / f"{accession}.tmp.npz"
    )

    np.savez_compressed(

        temporary_path,

        Entry=np.asarray(accession),

        sequence=np.asarray(sequence),

        phi_deg=phi.astype(np.float32),

        psi_deg=psi.astype(np.float32),

        omega_deg=omega.astype(np.float32),

        phi_mask=np.isfinite(phi),

        psi_mask=np.isfinite(psi),

        omega_mask=np.isfinite(omega),

        peptide_connected=connected
    )

    os.replace(
        temporary_path,
        torsion_path
    )

    # ------------------------------------------------
    # Actual calculated structural descriptors
    # ------------------------------------------------

    features = {

        "Entry":
            accession,

        "Structure_QC_passed":
            1,

        "Graph_radius_complete":
            int(graph_complete),
        "Graph_boundary_discrepancies": int(len(missing) + len(extra)),
        "Nonlocal_contacts": int(np.sum(np.abs(source - destination) > 2) // 2),
        "Nonlocal_contacts_per_residue": float(np.sum(np.abs(source - destination) > 2) / (2 * length)),
        "Geometry_backend": DEVICE.type,

        "Radius_of_gyration_CA_A":
            float(radius_of_gyration),

        "Gyration_eigenvalue_1_A2":
            float(eigenvalues[0]),

        "Gyration_eigenvalue_2_A2":
            float(eigenvalues[1]),

        "Gyration_eigenvalue_3_A2":
            float(eigenvalues[2]),

        "Relative_shape_anisotropy":
            float(anisotropy),

        "Directed_edges":
            int(edge_count),

        "Undirected_contacts":
            int(edge_count // 2),

        "Contacts_per_residue":
            float(edge_count / (2 * length)),

        "Mean_residue_degree":
            float(degrees.mean()),

        "Maximum_residue_degree":
            int(degrees.max()),

        "Graph_contact_density": (

            float(
                edge_count
                / (length * (length - 1))
            )

            if length > 1

            else np.nan
        ),

        "Mean_contact_distance_A":
            safe_mean(edge_distance),

        "Mean_CA_CA_distance_A":
            safe_mean(ca_distances),

        "Std_CA_CA_distance_A":
            safe_std(ca_distances),

        "Mean_N_CA_bond_A":
            safe_mean(geometry["n_ca"]),

        "Mean_CA_C_bond_A":
            safe_mean(geometry["ca_c"]),

        "Mean_C_O_bond_A":
            safe_mean(geometry["c_o"]),

        "Mean_connected_C_N_bond_A":
            safe_mean(cn_distance[connected]),

        "Backbone_atom_coverage":
            float(mask.mean()),

        "Complete_backbone_fraction":
            float(mask.all(axis=1).mean()),

        "Peptide_break_count":
            int(np.sum(valid_cn & ~connected)),

        "Missing_peptide_atom_count":
            int(np.sum(~valid_cn)),

        "Phi_valid_fraction":
            float(np.isfinite(phi).mean()),

        "Psi_valid_fraction":
            float(np.isfinite(psi).mean()),

        "Phi_psi_valid_fraction":
            float(valid_torsions.mean()),

        "Omega_valid_fraction":
            float(np.isfinite(omega).mean()),

        "Nonlocal_CA_pairs_below_3A":
            int(proximity_count),

        "Nonlocal_CA_proximity_per_100_residues":
            float(100 * proximity_count / length),

        "Mean_pLDDT":
            safe_mean(valid_plddt),

        "Median_pLDDT": (

            float(np.median(valid_plddt))

            if len(valid_plddt)

            else np.nan
        ),

        "pLDDT_coverage":
            float(len(valid_plddt) / length),

        "pLDDT_below_50_fraction": (

            float(np.mean(valid_plddt < 50))

            if len(valid_plddt)

            else np.nan
        ),

        "pLDDT_50_to_70_fraction": (

            float(np.mean(

                (valid_plddt >= 50)

                & (valid_plddt < 70)

            ))

            if len(valid_plddt)

            else np.nan
        ),

        "pLDDT_70_to_90_fraction": (

            float(np.mean(

                (valid_plddt >= 70)

                & (valid_plddt < 90)

            ))

            if len(valid_plddt)

            else np.nan
        ),

        "pLDDT_at_least_90_fraction": (

            float(np.mean(valid_plddt >= 90))

            if len(valid_plddt)

            else np.nan
        ),

        "Torsion_path":
            str(torsion_path.relative_to(ROOT))
    }

    return features


# =====================================================================
# 13. CHECKPOINT CONFIGURATION
# =====================================================================

CHECKPOINT_FILE = (
    CHECKPOINTS / "structural_features_gpu.parquet"
)

CHECKPOINT_META = (
    CHECKPOINTS / "checkpoint_metadata.json"
)

# Fingerprint the input sequence registry and
# structural file metadata.

fingerprint = hashlib.sha256()

fingerprint.update(
    b"BioGeoDiff_Step07_GPU_v2"
)

for row in human.sort_values(
    "Entry"
).itertuples(index=False):

    path = available_files[row.Entry]
    stat = path.stat()

    fingerprint.update(

        (
            f"{row.Entry}|"
            f"{row.Sequence_ID}|"
            f"{stat.st_size}|"
            f"{stat.st_mtime_ns}\n"
        ).encode()
    )

INPUT_FINGERPRINT = fingerprint.hexdigest()
CHECKPOINT_FILE = CHECKPOINTS / f"structural_{INPUT_FINGERPRINT}.parquet"
CHECKPOINT_META = CHECKPOINTS / f"structural_{INPUT_FINGERPRINT}.json"
ALREADY_COMPLETE = verify_existing_dataset()


def atomic_parquet(df, path):

    temporary = path.with_suffix(
        ".tmp.parquet"
    )

    df.to_parquet(
        temporary,
        index=False
    )

    os.replace(
        temporary,
        path
    )


def save_checkpoint(records):

    if not records:
        return

    frame = pd.DataFrame(
        list(records.values())
    )

    atomic_parquet(
        frame,
        CHECKPOINT_FILE
    )

    meta_tmp = CHECKPOINT_META.with_suffix(".tmp.json")
    with open(meta_tmp, "w") as f:

        json.dump(

            {
                "input_fingerprint":
                    INPUT_FINGERPRINT,

                "processed":
                    len(records),

                "updated":
                    datetime.now(
                        timezone.utc
                    ).isoformat()
            },

            f,

            indent=4
        )
    os.replace(meta_tmp, CHECKPOINT_META)



# =====================================================================
# 14. RUN BIOPHYSICAL CALCULATIONS
# =====================================================================

if ALREADY_COMPLETE:

    print("\nStep 07 is already complete.")
    print("Skipping unnecessary recalculation.")

    biophysical = pd.read_parquet(
        FINAL_OUTPUT
    )

    with open(FINAL_REPORT) as f:
        stats = json.load(f)

else:

    # ================================================================
    # A. Sequence descriptors
    # ================================================================

    print("\n[5/12] REAL SEQUENCE DESCRIPTORS")
    print("-" * 80)

    sequence_records = []
    sequence_failures = []

    unique_human = human[

        ["Sequence_ID", "Sequence"]

    ].drop_duplicates(
        subset="Sequence_ID"
    )

    for row in tqdm(

        unique_human.itertuples(index=False),

        total=len(unique_human),

        desc="Biopython sequence descriptors"

    ):

        try:

            features = calculate_sequence_features(
                row.Sequence
            )

            features["Sequence_ID"] = (
                row.Sequence_ID
            )

            sequence_records.append(features)

        except Exception as e:

            sequence_failures.append({

                "Sequence_ID": row.Sequence_ID,

                "Error": str(e)
            })

    sequence_features = pd.DataFrame(
        sequence_records
    )

    if sequence_features.empty:
        raise RuntimeError(
            "All sequence calculations failed."
        )

    atomic_parquet(

        sequence_features,

        OUTPUT / "human_sequence_features.parquet"
    )

    pd.DataFrame(

        sequence_failures,

        columns=["Sequence_ID", "Error"]

    ).to_csv(

        REPORTS / "sequence_feature_failures.csv",

        index=False
    )

    print(
        "Successful sequence calculations:",
        len(sequence_features)
    )

    print(
        "Sequence failures:",
        len(sequence_failures)
    )

    # ================================================================
    # B. Resume GPU processing
    # ================================================================

    print("\n[6/12] GPU STRUCTURAL DESCRIPTORS")
    print("-" * 80)

    structure_records = {}
    structure_failures = []

    if (

        CHECKPOINT_FILE.exists()

        and CHECKPOINT_META.exists()

        and not FORCE_RECOMPUTE

    ):

        with open(CHECKPOINT_META) as f:
            checkpoint_meta = json.load(f)

        if checkpoint_meta.get(
            "input_fingerprint"
        ) == INPUT_FINGERPRINT:

            checkpoint_df = pd.read_parquet(
                CHECKPOINT_FILE
            )

            for record in checkpoint_df.to_dict(
                "records"
            ):

                entry = record["Entry"]

                if (

                    entry in available_files

                    and (
                        TORSIONS / f"{entry}.npz"
                    ).exists()

                ):

                    structure_records[entry] = record

            print(
                "Resumed structural records:",
                len(structure_records)
            )

        else:

            print(
                "Input dataset changed. "
                "Ignoring old checkpoint."
            )

    # ================================================================
    # C. Actual GPU processing
    # ================================================================

    pending = human.loc[

        ~human["Entry"].isin(
            structure_records
        )

    ].copy()

    print(
        "Remaining structures:",
        len(pending)
    )

    for index, row in enumerate(

        tqdm(

            pending.itertuples(index=False),

            total=len(pending),

            desc="GPU structural calculations"
        ),

        start=1

    ):

        try:

            features = calculate_structure_features(

                row.Entry,

                row.Sequence,

                available_files[row.Entry]
            )

            structure_records[row.Entry] = features

        except KeyboardInterrupt:
            save_checkpoint(structure_records)
            raise
        except torch.cuda.OutOfMemoryError:
            save_checkpoint(structure_records)
            torch.cuda.empty_cache()
            DEVICE = torch.device("cpu")
            print("GPU memory exhausted; switching to CPU for remaining structures.")
            try:
                structure_records[row.Entry] = calculate_structure_features(
                    row.Entry, row.Sequence, available_files[row.Entry])
            except Exception as e:
                structure_failures.append({"Entry": row.Entry, "Error": str(e), "Error_type": type(e).__name__})

        except Exception as e:

            structure_failures.append({

                "Entry":
                    row.Entry,

                "Error":
                    str(e),

                "Error_type":
                    type(e).__name__
            })

        if index % CHECKPOINT_INTERVAL == 0:

            save_checkpoint(
                structure_records
            )

            pd.DataFrame(

                structure_failures,

                columns=[
                    "Entry",
                    "Error",
                    "Error_type"
                ]

            ).to_csv(

                REPORTS / "structural_failures_partial.csv",

                index=False
            )

            gc.collect()

    save_checkpoint(
        structure_records
    )

    structure_features = pd.DataFrame(
        list(structure_records.values())
    )

    if structure_features.empty:
        raise RuntimeError(
            "All structural calculations failed."
        )

    atomic_parquet(

        structure_features,

        OUTPUT / "human_structural_features.parquet"
    )

    pd.DataFrame(

        structure_failures,

        columns=[
            "Entry",
            "Error",
            "Error_type"
        ]

    ).to_csv(

        REPORTS / "structural_feature_failures.csv",

        index=False
    )

    print(
        "Successful structural calculations:",
        len(structure_features)
    )

    print(
        "Structural failures:",
        len(structure_failures)
    )

    # ================================================================
    # D. Merge genuine calculated features
    # ================================================================

    print("\n[7/12] MERGING BIOPHYSICAL DATASET")
    print("-" * 80)

    calculated_columns = (

        set(sequence_features.columns)

        | set(structure_features.columns)

    ) - {
        "Entry",
        "Sequence_ID",
        "Length"
    }

    human_base = human.drop(

        columns=list(
            calculated_columns
            & set(human.columns)
        ),

        errors="ignore"
    )

    biophysical = human_base.merge(

        sequence_features.drop(
            columns=["Length"]
        ),

        on="Sequence_ID",

        how="left",

        validate="many_to_one"
    )

    biophysical = biophysical.merge(

        structure_features,

        on="Entry",

        how="left",

        validate="one_to_one"
    )

    assert len(biophysical) == len(human)

    assert biophysical["Entry"].is_unique

    for column in [

        "Structure_QC_passed",

        "Graph_radius_complete"

    ]:

        biophysical[column] = (

            biophysical[column]

            .fillna(0)

            .astype(np.int8)
        )

    biophysical["Sequence_features_available"] = (

        biophysical["Molecular_weight_Da"]

        .notna()

        .astype(np.int8)
    )

    biophysical["Structure_features_available"] = (

        biophysical["Radius_of_gyration_CA_A"]

        .notna()

        .astype(np.int8)
    )

    biophysical["Structural_training_eligible"] = (

        biophysical["Structure_QC_passed"].eq(1)

        & biophysical["Graph_radius_complete"].eq(1)

        & biophysical["Split"].eq("train")

    ).astype(np.int8)

    # ================================================================
    # E. Preserve unknown properties
    # ================================================================

    print("\n[8/12] PROPERTY PROVENANCE")
    print("-" * 80)

    PENDING_PROPERTIES = [

        "Energy_score",

        "Helix_fraction",

        "Sheet_fraction",

        "Coil_fraction",

        "Solvent_accessible_surface_area",

        "Ramachandran_favored_fraction",

        "Steric_clash_score"
    ]

    for column in PENDING_PROPERTIES:

        if column not in biophysical.columns:

            biophysical[column] = np.nan

        # Do not silently overwrite existing values.
        # Unexpected values require provenance review.

        if biophysical[column].notna().any():

            raise RuntimeError(

                f"Unexpected existing values in {column}. "
                "Verify their scientific provenance."
            )

        biophysical[f"{column}_mask"] = (

            biophysical[column]

            .notna()

            .astype(np.int8)
        )

    for task in TASK_COLUMNS:

        predicted = f"{task}_predicted"

        if predicted in biophysical.columns:

            assert biophysical[predicted].isna().all()

    for column in [

        "Mean_pLDDT",

        "Radius_of_gyration_CA_A",

        "Graph_contact_density",

        "Mean_CA_CA_distance_A",

        "Phi_psi_valid_fraction",

        "Molecular_weight_Da",

        "Isoelectric_point",

        "GRAVY",

        "Instability_index"

    ]:

        biophysical[f"{column}_mask"] = (

            biophysical[column]

            .notna()

            .astype(np.int8)
        )

    # Explicit aliases for the Step 05 schema; no proxy is called energy.
    for alias, source_column in {
        "Radius_of_gyration": "Radius_of_gyration_CA_A",
        "Contact_density": "Graph_contact_density",
    }.items():
        biophysical[alias] = biophysical[source_column]
        biophysical[alias + "_mask"] = biophysical[alias].notna().astype(np.int8)
    for column in calculated_columns:
        if column in biophysical and pd.api.types.is_numeric_dtype(biophysical[column]):
            biophysical[column + "_mask"] = biophysical[column].notna().astype(np.int8)

    biophysical["Sequence_feature_method"] = (

        "Biopython_ProtParam"
    )

    biophysical["Structural_feature_method"] = (

        "Direct_CA_backbone_geometry_CPU_or_GPU"
    )

    biophysical["Structure_source_type"] = (

        "AlphaFold_predicted_structure"
    )

    print("PASS: No fabricated energy values")
    print("PASS: No generated property predictions")
    print("PASS: Missing properties remain unknown")

    # ================================================================
    # F. Numerical quality control
    # ================================================================

    print("\n[9/12] NUMERICAL QUALITY CONTROL")
    print("-" * 80)

    aa_columns = [

        f"AA_{aa}_fraction"

        for aa in STANDARD_AA
    ]

    assert np.allclose(

        sequence_features[aa_columns].sum(axis=1),

        1.0,

        atol=1e-8
    )

    assert sequence_features[
        "Molecular_weight_Da"
    ].gt(0).all()

    assert sequence_features[
        "Isoelectric_point"
    ].between(0, 14).all()

    assert structure_features[
        "Radius_of_gyration_CA_A"
    ].ge(0).all()

    assert structure_features[
        "Backbone_atom_coverage"
    ].between(0, 1).all()

    assert structure_features[
        "Mean_pLDDT"
    ].dropna().between(0, 100).all()

    assert structure_features[
        "Directed_edges"
    ].mod(2).eq(0).all()

    confidence_columns = [

        "pLDDT_below_50_fraction",

        "pLDDT_50_to_70_fraction",

        "pLDDT_70_to_90_fraction",

        "pLDDT_at_least_90_fraction"
    ]

    valid_confidence = structure_features[

        confidence_columns

    ].notna().all(axis=1)

    assert np.allclose(

        structure_features.loc[

            valid_confidence,

            confidence_columns

        ].sum(axis=1),

        1.0,

        atol=1e-8
    )

    original_labels = (
        human.set_index("Entry").sort_index()
    )

    new_labels = (
        biophysical.set_index("Entry").sort_index()
    )

    for column in human.columns:

        if column.endswith("_observed"):

            pd.testing.assert_series_equal(

                original_labels[column],

                new_labels[column],

                check_dtype=False
            )

    print("PASS: Amino acid composition")
    print("PASS: Molecular weight")
    print("PASS: Isoelectric point")
    print("PASS: Structural ranges")
    print("PASS: pLDDT fractions")
    print("PASS: Observed label preservation")

    # ================================================================
    # G. Structural quality flags
    # ================================================================

    print("\n[10/12] STRUCTURAL QUALITY FLAGS")
    print("-" * 80)

    # Missing calculations remain unknown rather
    # than being classified as normal geometry.

    flag_definitions = {

        "Flag_low_mean_pLDDT": (
            "Mean_pLDDT",
            lambda x: x.lt(50)
        ),

        "Flag_peptide_break": (
            "Peptide_break_count",
            lambda x: x.gt(0)
        ),

        "Flag_nonlocal_CA_proximity": (
            "Nonlocal_CA_pairs_below_3A",
            lambda x: x.gt(0)
        )
    }

    for flag, (column, operation) in (
        flag_definitions.items()
    ):

        biophysical[flag] = (

            operation(biophysical[column])

            .where(
                biophysical[column].notna()
            )

            .astype("Int8")
        )

    biophysical["Flag_graph_incomplete"] = (

        biophysical["Graph_radius_complete"]

        .eq(0)

        .astype(np.int8)
    )

    flag_columns = [

        "Flag_low_mean_pLDDT",

        "Flag_peptide_break",

        "Flag_nonlocal_CA_proximity",

        "Flag_graph_incomplete"
    ]

    biophysical["Quality_flag_count"] = (

        biophysical[flag_columns]

        .sum(axis=1, min_count=len(flag_columns))
    )

    quality_flagged = biophysical.loc[

        biophysical["Quality_flag_count"].gt(0)

        | biophysical["Structure_QC_passed"].eq(0)

    ].copy()

    quality_flagged[

        [

            "Entry",

            "Length",

            "Split",

            "Structure_QC_passed",

            "Mean_pLDDT",

            "Peptide_break_count",

            "Nonlocal_CA_pairs_below_3A",

            "Graph_radius_complete"

        ] + flag_columns

    ].to_csv(

        REPORTS / "structural_quality_flags.csv",

        index=False
    )

    display(

        biophysical[flag_columns]

        .sum()

        .to_frame("Protein_count")
    )

    # ================================================================
    # H. Save complete dataset
    # ================================================================

    print("\n[11/12] SAVING BIOPHYSICAL DATASET")
    print("-" * 80)

    atomic_parquet(
        biophysical,
        FINAL_OUTPUT
    )

    for split in sorted(
        biophysical["Split"].unique()
    ):

        subset = biophysical.loc[

            biophysical["Split"].eq(split)

        ].copy()

        atomic_parquet(

            subset,

            OUTPUT / f"biophysical_{split}.parquet"
        )

        print(
            split,
            "| Proteins:",
            len(subset)
        )

    preview_columns = [

        "Entry",

        "Sequence_ID",

        "Length",

        "Split",

        "Molecular_weight_Da",

        "Isoelectric_point",

        "GRAVY",

        "Instability_index",

        "Mean_pLDDT",

        "Radius_of_gyration_CA_A",

        "Mean_residue_degree",

        "Graph_contact_density",

        "Backbone_atom_coverage",

        "Mean_CA_CA_distance_A",

        "Peptide_break_count",

        "Structure_QC_passed",

        "Energy_score"
    ]

    biophysical[preview_columns].to_csv(

        OUTPUT / "human_biophysical_summary.csv",

        index=False
    )

    # ================================================================
    # I. Scientific statistics
    # ================================================================

    print("\n[12/12] DATASET STATISTICS")
    print("-" * 80)

    descriptor_columns = [

        "Molecular_weight_Da",

        "Isoelectric_point",

        "Aromaticity",

        "GRAVY",

        "Instability_index",

        "Charge_pH7",

        "Sequence_entropy_bits",

        "Radius_of_gyration_CA_A",

        "Relative_shape_anisotropy",

        "Mean_residue_degree",

        "Graph_contact_density",

        "Mean_CA_CA_distance_A",

        "Mean_N_CA_bond_A",

        "Mean_CA_C_bond_A",

        "Mean_C_O_bond_A",

        "Mean_connected_C_N_bond_A",

        "Backbone_atom_coverage",

        "Phi_psi_valid_fraction",

        "Mean_pLDDT",

        "Peptide_break_count",

        "Nonlocal_CA_pairs_below_3A"
    ]

    descriptor_statistics = (

        biophysical[descriptor_columns]

        .describe(

            percentiles=[
                0.05,
                0.25,
                0.50,
                0.75,
                0.95
            ]
        )

        .T
    )

    descriptor_statistics.to_csv(

        REPORTS / "biophysical_descriptor_statistics.csv"
    )

    coverage_records = []

    for column in (

        descriptor_columns

        + PENDING_PROPERTIES

    ):

        coverage_records.append({

            "Feature":
                column,

            "Available":
                int(
                    biophysical[column].notna().sum()
                ),

            "Missing":
                int(
                    biophysical[column].isna().sum()
                ),

            "Coverage_percent":
                float(
                    100
                    * biophysical[column].notna().mean()
                )
        })

    coverage = pd.DataFrame(
        coverage_records
    )

    coverage.to_csv(

        REPORTS / "biophysical_feature_coverage.csv",

        index=False
    )

    # ================================================================
    # J. Final execution report
    # ================================================================

    stats = {

        "manuscript":
            "BioGeoDiff revision",

        "dataset_version":
            "BioGeoDiff_V2",

        "processing_date":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "runtime":
            "CPU_GPU_hybrid",

        "GPU":
            GPU_NAME,

        "GPU_memory_GB":
            round(gpu_memory, 3),

        "biopython_version":
            Bio.__version__,

        "pytorch_version":
            str(torch.__version__),

        "input_fingerprint":
            INPUT_FINGERPRINT,

        "human_proteins_preserved":
            int(len(biophysical)),

        "unique_human_sequences":
            int(
                biophysical["Sequence_ID"].nunique()
            ),

        "unified_sequences":
            int(len(registry)),

        "sequence_feature_successes":
            int(len(sequence_features)),

        "sequence_feature_failures":
            int(len(sequence_failures)),

        "structure_feature_successes":
            int(len(structure_features)),

        "structure_feature_failures":
            int(
                len(human) - len(structure_features)
            ),

        "complete_radius_graphs":
            int(
                biophysical["Graph_radius_complete"].sum()
            ),

        "proteins_with_quality_flags":
            int(len(quality_flagged)),

        "structural_training_eligible":
            int(
                biophysical[
                    "Structural_training_eligible"
                ].sum()
            ),

        "mean_protein_pLDDT":
            safe_mean(
                biophysical["Mean_pLDDT"]
            ),

        "mean_radius_of_gyration_CA_A":
            safe_mean(
                biophysical[
                    "Radius_of_gyration_CA_A"
                ]
            ),

        "mean_CA_CA_distance_A":
            safe_mean(
                biophysical[
                    "Mean_CA_CA_distance_A"
                ]
            ),

        "mean_backbone_atom_coverage":
            safe_mean(
                biophysical[
                    "Backbone_atom_coverage"
                ]
            ),

        "property_training_sequences":
            int(len(property_train)),

        "property_validation_sequences":
            int(len(property_val)),

        "property_test_sequences":
            int(len(property_test)),

        "external_benchmark_sequences":
            int(
                benchmarks["Sequence_ID"].nunique()
            ),

        "exact_split_audit_passed":
            True,

        "cluster_split_audit_passed":
            True,

        "sequence_descriptor_calculation_completed":
            len(sequence_features) == len(unique_human),

        "structural_descriptor_calculation_completed":
            len(structure_features) == len(human),

        "all_structures_passed_QC":
            bool(
                biophysical["Structure_QC_passed"]
                .eq(1).all()
            ),

        "all_radius_graphs_complete":
            bool(
                biophysical["Graph_radius_complete"]
                .eq(1).all()
            ),

        "force_field_energy_calculated":
            False,

        "DSSP_completed":
            False,

        "property_model_trained":
            False,

        "synthetic_properties_created":
            False,

        "elapsed_minutes":
            round(
                (time.time() - START_TIME) / 60,
                2
            )
    }

    # JSON does not support NaN as a standard value.

    stats = {

        key: (

            None

            if isinstance(value, float)
            and not np.isfinite(value)

            else value
        )

        for key, value in stats.items()
    }

    report_tmp = FINAL_REPORT.with_suffix(".tmp.json")
    with open(report_tmp, "w") as f:

        json.dump(

            stats,

            f,

            indent=4,

            allow_nan=False
        )

    os.replace(report_tmp, FINAL_REPORT)

# =====================================================================
# 15. FINAL DATASET VERIFICATION
# =====================================================================

print("\n" + "=" * 80)
print("BIOGEODIFF STEP 07 - FINAL VERIFICATION")
print("=" * 80)

# Read saved data again to confirm that
# the output exists and is readable.

verified_dataset = pd.read_parquet(
    FINAL_OUTPUT
)

assert len(verified_dataset) == len(human)

assert verified_dataset["Entry"].is_unique

assert set(verified_dataset["Entry"]) == set(
    human["Entry"]
)

torsion_files = {

    path.stem

    for path in TORSIONS.glob("*.npz")
}

valid_structure_entries = set(

    verified_dataset.loc[

        verified_dataset[
            "Structure_QC_passed"
        ].eq(1),

        "Entry"
    ]
)

missing_torsions = (
    valid_structure_entries - torsion_files
)

assert not missing_torsions

# Determine completion from actual saved results.

STEP07_COMPLETE = bool(

    stats.get(
        "sequence_descriptor_calculation_completed"
    )

    and stats.get(
        "structural_descriptor_calculation_completed"
    )

    and verified_dataset[
        "Structure_QC_passed"
    ].eq(1).all()

    and verified_dataset[
        "Graph_radius_complete"
    ].eq(1).all()

    and verified_dataset[
        "Sequence_features_available"
    ].eq(1).all()

    and not missing_torsions
)

print("\nFINAL EXECUTION STATISTICS")

for key, value in stats.items():

    print(f"{key}: {value}")

print("\nDATASET PREVIEW")

display(

    verified_dataset[

        [

            "Entry",

            "Length",

            "Split",

            "Molecular_weight_Da",

            "Isoelectric_point",

            "GRAVY",

            "Mean_pLDDT",

            "Radius_of_gyration_CA_A",

            "Mean_CA_CA_distance_A",

            "Structure_QC_passed",

            "Energy_score"
        ]

    ].head(15)
)

print("\nHUMAN DATASET SPLITS")

display(

    verified_dataset.groupby("Split").agg(

        Human_proteins=(
            "Entry",
            "count"
        ),

        Valid_structures=(
            "Structure_QC_passed",
            "sum"
        ),

        Complete_graphs=(
            "Graph_radius_complete",
            "sum"
        ),

        Mean_pLDDT=(
            "Mean_pLDDT",
            "mean"
        )

    ).reset_index()
)

# =====================================================================
# 16. OBSERVED PROPERTY COVERAGE
# =====================================================================

print("\nOBSERVED PROPERTY COVERAGE")

property_coverage = []

for column in verified_dataset.columns:

    if column.endswith("_observed"):

        known = verified_dataset[column].notna()

        property_coverage.append({

            "Property":
                column,

            "Observed":
                int(known.sum()),

            "Unknown":
                int((~known).sum()),

            "Coverage_percent":
                round(
                    100 * known.mean(),
                    4
                )
        })

property_coverage = pd.DataFrame(
    property_coverage
)

display(property_coverage)

property_coverage.to_csv(

    REPORTS / "human_observed_property_coverage.csv",

    index=False
)

# =====================================================================
# 17. GPU RESOURCE REPORT
# =====================================================================

if torch.cuda.is_available():
    torch.cuda.synchronize()

print("\nGPU RESOURCE REPORT")

print(

    "Peak GPU allocated memory:",

    round(

        torch.cuda.max_memory_allocated()
        / 1024**3,

        4
    ),

    "GB"
)

print(

    "Peak GPU reserved memory:",

    round(

        torch.cuda.max_memory_reserved()
        / 1024**3,

        4
    ),

    "GB"
)

print("\nFINAL FILES")

print("Dataset:", FINAL_OUTPUT)

print("Statistics:", FINAL_REPORT)

print(

    "Dataset size:",

    round(

        FINAL_OUTPUT.stat().st_size
        / 1024**2,

        3
    ),

    "MB"
)

print("Residue-level torsion files:", len(torsion_files))

print("\n" + "=" * 80)

if STEP07_COMPLETE:

    print("STEP 07: COMPLETED AND VERIFIED")

    print("NEXT GPU STEP: ESM-2 PROTEIN EMBEDDINGS")

else:

    print("STEP 07: INCOMPLETE OR QC REVIEW REQUIRED")

    print(
        "Review structural failures and graph "
        "completeness before continuing."
    )

print("FINAL PROPERTY-ENRICHED DATASET: NOT YET COMPLETE")

print("No synthetic biological properties created.")

print(

    "Current execution time:",

    round(

        (time.time() - START_TIME) / 60,

        2
    ),

    "minutes"
)

print("=" * 80)

gc.collect()
torch.cuda.empty_cache()