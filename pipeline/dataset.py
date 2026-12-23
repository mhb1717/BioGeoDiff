# ================================================================
# BIOGEODIFF V2
# HETEROGENEOUS MULTI-TASK PROTEIN DATASET CONSTRUCTION
# Manuscript: BioGeoDiff revision
#
# STEP 05 - COMPLETE DATASET BUILDER
#
# Runtime: CPU
# ================================================================

from pathlib import Path
from datetime import datetime, timezone
from IPython.display import display

import pandas as pd
import numpy as np
import hashlib
import json
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# ================================================================
# 1. PROJECT CONFIGURATION
# ================================================================

BASE = Path(__import__("os").environ["BIOGEODIFF_ROOT"]).parent

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

DATASET = ROOT / "dataset"
PROCESSED = DATASET / "processed"
STRUCTURES = DATASET / "structures"
PROPERTIES = DATASET / "properties"
FINAL = DATASET / "final"
REPORTS = ROOT / "reports"

HETERO = DATASET / "heterogeneous"

OBSERVED = HETERO / "observed"
BENCHMARKS = HETERO / "benchmarks"
REGISTRY = HETERO / "registry"
PREDICTED = HETERO / "predicted"

EMBEDDINGS = DATASET / "embeddings"
ENERGETICS = DATASET / "energetics"
SPLITS = DATASET / "splits"

MODELS = ROOT / "models"
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"

for folder in [
    OBSERVED,
    BENCHMARKS,
    REGISTRY,
    PREDICTED,
    EMBEDDINGS,
    ENERGETICS,
    SPLITS,
    MODELS,
    CHECKPOINTS,
    RESULTS,
    REPORTS
]:
    folder.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("BIOGEODIFF V2 - HETEROGENEOUS DATASET")
print("=" * 80)

print("Project:", ROOT)

# ================================================================
# 2. GLOBAL CONFIGURATION
# ================================================================

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

LOC_MAPPING = {
    "Cytoplasm": "loc_cytoplasm",
    "Nucleus": "loc_nucleus",
    "Extracellular": "loc_extracellular",
    "Cell membrane": "loc_cell_membrane",
    "Mitochondrion": "loc_mitochondrion",
    "Endoplasmic reticulum": "loc_endoplasmic_reticulum",
    "Lysosome/Vacuole": "loc_lysosome",
    "Golgi apparatus": "loc_golgi_apparatus",
    "Peroxisome": "loc_peroxisome"
}

LOC_CLASSES = list(LOC_MAPPING.values())

TASK_COLUMNS = LOC_CLASSES + [
    "membrane_association",
    "Solubility",
    "Usability"
]

MASK_COLUMNS = [
    f"{c}_mask" for c in TASK_COLUMNS
]

SOURCE_TABLES = []
BENCHMARK_TABLES = []
REJECTED_TABLES = []
SOURCE_STATS = []

# ================================================================
# 3. GENERAL UTILITY FUNCTIONS
# ================================================================

def normalize_sequence(sequence):

    if pd.isna(sequence):
        return ""

    return "".join(
        str(sequence).upper().split()
    )


def sequence_id(sequence):

    return hashlib.sha256(
        sequence.encode("utf-8")
    ).hexdigest()


def prepare_sequences(df, seq_column, source):

    df = df.copy()

    df["Sequence"] = df[seq_column].map(
        normalize_sequence
    )

    valid = df["Sequence"].map(
        lambda s: (
            len(s) > 0
            and set(s).issubset(STANDARD_AA)
        )
    )

    rejected = df.loc[~valid].copy()

    if not rejected.empty:

        rejected["Dataset_source"] = source

        REJECTED_TABLES.append(
            rejected[
                ["Dataset_source", "Sequence"]
            ]
        )

    df = df.loc[valid].copy()

    df["Sequence_ID"] = df["Sequence"].map(
        sequence_id
    )

    df["Length"] = df["Sequence"].str.len()

    df["Dataset_source"] = source

    return df


def binary_label(series):

    values = pd.to_numeric(
        series,
        errors="coerce"
    )

    return values.where(
        values.isin([0, 1])
    )


def read_fasta(path):

    records = []

    header = None
    sequence = []

    with open(
        path,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):

                if header is not None:

                    records.append({
                        "Header": header,
                        "Sequence": "".join(sequence)
                    })

                header = line[1:]
                sequence = []

            else:

                sequence.append(line)

        if header is not None:

            records.append({
                "Header": header,
                "Sequence": "".join(sequence)
            })

    return pd.DataFrame(
        records,
        columns=["Header", "Sequence"]
    )


def find_file(filename, search_root=BASE):

    direct = search_root / filename

    if direct.is_file():
        return direct

    matches = sorted(
        search_root.rglob(filename)
    )

    matches = [
        p for p in matches
        if p.is_file()
    ]

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:

        raise RuntimeError(
            f"Multiple files found for {filename}: "
            f"{matches}"
        )

    return None


def register_dataset(df, source, role):

    df = df.copy()

    df["Dataset_source"] = source
    df["Dataset_role"] = role

    for task in TASK_COLUMNS:

        if task not in df.columns:
            df[task] = np.nan

        df[task] = binary_label(df[task])

        df[f"{task}_mask"] = (
            df[task].notna().astype(np.int8)
        )

    if role == "training_candidate":

        SOURCE_TABLES.append(df)

        destination = OBSERVED

    elif role == "external_candidate":

        BENCHMARK_TABLES.append(df)

        destination = BENCHMARKS

    else:

        raise ValueError(
            f"Unsupported dataset role: {role}"
        )

    df.to_parquet(
        destination / f"{source}.parquet",
        index=False
    )

    SOURCE_STATS.append({
        "Dataset": source,
        "Role": role,
        "Records": len(df),
        "Unique_sequences": df["Sequence_ID"].nunique()
    })

    print(
        f"{source:35s} | "
        f"{len(df):7,d} records | {role}"
    )

    return df


# ================================================================
# 4. HUMAN SEQUENCE-STRUCTURE DATASET
# ================================================================

print("\n[1] HUMAN STRUCTURAL DATASET")
print("-" * 80)

human = pd.read_csv(
    PROCESSED / "master_structure_matched.csv",
    low_memory=False
)

human = prepare_sequences(
    human,
    "Sequence",
    "UniProt_AlphaFoldDB"
)

assert human["Entry"].is_unique

available_structures = {
    p.stem for p in STRUCTURES.glob("*.npz")
}

human["Species"] = "Homo sapiens"
human["Taxonomy_ID"] = 9606

human["Structure_path"] = human["Entry"].map(
    lambda x: f"dataset/structures/{x}.npz"
)

human["Has_structure"] = human["Entry"].isin(
    available_structures
).astype(np.int8)

human_registry = human[
    [
        "Entry",
        "Sequence_ID",
        "Sequence",
        "Length",
        "Species",
        "Taxonomy_ID",
        "Structure_path",
        "Has_structure",
        "Dataset_source"
    ]
].copy()

human_registry.to_parquet(
    REGISTRY / "human_structure_registry.parquet",
    index=False
)

print("Human proteins:", len(human_registry))

print(
    "Unique human sequences:",
    human_registry["Sequence_ID"].nunique()
)

print(
    "Available structures:",
    human_registry["Has_structure"].sum()
)

# ================================================================
# 5. LOCALIZATION DATASET
# ================================================================

print("\n[2] LOCALIZATION DATASETS")
print("-" * 80)

loc = pd.read_csv(
    BASE / "localization" / "localization.csv",
    low_memory=False
)

loc = prepare_sequences(
    loc,
    "Sequence",
    "Localization"
)

loc["Plastid"] = binary_label(
    loc["Plastid"]
)

plastid_excluded = loc.loc[
    loc["Plastid"].eq(1)
].copy()

plastid_excluded.to_csv(
    REPORTS / "plastid_excluded.csv",
    index=False
)

loc = loc.loc[
    loc["Plastid"].eq(0)
].copy()

loc = loc.rename(
    columns={
        **LOC_MAPPING,
        "ACC": "Source_ID",
        "Membrane": "membrane_association",
        "Partition": "Source_partition"
    }
)

for column in LOC_CLASSES:

    loc[column] = binary_label(
        loc[column]
    )

loc["Positive_count"] = loc[
    LOC_CLASSES
].sum(axis=1, min_count=1)

# Do not assume that an all-zero compartment
# annotation establishes absence from all compartments.

all_zero = loc["Positive_count"].eq(0)

loc.loc[
    all_zero,
    LOC_CLASSES
] = np.nan

loc["Label_type"] = "source_annotation"

loc["Assay_context"] = (
    "localization_source_annotation"
)

localization_data = register_dataset(
    loc,
    "Localization",
    "training_candidate"
)

print(
    "Excluded plastid records:",
    len(plastid_excluded)
)

print(
    "All-zero localization rows masked:",
    int(all_zero.sum())
)

# ================================================================
# 6. HPA LOCALIZATION BENCHMARK
# ================================================================

hpa = pd.read_csv(
    BASE / "localization" / "hpa_testset.csv"
)

hpa = prepare_sequences(
    hpa,
    "fasta",
    "HPA"
)

hpa = hpa.rename(
    columns={
        **LOC_MAPPING,
        "sid": "Source_ID"
    }
)

hpa["Label_type"] = "benchmark_annotation"

hpa = register_dataset(
    hpa,
    "HPA",
    "external_candidate"
)

# ================================================================
# 7. PSI BIOLOGY SOLUBILITY
# ================================================================

print("\n[3] SOLUBILITY DATASETS")
print("-" * 80)

psi = pd.read_csv(
    BASE / "PSI_Biology_solubility_trainset.csv"
)

psi = prepare_sequences(
    psi,
    "fasta",
    "PSI_Biology"
)

psi = psi.rename(
    columns={
        "sid": "Source_ID",
        "Partition": "Source_partition",
        "solublility|0=Insoluble|1=Soluble":
            "Solubility"
    }
)

psi["Label_type"] = (
    "source_experimental_label"
)

psi["Assay_context"] = (
    "PSI_expression_solubility"
)

psi = register_dataset(
    psi,
    "PSI_Biology",
    "training_candidate"
)

# ================================================================
# 8. NESG BENCHMARK
# ================================================================

nesg = pd.read_csv(
    BASE / "NESG_testset.csv"
)

nesg = prepare_sequences(
    nesg,
    "fasta",
    "NESG"
)

nesg = nesg.rename(
    columns={
        "sid": "Source_ID",
        "solubility": "Solubility"
    }
)

nesg["Label_type"] = (
    "source_experimental_label"
)

nesg["Assay_context"] = (
    "NESG_expression_solubility"
)

nesg = register_dataset(
    nesg,
    "NESG",
    "external_candidate"
)

# ================================================================
# 9. SOLUPROT CSV-FASTA INTEGRATION
# ================================================================

print("\n[4] SOLUPROT DATASET INTEGRATION")
print("-" * 80)

soluprot_root = BASE / "soluprot_data"

def load_soluprot(split_name, role):

    csv_path = find_file(
        f"{split_name}_set.csv",
        soluprot_root
    )

    fasta_path = find_file(
        f"{split_name}_set.fasta",
        soluprot_root
    )

    if csv_path is None or fasta_path is None:

        print(
            "Missing SoluProt files:",
            split_name
        )

        return None

    labels = pd.read_csv(
        csv_path,
        dtype={"sid": str}
    )

    fasta = read_fasta(fasta_path)

    fasta["sid"] = fasta["Header"].map(
        lambda x: x.split()[0]
    )

    labels["sid"] = labels["sid"].str.strip()
    fasta["sid"] = fasta["sid"].str.strip()

    if not labels["sid"].is_unique:

        raise ValueError(
            "Duplicate SoluProt CSV identifiers"
        )

    if not fasta["sid"].is_unique:

        raise ValueError(
            "Duplicate SoluProt FASTA identifiers"
        )

    merged = labels.merge(
        fasta[["sid", "Sequence"]],
        on="sid",
        how="inner",
        validate="one_to_one"
    )

    print(
        f"SoluProt {split_name}: "
        f"{len(merged)}/{len(labels)} "
        "CSV-FASTA records matched"
    )

    source = f"SoluProt_{split_name}"

    merged = prepare_sequences(
        merged,
        "Sequence",
        source
    )

    merged = merged.rename(
        columns={
            "sid": "Source_ID",
            "solubility": "Solubility"
        }
    )

    merged["Label_type"] = (
        "source_experimental_label"
    )

    merged["Assay_context"] = (
        "SoluProt_expression_solubility"
    )

    return register_dataset(
        merged,
        source,
        role
    )


soluprot_train = load_soluprot(
    "training",
    "training_candidate"
)

soluprot_test = load_soluprot(
    "test",
    "external_candidate"
)

# ================================================================
# 10. PROTSOLM DATASET INVENTORY
# ================================================================

print("\n[5] PROTSOLM DATASETS")
print("-" * 80)

protsolm_root = BASE / "ProtSolM-main"

protsolm_tables = []

if protsolm_root.exists():

    for path in sorted(
        protsolm_root.rglob("*.csv")
    ):

        if path.name.endswith("_feature.csv"):
            continue

        df = pd.read_csv(
            path,
            low_memory=False
        )

        required = {
            "name",
            "label",
            "aa_seq"
        }

        if not required.issubset(df.columns):
            continue

        source = (
            "ProtSolM_"
            + path.parent.name
            + "_"
            + path.stem
        )

        df = prepare_sequences(
            df,
            "aa_seq",
            source
        )

        df = df.rename(
            columns={
                "name": "Source_ID",
                "label": "Raw_solubility_label"
            }
        )

        df["Dataset_role"] = (
            "pending_label_definition_review"
        )

        df.to_parquet(
            OBSERVED / f"{source}_raw.parquet",
            index=False
        )

        protsolm_tables.append(df)

        print(
            source,
            "| Records:",
            len(df)
        )

        print(
            df["Raw_solubility_label"]
            .value_counts(dropna=False)
            .to_dict()
        )

        SOURCE_STATS.append({
            "Dataset": source,
            "Role": "pending_label_review",
            "Records": len(df),
            "Unique_sequences":
                df["Sequence_ID"].nunique()
        })

# ProtSolM label definitions and assay details
# must be verified before supervised integration.

# ================================================================
# 11. PRICE USABILITY DATASET
# ================================================================

print("\n[6] PROTEIN USABILITY DATASET")
print("-" * 80)

price_path = (
    BASE / "Price_usability_trainset.csv"
)

if price_path.exists():

    price = pd.read_csv(price_path)

    price = prepare_sequences(
        price,
        "fasta",
        "Price_Usability"
    )

    price = price.rename(
        columns={
            "sid": "Source_ID",
            "Partition": "Source_partition",
            "Usability|0=NotUsable|1=Usable":
                "Usability"
        }
    )

    price["Label_type"] = (
        "source_experimental_label"
    )

    price["Assay_context"] = (
        "protein_usability"
    )

    price = register_dataset(
        price,
        "Price_Usability",
        "training_candidate"
    )

# ================================================================
# 12. SORTING SIGNAL DATASET
# ================================================================

print("\n[7] SORTING SIGNAL ANNOTATIONS")
print("-" * 80)

sorting_path = (
    BASE / "localization"
    / "SortingSignalsSwissprot.csv"
)

if sorting_path.exists():

    sorting = pd.read_csv(sorting_path)

    sorting = prepare_sequences(
        sorting,
        "Sequence",
        "SortingSignalsSwissprot"
    )

    sorting["Annotation_length"] = (
        sorting["AnnotEncoded"]
        .astype(str)
        .str.len()
    )

    sorting["Annotation_length_match"] = (
        sorting["Annotation_length"]
        .eq(sorting["Length"])
        .astype(np.int8)
    )

    sorting.to_parquet(
        OBSERVED / "sorting_signals_raw.parquet",
        index=False
    )

    print("Sorting signal records:", len(sorting))

    print(
        "Matching annotation lengths:",
        sorting["Annotation_length_match"].sum()
    )

    SOURCE_STATS.append({
        "Dataset": "SortingSignalsSwissprot",
        "Role": "supplementary_annotation",
        "Records": len(sorting),
        "Unique_sequences":
            sorting["Sequence_ID"].nunique()
    })

# ================================================================
# 13. SEPARATE SAFETY RESOURCE INVENTORY
# ================================================================

print("\n[8] SAFETY RESOURCE INVENTORY")
print("-" * 80)

toxicity_root = BASE / "toxicity"

safety_inventory = []

if toxicity_root.exists():

    for path in sorted(
        toxicity_root.glob("*.fasta")
    ):

        with open(
            path,
            "r",
            errors="replace"
        ) as f:

            count = sum(
                line.startswith(">")
                for line in f
            )

        safety_inventory.append({
            "File": str(path.relative_to(BASE)),
            "Records": count,
            "Role": "separate_safety_resource"
        })

        print(
            path.name,
            "| Records:",
            count
        )

pd.DataFrame(
    safety_inventory
).to_csv(
    REPORTS / "safety_resource_inventory.csv",
    index=False
)

# Safety resources are not merged into
# generative optimization targets.

# ================================================================
# 14. COMBINE SUPERVISED OBSERVATIONS
# ================================================================

print("\n[9] COMBINING SUPERVISED DATASETS")
print("-" * 80)

observations = pd.concat(
    SOURCE_TABLES,
    ignore_index=True,
    sort=False
)

benchmarks = pd.concat(
    BENCHMARK_TABLES,
    ignore_index=True,
    sort=False
)

observations.to_parquet(
    HETERO / "all_supervised_observations.parquet",
    index=False
)

benchmarks.to_parquet(
    HETERO / "all_benchmark_observations.parquet",
    index=False
)

print(
    "Total supervised observations:",
    len(observations)
)

print(
    "Total benchmark observations:",
    len(benchmarks)
)

# ================================================================
# 15. BUILD UNIFIED SEQUENCE REGISTRY
# ================================================================

print("\n[10] UNIFIED PROTEIN SEQUENCE REGISTRY")
print("-" * 80)

registry_columns = [
    "Sequence_ID",
    "Sequence",
    "Length",
    "Dataset_source"
]

all_records = pd.concat(
    [
        human_registry[registry_columns],
        observations[registry_columns],
        benchmarks[registry_columns]
    ],
    ignore_index=True
)

source_mapping = (
    all_records.groupby("Sequence_ID")[
        "Dataset_source"
    ]
    .agg(lambda x: "|".join(sorted(set(x))))
    .rename("Sources")
    .reset_index()
)

unified = all_records[
    [
        "Sequence_ID",
        "Sequence",
        "Length"
    ]
].drop_duplicates(
    subset="Sequence_ID"
)

unified = unified.merge(
    source_mapping,
    on="Sequence_ID",
    validate="one_to_one"
)

human_ids = set(
    human_registry["Sequence_ID"]
)

structure_ids = set(
    human_registry.loc[
        human_registry["Has_structure"].eq(1),
        "Sequence_ID"
    ]
)

benchmark_ids = set(
    benchmarks["Sequence_ID"]
)

unified["Is_human_target"] = (
    unified["Sequence_ID"].isin(human_ids)
    .astype(np.int8)
)

unified["Has_structure"] = (
    unified["Sequence_ID"].isin(structure_ids)
    .astype(np.int8)
)

unified["Is_benchmark_candidate"] = (
    unified["Sequence_ID"].isin(benchmark_ids)
    .astype(np.int8)
)

unified["Split"] = "unassigned"

unified["Homology_cluster"] = pd.NA

unified.to_parquet(
    REGISTRY / "unified_protein_registry.parquet",
    index=False
)

print("Total source records:", len(all_records))

print("Unique sequences:", len(unified))

# ================================================================
# 16. MASKED MULTI-TASK DATASET
# ================================================================

print("\n[11] MASKED MULTI-TASK DATASET")
print("-" * 80)

# Preserve assay-specific observations.
# Consensus labels are a secondary view.
# Conflicting labels remain unknown.

grouped = observations.groupby("Sequence_ID")

label_counts = grouped[
    TASK_COLUMNS
].nunique(dropna=True)

label_values = grouped[
    TASK_COLUMNS
].first()

conflicts = label_counts.gt(1)

label_values = label_values.mask(
    conflicts
).reset_index()

conflict_report = conflicts.reset_index()

conflict_report.to_csv(
    REPORTS / "multitask_label_conflicts.csv",
    index=False
)

multitask = unified.merge(
    label_values,
    on="Sequence_ID",
    how="left",
    validate="one_to_one"
)

for column in TASK_COLUMNS:

    multitask[f"{column}_mask"] = (
        multitask[column]
        .notna()
        .astype(np.int8)
    )

multitask["Available_labels"] = (
    multitask[MASK_COLUMNS].sum(axis=1)
)

multitask["Supervised_candidate"] = (
    multitask["Available_labels"].gt(0)
    & multitask["Is_benchmark_candidate"].eq(0)
).astype(np.int8)

multitask.to_parquet(
    HETERO / "biogeodiff_multitask_observed.parquet",
    index=False
)

print("Multi-task records:", len(multitask))

print(
    "Supervised candidates:",
    multitask["Supervised_candidate"].sum()
)

print(
    "Proteins without labels:",
    multitask["Available_labels"].eq(0).sum()
)

# ================================================================
# 17. BENCHMARK LEAKAGE AUDIT
# ================================================================

print("\n[12] EXACT SEQUENCE OVERLAP AUDIT")
print("-" * 80)

training_ids = set(
    observations["Sequence_ID"]
)

benchmark_audit = []

for source, df in benchmarks.groupby(
    "Dataset_source"
):

    overlap = df["Sequence_ID"].isin(
        training_ids
    )

    human_overlap = df["Sequence_ID"].isin(
        human_ids
    )

    benchmark_audit.append({
        "Benchmark": source,
        "Records": len(df),
        "Exact_training_overlap": int(
            overlap.sum()
        ),
        "Exact_human_overlap": int(
            human_overlap.sum()
        ),
        "Without_exact_training_overlap": int(
            (~overlap).sum()
        )
    })

benchmark_audit = pd.DataFrame(
    benchmark_audit
)

benchmark_audit.to_csv(
    REPORTS / "benchmark_exact_overlap.csv",
    index=False
)

print(
    benchmark_audit.to_string(index=False)
)

# Reserve benchmark sequences across all tasks.

observations["Exact_benchmark_overlap"] = (
    observations["Sequence_ID"].isin(
        benchmark_ids
    ).astype(np.int8)
)

eligible_observations = observations.loc[
    observations["Exact_benchmark_overlap"].eq(0)
].copy()

eligible_observations.to_parquet(
    HETERO /
    "supervised_candidates_no_exact_benchmark_overlap.parquet",
    index=False
)

# ================================================================
# 18. HUMAN PROPERTY ANNOTATION TARGETS
# ================================================================

print("\n[13] HUMAN PROPERTY ANNOTATION TARGETS")
print("-" * 80)

target = human_registry.merge(
    multitask[
        ["Sequence_ID"]
        + TASK_COLUMNS
        + MASK_COLUMNS
    ],
    on="Sequence_ID",
    how="left",
    validate="many_to_one"
)

for column in TASK_COLUMNS:

    target = target.rename(
        columns={
            column: f"{column}_observed"
        }
    )

    target[f"{column}_predicted"] = np.nan

    target[f"{column}_uncertainty"] = np.nan

# Structural properties to be calculated later.

STRUCTURAL_PROPERTIES = [
    "Mean_pLDDT",
    "Radius_of_gyration",
    "Contact_density",
    "Helix_fraction",
    "Sheet_fraction",
    "Coil_fraction",
    "Solvent_accessible_surface_area",
    "Ramachandran_favored_fraction",
    "Steric_clash_score",
    "Backbone_geometry_score",
    "Energy_score"
]

for column in STRUCTURAL_PROPERTIES:

    target[column] = np.nan

    target[f"{column}_mask"] = 0

target["Prediction_model"] = pd.NA

target["Prediction_status"] = "not_computed"

target["Energy_method"] = pd.NA

target["Homology_cluster"] = pd.NA

target["Split"] = "unassigned"

target["Is_benchmark_candidate"] = (
    target["Sequence_ID"].isin(benchmark_ids)
    .astype(np.int8)
)

assert target["Entry"].is_unique

target.to_parquet(
    HETERO / "human_property_annotation_targets.parquet",
    index=False
)

print("Human target records:", len(target))

print(
    "Human target structures:",
    target["Has_structure"].sum()
)

print(
    "Observed solubility labels:",
    target["Solubility_observed"].notna().sum()
)

# ================================================================
# 19. PROPERTY COVERAGE STATISTICS
# ================================================================

print("\n[14] PROPERTY COVERAGE")
print("-" * 80)

coverage = []

for column in TASK_COLUMNS:

    known = multitask[column].notna().sum()

    positive = multitask[column].eq(1).sum()

    negative = multitask[column].eq(0).sum()

    coverage.append({
        "Property": column,
        "Known": int(known),
        "Positive": int(positive),
        "Source_negative": int(negative),
        "Unknown": int(len(multitask) - known),
        "Coverage_percent": round(
            100 * known / len(multitask),
            4
        )
    })

coverage = pd.DataFrame(coverage)

coverage.to_csv(
    REPORTS / "heterogeneous_property_coverage.csv",
    index=False
)

print(coverage.to_string(index=False))

# ================================================================
# 20. SAVE SOURCE STATISTICS
# ================================================================

source_stats = pd.DataFrame(
    SOURCE_STATS
)

source_stats.to_csv(
    REPORTS / "heterogeneous_source_statistics.csv",
    index=False
)

if REJECTED_TABLES:

    rejected = pd.concat(
        REJECTED_TABLES,
        ignore_index=True
    )

else:

    rejected = pd.DataFrame(
        columns=[
            "Dataset_source",
            "Sequence"
        ]
    )

rejected.to_csv(
    REPORTS / "heterogeneous_rejected_sequences.csv",
    index=False
)

# ================================================================
# 21. EXPORT FASTA FOR HOMOLOGY SCREENING
# ================================================================

fasta_output = (
    SPLITS / "unified_sequences.fasta"
)

with open(fasta_output, "w") as f:

    for row in unified.itertuples(index=False):

        f.write(
            f">{row.Sequence_ID}\n"
        )

        sequence = row.Sequence

        for i in range(
            0,
            len(sequence),
            80
        ):

            f.write(
                sequence[i:i + 80] + "\n"
            )

print("\nFASTA exported:", fasta_output)

# ================================================================
# 22. FINAL QUALITY CONTROL
# ================================================================

assert unified["Sequence_ID"].is_unique

assert multitask["Sequence_ID"].is_unique

assert target["Entry"].is_unique

assert len(target) == len(human_registry)

for column in TASK_COLUMNS:

    assert multitask[
        column
    ].dropna().isin([0, 1]).all()

    assert (
        multitask[f"{column}_mask"]
        == multitask[column].notna().astype(int)
    ).all()

assert not eligible_observations[
    "Sequence_ID"
].isin(benchmark_ids).any()

# ================================================================
# 23. FINAL DATASET STATISTICS
# ================================================================

stats = {
    "manuscript": "BioGeoDiff revision",

    "dataset_version": "BioGeoDiff_V2",

    "processing_date": datetime.now(
        timezone.utc
    ).isoformat(),

    "human_target_proteins": int(len(target)),

    "human_unique_sequences": int(
        target["Sequence_ID"].nunique()
    ),

    "human_structures": int(
        target["Has_structure"].sum()
    ),

    "supervised_source_observations": int(
        len(observations)
    ),

    "supervised_observations_no_exact_benchmark_overlap":
        int(len(eligible_observations)),

    "benchmark_observations": int(
        len(benchmarks)
    ),

    "total_unique_sequences": int(
        len(unified)
    ),

    "supervised_unique_candidates": int(
        multitask["Supervised_candidate"].sum()
    ),

    "number_of_property_outputs": len(
        TASK_COLUMNS
    ),

    "property_outputs": TASK_COLUMNS,

    "rejected_sequences": int(
        len(rejected)
    ),

    "excluded_plastid_records": int(
        len(plastid_excluded)
    ),

    "protsolm_raw_records": int(
        sum(len(df) for df in protsolm_tables)
    ),

    "homology_screening_completed": False,

    "property_model_trained": False,

    "human_predictions_completed": False,

    "energy_calculations_completed": False
}

with open(
    REPORTS / "heterogeneous_dataset_statistics.json",
    "w"
) as f:

    json.dump(stats, f, indent=4)

# ================================================================
# 24. PRINT COMPLETE RESULTS
# ================================================================

print("\n" + "=" * 80)
print("BIOGEODIFF V2 DATASET CONSTRUCTION COMPLETED")
print("=" * 80)

for key, value in stats.items():

    print(f"{key}: {value}")

print("\nSOURCE DATASET SUMMARY")
print("-" * 80)

print(
    source_stats.to_string(index=False)
)

print("\nFINAL PROPERTY COVERAGE")
print("-" * 80)

print(
    coverage.to_string(index=False)
)

print("\nGENERATED FILES")
print("-" * 80)

for path in sorted(
    HETERO.rglob("*.parquet")
):

    size_mb = (
        path.stat().st_size / 1024**2
    )

    print(
        path.relative_to(DATASET),
        "|",
        round(size_mb, 3),
        "MB"
    )

print("\nAll quality-control assertions passed.")

print(
    "\nNEXT STEP: "
    "MMseqs2 homology-aware dataset splitting"
)

print("=" * 80)