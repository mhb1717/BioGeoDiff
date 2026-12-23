# ============================================================
# BIOGEODIFF INTEGRATED V6
# INDEPENDENT STRUCTURAL QUALITY AND CONFIDENCE AUDIT
# ============================================================

from google.colab import drive
drive.mount("/content/drive")

import sys
import subprocess

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "biopython", "numpy", "pandas",
    "scipy", "matplotlib", "tqdm"
])

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from Bio.PDB import PDBParser
from Bio.PDB.vectors import calc_dihedral
from scipy.spatial import cKDTree
from tqdm.auto import tqdm

import json
import shutil
import hashlib
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

OUT = ROOT / "results/V6_FINAL_STRUCTURAL_AUDIT"

TABLES = OUT / "tables"
FIGURES = OUT / "figures"
REPORTS = OUT / "reports"

for folder in [OUT, TABLES, FIGURES, REPORTS]:
    folder.mkdir(parents=True, exist_ok=True)

MANIFEST = (
    ROOT / "results/step32b_fix_ramachandran/"
    "structure_manifest.csv"
)

CHECKPOINT = (
    ROOT / "checkpoints/integrated_v6/"
    "fdda4a49cef1faecdf89/best_model.pt"
)

assert MANIFEST.exists(), f"Missing manifest: {MANIFEST}"
assert CHECKPOINT.exists(), f"Missing checkpoint: {CHECKPOINT}"

manifest = pd.read_csv(MANIFEST)

required = {"Group", "ID", "PDB_path"}

assert required.issubset(manifest.columns), (
    f"Available columns: {manifest.columns.tolist()}"
)

print("=" * 70)
print("BIOGEODIFF INTEGRATED V6")
print("=" * 70)

print("Structures:", len(manifest))
print(manifest.groupby("Group").size())

# ============================================================
# 2. CHECKPOINT PRESERVATION
# ============================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


checkpoint_before = sha256_file(CHECKPOINT)

# ============================================================
# 3. INDEPENDENT GEOMETRY FUNCTIONS
# ============================================================

parser = PDBParser(QUIET=True)


def distance(atom1, atom2):

    return float(
        np.linalg.norm(
            atom1.coord - atom2.coord
        )
    )


def dihedral(a, b, c, d):

    return float(
        np.degrees(
            calc_dihedral(
                a.get_vector(),
                b.get_vector(),
                c.get_vector(),
                d.get_vector()
            )
        )
    )


def safe_mean(x):

    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    return float(x.mean()) if len(x) else np.nan


def safe_fraction(x):

    return float(np.mean(x)) if len(x) else np.nan


def connected(r1, r2):

    if "C" not in r1 or "N" not in r2:
        return False

    return distance(r1["C"], r2["N"]) <= 2.0


# ============================================================
# 4. ANALYZE EACH STRUCTURE
# ============================================================

def analyze_structure(path, group, protein_id):

    structure = parser.get_structure(
        str(protein_id), str(path)
    )

    model = next(structure.get_models())

    torsions = []
    ca_distances = []
    cn_distances = []
    nca_distances = []
    cac_distances = []
    omega_angles = []
    all_ca = []
    confidence = []

    proximity_pairs = 0
    total_residues = 0
    peptide_breaks = 0
    complete_backbone = 0

    for chain in model:

        residues = [
            r for r in chain
            if r.id[0] == " " and "CA" in r
        ]

        total_residues += len(residues)

        if not residues:
            continue

        coords = np.asarray([
            r["CA"].coord for r in residues
        ], dtype=float)

        if not np.isfinite(coords).all():
            raise ValueError("Nonfinite coordinates")

        all_ca.extend(coords)

        confidence.extend([
            float(r["CA"].bfactor)
            for r in residues
        ])

        # ----------------------------------------------------
        # Consecutive C-alpha distances
        # ----------------------------------------------------

        if len(coords) > 1:

            distances = np.linalg.norm(
                np.diff(coords, axis=0),
                axis=1
            )

            ca_distances.extend(distances)

        # ----------------------------------------------------
        # Nonlocal C-alpha proximity
        # Not equivalent to all-atom steric clashes
        # ----------------------------------------------------

        tree = cKDTree(coords)

        pairs = tree.query_pairs(
            r=3.0,
            output_type="ndarray"
        )

        if len(pairs):

            separation = np.abs(
                pairs[:, 0] - pairs[:, 1]
            )

            proximity_pairs += int(
                np.sum(separation >= 3)
            )

        # ----------------------------------------------------
        # Backbone bond lengths and torsions
        # ----------------------------------------------------

        for i, residue in enumerate(residues):

            phi = np.nan
            psi = np.nan
            omega = np.nan

            if all(
                a in residue for a in ["N", "CA", "C"]
            ):

                complete_backbone += 1

                nca_distances.append(
                    distance(
                        residue["N"],
                        residue["CA"]
                    )
                )

                cac_distances.append(
                    distance(
                        residue["CA"],
                        residue["C"]
                    )
                )

                if i > 0:

                    previous = residues[i - 1]

                    if connected(previous, residue):

                        phi = dihedral(
                            previous["C"],
                            residue["N"],
                            residue["CA"],
                            residue["C"]
                        )

                if i < len(residues) - 1:

                    following = residues[i + 1]

                    if "N" in following:

                        cn = distance(
                            residue["C"],
                            following["N"]
                        )

                        cn_distances.append(cn)

                        if cn > 2.0:
                            peptide_breaks += 1

                    if connected(residue, following):

                        psi = dihedral(
                            residue["N"],
                            residue["CA"],
                            residue["C"],
                            following["N"]
                        )

                        if "CA" in following:

                            omega = dihedral(
                                residue["CA"],
                                residue["C"],
                                following["N"],
                                following["CA"]
                            )

                            omega_angles.append(omega)

            torsions.append({
                "Group": group,
                "ID": protein_id,
                "Chain": chain.id,
                "Residue_number": residue.id[1],
                "Insertion_code": residue.id[2],
                "Residue": residue.resname,
                "Phi": phi,
                "Psi": psi,
                "Omega": omega
            })

    if not all_ca:
        raise ValueError("No C-alpha atoms")

    all_ca = np.asarray(all_ca, dtype=float)

    centered = all_ca - all_ca.mean(axis=0)

    rg = np.sqrt(
        np.mean(
            np.sum(centered ** 2, axis=1)
        )
    )

    ca = np.asarray(ca_distances)
    cn = np.asarray(cn_distances)
    omega = np.asarray(omega_angles)
    conf = np.asarray(confidence)

    valid_torsions = sum(
        np.isfinite(r["Phi"]) and
        np.isfinite(r["Psi"])
        for r in torsions
    )

    # Confidence interpretation is restricted to refolded
    # structures, not raw/refined B-factor placeholders.

    is_refolded = "refold" in str(group).lower()

    apparent_scale = "not_applicable"
    provisional_plddt = np.nan

    if is_refolded and len(conf):

        if conf.min() >= 0 and conf.max() <= 1.0:

            apparent_scale = "apparent_0_to_1"
            provisional_plddt = float(conf.mean() * 100)

        elif conf.min() >= 0 and conf.max() <= 100:

            apparent_scale = "apparent_0_to_100"
            provisional_plddt = float(conf.mean())

        else:

            apparent_scale = "unexpected_range"

    metrics = {

        "Group": group,
        "ID": protein_id,

        "Residues": total_residues,

        "Backbone_complete_percent":
            100 * complete_backbone / total_residues,

        "Phi_psi_evaluable_residues":
            valid_torsions,

        "Phi_psi_coverage_percent":
            100 * valid_torsions / total_residues,

        "Mean_CA_distance":
            safe_mean(ca),

        "Valid_CA_distance_percent":
            100 * safe_fraction(
                (ca >= 3.0) & (ca <= 4.5)
            ),

        "Mean_N_CA_distance":
            safe_mean(nca_distances),

        "Mean_CA_C_distance":
            safe_mean(cac_distances),

        "Mean_peptide_CN_distance":
            safe_mean(cn),

        "Peptide_breaks":
            peptide_breaks,

        "Nonlocal_CA_proximity_pairs":
            proximity_pairs,

        "Nonlocal_CA_pairs_per_100_residues":
            100 * proximity_pairs / total_residues,

        "Radius_of_gyration":
            float(rg),

        "Trans_omega_percent":
            100 * safe_fraction(
                np.abs(omega) >= 150
            ),

        "Raw_Bfactor_min":
            float(conf.min()),

        "Raw_Bfactor_max":
            float(conf.max()),

        "Raw_Bfactor_mean":
            float(conf.mean()),

        "Apparent_confidence_scale":
            apparent_scale,

        "Provisional_mean_pLDDT":
            provisional_plddt
    }

    return metrics, torsions


# ============================================================
# 5. EXECUTE ALL EXISTING V6 STRUCTURES
# ============================================================

metrics_rows = []
torsion_rows = []
failures = []

for _, row in tqdm(
    manifest.iterrows(),
    total=len(manifest),
    desc="Independent V6 structural audit"
):

    path = Path(str(row["PDB_path"]))

    if not path.is_absolute():
        path = ROOT / path

    try:

        if not path.exists():
            raise FileNotFoundError(str(path))

        metrics, torsions = analyze_structure(
            path,
            row["Group"],
            row["ID"]
        )

        metrics_rows.append(metrics)
        torsion_rows.extend(torsions)

    except Exception as exc:

        failures.append({
            "Group": row["Group"],
            "ID": row["ID"],
            "Path": str(path),
            "Error": str(exc)
        })

metrics_df = pd.DataFrame(metrics_rows)
torsions_df = pd.DataFrame(torsion_rows)

failures_df = pd.DataFrame(
    failures,
    columns=["Group", "ID", "Path", "Error"]
)

failures_df.to_csv(
    TABLES / "failed_structures.csv",
    index=False
)

if metrics_df.empty:

    raise RuntimeError(
        "No structures could be analyzed. "
        "See failed_structures.csv."
    )

metrics_df.to_csv(
    TABLES / "independent_geometry_per_protein.csv",
    index=False
)

torsions_df.to_csv(
    TABLES / "independent_backbone_torsions.csv",
    index=False
)

# ============================================================
# 6. GROUP STATISTICS
# ============================================================

metric_columns = [
    "Backbone_complete_percent",
    "Phi_psi_coverage_percent",
    "Mean_CA_distance",
    "Valid_CA_distance_percent",
    "Mean_N_CA_distance",
    "Mean_CA_C_distance",
    "Mean_peptide_CN_distance",
    "Peptide_breaks",
    "Nonlocal_CA_proximity_pairs",
    "Nonlocal_CA_pairs_per_100_residues",
    "Radius_of_gyration",
    "Trans_omega_percent",
    "Provisional_mean_pLDDT"
]

summary = (
    metrics_df.groupby("Group")[metric_columns]
    .agg(["mean", "std", "median", "count"])
)

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary.to_csv(
    TABLES / "independent_geometry_summary.csv"
)

print("\nSTRUCTURAL SUMMARY")

print(
    metrics_df.groupby("Group")[
        [
            "Mean_CA_distance",
            "Valid_CA_distance_percent",
            "Mean_peptide_CN_distance",
            "Nonlocal_CA_proximity_pairs",
            "Radius_of_gyration",
            "Phi_psi_coverage_percent"
        ]
    ].mean().round(4).to_string()
)

# ============================================================
# 7. PUBLICATION FIGURE SETTINGS
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})


def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "pdf", "svg"]:

        fig.savefig(
            FIGURES / f"{name}.{extension}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.close(fig)


# ============================================================
# 8. INDEPENDENT RAMACHANDRAN DISTRIBUTIONS
# ============================================================

for group, data in torsions_df.groupby("Group"):

    valid = data.dropna(
        subset=["Phi", "Psi"]
    )

    if valid.empty:
        continue

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.hexbin(
        valid["Phi"],
        valid["Psi"],
        gridsize=60,
        extent=(-180, 180, -180, 180),
        bins="log",
        mincnt=1
    )

    ax.set_xlim(-180, 180)
    ax.set_ylim(-180, 180)

    ax.set_xticks(
        np.arange(-180, 181, 60)
    )

    ax.set_yticks(
        np.arange(-180, 181, 60)
    )

    ax.set_xlabel("Phi (degrees)")
    ax.set_ylabel("Psi (degrees)")

    ax.set_title(
        f"{group.replace('_', ' ').title()}\n"
        f"Evaluable residues: {len(valid):,}"
    )

    ax.set_aspect("equal")

    save_figure(
        fig,
        f"Ramachandran_{group}"
    )

# ============================================================
# 9. STRUCTURAL FAILURE-MODE FIGURES
# ============================================================

plot_metrics = {

    "Mean_CA_distance":
        "Mean consecutive Cα distance (Å)",

    "Valid_CA_distance_percent":
        "Valid Cα distances (%)",

    "Mean_peptide_CN_distance":
        "Mean peptide C–N distance (Å)",

    "Nonlocal_CA_pairs_per_100_residues":
        "Nonlocal Cα proximity pairs per 100 residues",

    "Radius_of_gyration":
        "Radius of gyration (Å)",

    "Phi_psi_coverage_percent":
        "Evaluable backbone torsions (%)",

    "Trans_omega_percent":
        "Trans-like omega angles (%)"
}

for column, ylabel in plot_metrics.items():

    groups = []
    values = []

    for group, data in metrics_df.groupby("Group"):

        x = data[column].dropna().values

        if len(x):

            groups.append(
                group.replace("_", " ")
            )

            values.append(x)

    if not values:
        continue

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.boxplot(
        values,
        tick_labels=groups,
        showmeans=True,
        showfliers=False
    )

    ax.set_ylabel(ylabel)

    ax.tick_params(
        axis="x",
        rotation=20
    )

    save_figure(
        fig,
        f"Comparison_{column}"
    )

# ============================================================
# 10. ESMFOLD CONFIDENCE AUDIT
# ============================================================

confidence_df = metrics_df[
    metrics_df[
        "Apparent_confidence_scale"
    ] != "not_applicable"
].copy()

confidence_df.to_csv(
    TABLES / "ESMFold_confidence_scale_audit.csv",
    index=False
)

if not confidence_df.empty:

    confidence_summary = (
        confidence_df.groupby("Group")[
            "Provisional_mean_pLDDT"
        ].agg(["mean", "std", "median", "count"])
    )

    confidence_summary.to_csv(
        TABLES / "ESMFold_provisional_confidence_summary.csv"
    )

    print("\nPROVISIONAL CONFIDENCE SUMMARY")
    print(confidence_summary.round(4))

    print("\nAPPARENT EXPORT SCALES")

    print(
        confidence_df.groupby(
            ["Group", "Apparent_confidence_scale"]
        ).size()
    )

    groups = []
    values = []

    for group, data in confidence_df.groupby("Group"):

        x = data[
            "Provisional_mean_pLDDT"
        ].dropna().values

        if len(x):

            groups.append(
                group.replace("_", " ")
            )

            values.append(x)

    if values:

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.boxplot(
            values,
            tick_labels=groups,
            showmeans=True
        )

        ax.set_ylabel("Provisional mean pLDDT")
        ax.set_ylim(0, 105)

        ax.axhline(
            70,
            linestyle="--",
            linewidth=1
        )

        ax.axhline(
            90,
            linestyle=":",
            linewidth=1
        )

        save_figure(
            fig,
            "ESMFold_provisional_confidence"
        )

# ============================================================
# 11. CHECKPOINT INTEGRITY AND FINAL REPORT
# ============================================================

checkpoint_after = sha256_file(CHECKPOINT)

assert checkpoint_before == checkpoint_after, (
    "Checkpoint integrity verification failed"
)

report = {

    "Model": "BioGeoDiff Integrated V6",

    "Structures_expected":
        int(len(manifest)),

    "Structures_analyzed":
        int(len(metrics_df)),

    "Failed_structures":
        int(len(failures_df)),

    "Independent_torsion_calculation":
        "Biopython",

    "Independent_favored_region_classification":
        False,

    "Confidence_range_audited":
        not confidence_df.empty,

    "Historical_ESMFold_exporter_verified":
        False,

    "Confidence_values_provisional":
        True,

    "Molecular_docking_performed":
        False,

    "Binding_affinity_calculated":
        False,

    "Checkpoint_SHA256":
        checkpoint_after,

    "Checkpoint_unchanged":
        checkpoint_before == checkpoint_after,

    "Model_retrained":
        False,

    "Figures_created":
        len(list(FIGURES.glob("*.png"))),

    "Structural_audit_complete":
        len(metrics_df) == len(manifest)
}

with open(
    REPORTS / "V6_STRUCTURAL_AUDIT.json",
    "w"
) as f:

    json.dump(report, f, indent=4)

# ============================================================
# 12. SAVE ZIP ARCHIVE
# ============================================================

archive = shutil.make_archive(
    str(ROOT / "results/BioGeoDiff_V6_Final_Structural_Audit"),
    "zip",
    root_dir=OUT
)

print("\n" + "=" * 70)
print("FINAL V6 STRUCTURAL AUDIT")
print("=" * 70)

print(json.dumps(report, indent=4))

print("\nResults:", OUT)
print("ZIP:", archive)