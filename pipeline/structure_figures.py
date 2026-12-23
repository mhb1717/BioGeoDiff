# ============================================================
# BIOGEODIFF — STEP 32E.5
# CONSOLIDATED STRUCTURAL VALIDATION AND PUBLICATION FIGURES
#
# Actual measured results only
# No synthetic structures
# No hardcoded evaluation measurements
# No manual upload
# ============================================================

from pathlib import Path
from collections import defaultdict
from scipy.stats import spearmanr

import hashlib
import json
import html
import warnings
import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from matplotlib.lines import Line2D

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

RESULTS = ROOT / "results"

BASE = RESULTS / "step32e_xray_reference"

RAMA = BASE / "ramachandran"

STRUCT = BASE / "structural_comparison"

OLD_RAMA = RESULTS / "step32b_fix_ramachandran"

OUT = BASE / "consolidated_report"

FIG = OUT / "figures"

TABLE = OUT / "tables"

for directory in [OUT, FIG, TABLE]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

DPI = 600

VERSION = "32E5_CONSOLIDATED_V1"

print("=" * 70)
print("BIOGEODIFF — CONSOLIDATED STRUCTURAL VALIDATION")
print("=" * 70)

assert ROOT.exists()

# ============================================================
# 2. PUBLICATION STYLE
# ============================================================

plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 10,

    "axes.labelsize": 11,

    "axes.titlesize": 12,

    "axes.titleweight": "bold",

    "axes.linewidth": 0.8,

    "xtick.labelsize": 9,

    "ytick.labelsize": 9,

    "legend.fontsize": 9,

    "legend.frameon": False,

    "axes.spines.top": False,

    "axes.spines.right": False,

    "figure.dpi": 150,

    "savefig.dpi": DPI,

    "savefig.bbox": "tight",

    "pdf.fonttype": 42,

    "ps.fonttype": 42,

    "svg.fonttype": "none"
})

COLORS = {

    "raw": "#C44E52",

    "refined": "#DD8452",

    "generated": "#8172B3",

    "natural": "#4C72B0",

    "alphafold": "#2878B5",

    "esmfold": "#E18727",

    "xray": "#32936F",

    "favored": "#32936F",

    "allowed": "#E6B655",

    "outlier": "#C44E52"
}

created_figures = []

source_files = set()

# ============================================================
# 3. DATA LOADING UTILITIES
# ============================================================

def read_csv(path):

    path = Path(path)

    assert path.exists(), f"Missing file: {path}"

    source_files.add(str(path))

    data = pd.read_csv(path)

    assert not data.empty, f"Empty file: {path}"

    return data


def read_json(path):

    path = Path(path)

    assert path.exists(), f"Missing file: {path}"

    source_files.add(str(path))

    return json.loads(
        path.read_text()
    )


def save_table(data, name):

    path = TABLE / f"{name}.csv"

    data.to_csv(
        path,
        index=False
    )

    return path


def save_figure(fig, name):

    paths = []

    for extension in ["png", "pdf", "svg"]:

        path = FIG / f"{name}.{extension}"

        fig.savefig(

            path,

            dpi=DPI,

            facecolor="white",

            bbox_inches="tight"
        )

        paths.append(str(path))

    created_figures.append({

        "Figure": name,

        "PNG": paths[0],

        "PDF": paths[1],

        "SVG": paths[2]
    })

    plt.show()

    plt.close(fig)

    print("Saved:", name)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as handle:

        for block in iter(

            lambda: handle.read(1024 * 1024),

            b""
        ):

            h.update(block)

    return h.hexdigest()


def style_axis(ax):

    ax.grid(

        axis="y",

        alpha=0.18,

        linewidth=0.6
    )

    ax.set_axisbelow(True)


def panel_label(ax, label):

    ax.text(

        -0.12,

        1.06,

        label,

        transform=ax.transAxes,

        fontsize=14,

        fontweight="bold",

        va="top"
    )


# ============================================================
# 4. VERIFY PREVIOUS STEP COMPLETION
# ============================================================

status_e2 = read_json(

    BASE / "STEP32E2_STATUS.json"
)

status_e3 = read_json(

    RAMA / "STEP32E3_STATUS.json"
)

status_e4 = read_json(

    STRUCT / "STEP32E4_STATUS.json"
)

assert status_e2["processing_completed"]

assert status_e3["completed"]

assert status_e3["matched_classification_completed"]

assert status_e4["completed"]

assert status_e3["successful_structures"] == 36

assert status_e4["successful_comparisons"] == 24

print("Step 32E.2: PASSED")

print("Step 32E.3: PASSED")

print("Step 32E.4: PASSED")

# ============================================================
# 5. LOAD ACTUAL MEASURED RESULTS
# ============================================================

refs = read_csv(

    BASE / "verified_xray_references.csv"
)

rama_summary = read_csv(

    RAMA / "summary.csv"
)

rama_protein = read_csv(

    RAMA / "per_protein.csv"
)

rama_matched = read_csv(

    RAMA / "matched_residues.csv"
)

rama_matched_summary = read_csv(

    RAMA / "matched_classification_summary.csv"
)

struct_summary = read_csv(

    STRUCT / "summary.csv"
)

struct_protein = read_csv(

    STRUCT / "per_protein.csv"
)

struct_residue = read_csv(

    STRUCT / "per_residue_deviations.csv"
)

paired = read_csv(

    STRUCT / "paired_comparison.csv"
)

paired_stats = read_json(

    STRUCT / "paired_statistics.json"
)

assert len(refs) == 12

assert len(rama_protein) == 36

assert len(struct_protein) == 24

assert len(paired) == 12

assert len(rama_matched) == status_e3["matched_positions"]

assert len(struct_residue) == (

    status_e4["total_residue_comparisons"]
)

assert set(paired.Accession) == set(refs.Accession)

print("\nActual data loaded successfully.")

print("Experimental proteins:", len(refs))

print("Matched Ramachandran residues:", len(rama_matched))

print("Structural comparisons:", len(struct_protein))

print("Residue comparisons:", len(struct_residue))

# ============================================================
# 6. LOAD PREVIOUS RAMACHANDRAN RESULTS
#
# Detect actual summary columns rather than assume values.
# ============================================================

def find_column(data, candidates):

    normalized = {

        str(column).lower().replace(" ", "_"):
            column

        for column in data.columns
    }

    for candidate in candidates:

        key = candidate.lower().replace(" ", "_")

        if key in normalized:

            return normalized[key]

    raise KeyError(

        f"Required columns {candidates} not found. "
        f"Available: {list(data.columns)}"
    )


def normalize_group(value):

    value = str(value).lower().strip()

    value = value.replace("-", "_").replace(" ", "_")

    aliases = {

        "raw": "raw_generated",

        "generated_raw": "raw_generated",

        "raw_generated": "raw_generated",

        "biogeodiff_raw": "raw_generated",

        "refined": "refined_generated",

        "generated_refined": "refined_generated",

        "refined_generated": "refined_generated",

        "biogeodiff_refined": "refined_generated",

        "refolded_generated": "refolded_generated",

        "esmfold_generated": "refolded_generated",

        "refolded_natural": "refolded_natural",

        "esmfold_natural": "refolded_natural",

        "natural_refolded": "refolded_natural"
    }

    return aliases.get(value, value)


def normalize_rama_summary(data):

    group_col = find_column(

        data,

        ["Group", "Structural_group"]
    )

    protein_col = find_column(

        data,

        ["Proteins", "Structures", "N", "n_proteins"]
    )

    favored_col = find_column(

        data,

        [

            "Pooled_favored_pct",

            "Pooled_favored_percent",

            "Favored_pooled_pct",

            "Favored_pct_pooled",

            "Favored_pct"
        ]
    )

    allowed_col = find_column(

        data,

        [

            "Pooled_allowed_pct",

            "Pooled_allowed_percent",

            "Allowed_pooled_pct",

            "Allowed_pct_pooled",

            "Allowed_pct"
        ]
    )

    outlier_col = find_column(

        data,

        [

            "Pooled_outlier_pct",

            "Pooled_outliers_pct",

            "Pooled_outlier_percent",

            "Pooled_outliers_percent",

            "Outlier_pooled_pct",

            "Outlier_pct_pooled",

            "Outlier_pct",

            "Outliers_pct"
        ]
    )

    output = pd.DataFrame({

        "Group": data[group_col].map(normalize_group),

        "Proteins": data[protein_col].astype(int),

        "Favored_pct": data[favored_col].astype(float),

        "Allowed_pct": data[allowed_col].astype(float),

        "Outlier_pct": data[outlier_col].astype(float)
    })

    assert np.allclose(

        output.Favored_pct

        + output.Allowed_pct

        + output.Outlier_pct,

        100,

        atol=0.1
    )

    return output


required_old_groups = {

    "raw_generated",

    "refined_generated",

    "refolded_generated",

    "refolded_natural"
}

old_summary = None

summary_candidates = sorted(

    OLD_RAMA.glob("*summary*.csv")
)

loading_errors = []

for path in summary_candidates:

    try:

        candidate = normalize_rama_summary(

            read_csv(path)
        )

        if required_old_groups.issubset(

            set(candidate.Group)
        ):

            old_summary = candidate.loc[

                candidate.Group.isin(required_old_groups)

            ].copy()

            assert old_summary.Group.is_unique

            print("\nPrevious Ramachandran summary:", path)

            break

    except Exception as error:

        loading_errors.append({

            "File": str(path),

            "Error": repr(error)
        })

# Fallback: calculate pooled statistics directly
# from measured per-protein counts.

if old_summary is None:

    for path in sorted(OLD_RAMA.glob("*.csv")):

        try:

            candidate = read_csv(path)

            group_col = find_column(

                candidate,

                ["Group", "Structural_group"]
            )

            candidate["Group"] = (

                candidate[group_col].map(normalize_group)
            )

            if not required_old_groups.issubset(

                set(candidate.Group)
            ):

                continue

            fav_col = find_column(

                candidate,

                ["Favored", "N_favored", "Favored_count"]
            )

            allow_col = find_column(

                candidate,

                ["Allowed", "N_allowed", "Allowed_count"]
            )

            out_col = find_column(

                candidate,

                [

                    "Outliers",

                    "Outlier",

                    "N_outliers",

                    "Outlier_count"
                ]
            )

            rows = []

            for group, data in candidate.groupby("Group"):

                if group not in required_old_groups:

                    continue

                favored = data[fav_col].sum()

                allowed = data[allow_col].sum()

                outliers = data[out_col].sum()

                total = favored + allowed + outliers

                assert total > 0

                rows.append({

                    "Group": group,

                    "Proteins": len(data),

                    "Favored_pct": 100 * favored / total,

                    "Allowed_pct": 100 * allowed / total,

                    "Outlier_pct": 100 * outliers / total
                })

            old_summary = pd.DataFrame(rows)

            if required_old_groups.issubset(

                set(old_summary.Group)
            ):

                print(

                    "Previous results calculated from counts:",

                    path
                )

                break

            old_summary = None

        except Exception as error:

            loading_errors.append({

                "File": str(path),

                "Error": repr(error)
            })

pd.DataFrame(

    loading_errors,

    columns=["File", "Error"]

).to_csv(

    OUT / "source_loading_audit.csv",

    index=False
)

assert old_summary is not None, (

    "Could not locate the previous four-group "
    "Ramachandran results. Inspect source_loading_audit.csv. "
    "No substitute measurements were used."
)

# ============================================================
# 7. CONSOLIDATE SEVEN STRUCTURAL GROUPS
# ============================================================

new_summary = normalize_rama_summary(

    rama_summary
)

consolidated = pd.concat(

    [old_summary, new_summary],

    ignore_index=True
)

group_order = [

    "raw_generated",

    "refined_generated",

    "refolded_generated",

    "refolded_natural",

    "matched_esmfold",

    "matched_alphafold",

    "experimental_xray"
]

labels = {

    "raw_generated": "BioGeoDiff raw",

    "refined_generated": "BioGeoDiff refined",

    "refolded_generated": "ESMFold generated",

    "refolded_natural": "ESMFold natural",

    "matched_esmfold": "Matched ESMFold",

    "matched_alphafold": "Matched AlphaFold",

    "experimental_xray": "Experimental X-ray"
}

consolidated = (

    consolidated.set_index("Group")

    .loc[group_order]

    .reset_index()
)

consolidated["Structural_group"] = (

    consolidated.Group.map(labels)
)

assert len(consolidated) == 7

assert np.allclose(

    consolidated.Favored_pct

    + consolidated.Allowed_pct

    + consolidated.Outlier_pct,

    100,

    atol=0.1
)

save_table(

    consolidated,

    "Table_01_consolidated_ramachandran"
)

save_table(

    rama_matched_summary,

    "Table_02_matched_ramachandran"
)

save_table(

    struct_summary,

    "Table_03_experimental_structural_comparison"
)

save_table(

    paired,

    "Table_04_paired_protein_comparison"
)

save_table(

    refs,

    "Table_05_verified_experimental_references"
)

stat_rows = []

for metric, values in paired_stats.items():

    stat_rows.append({

        "Metric": metric,

        **values
    })

stat_table = pd.DataFrame(stat_rows)

save_table(

    stat_table,

    "Table_06_paired_statistics"
)

print("\nCONSOLIDATED RAMACHANDRAN RESULTS")

print(

    consolidated.round(4).to_string(index=False)
)

# ============================================================
# 8. FIGURE A — MATCHED RAMACHANDRAN PLOTS
#
# Actual CCTBX phi and psi angles.
# No fabricated favored-region contours.
# ============================================================

rama_groups = [

    ("experimental_xray", "Experimental X-ray"),

    ("matched_alphafold", "AlphaFold"),

    ("matched_esmfold", "ESMFold")
]

fig, axes = plt.subplots(

    1, 3,

    figsize=(12.5, 4.3),

    sharex=True,

    sharey=True
)

for ax, (group, title) in zip(

    axes, rama_groups
):

    phi = rama_matched[group + "_phi"].to_numpy()

    psi = rama_matched[group + "_psi"].to_numpy()

    classification = (

        rama_matched[group + "_classification"]

        .astype(str)

        .str.strip()

        .str.lower()
    )

    assert np.isfinite(phi).all()

    assert np.isfinite(psi).all()

    assert classification.isin(

        ["favored", "allowed", "outlier"]

    ).all()

    for category in [

        "favored", "allowed", "outlier"
    ]:

        mask = classification == category

        ax.scatter(

            phi[mask],

            psi[mask],

            s=8 if category == "favored" else 15,

            alpha=0.40 if category == "favored" else 0.85,

            color=COLORS[category],

            linewidths=0,

            rasterized=True
        )

    ax.set_xlim(-180, 180)

    ax.set_ylim(-180, 180)

    ax.set_xticks([-180, -90, 0, 90, 180])

    ax.set_yticks([-180, -90, 0, 90, 180])

    ax.axhline(0, color="0.7", linewidth=0.5)

    ax.axvline(0, color="0.7", linewidth=0.5)

    ax.set_aspect("equal")

    ax.set_xlabel("Phi (degrees)")

    favored_pct = 100 * (

        classification == "favored"

    ).mean()

    ax.set_title(

        f"{title}\nFavored: {favored_pct:.2f}%"
    )

axes[0].set_ylabel("Psi (degrees)")

legend = [

    Line2D(

        [0], [0],

        marker="o",

        color="none",

        markerfacecolor=COLORS[category],

        markeredgecolor="none",

        label=category.capitalize(),

        markersize=7
    )

    for category in [

        "favored", "allowed", "outlier"
    ]
]

fig.legend(

    handles=legend,

    loc="lower center",

    ncol=3,

    bbox_to_anchor=(0.5, -0.01)
)

fig.suptitle(

    f"Matched Ramachandran analysis "
    f"({len(rama_matched):,} residue positions)",

    fontsize=13,

    fontweight="bold"
)

fig.tight_layout(rect=[0, 0.08, 1, 0.94])

save_figure(

    fig,

    "Figure_A_matched_ramachandran"
)

# ============================================================
# 9. FIGURE B — SEVEN-GROUP RAMACHANDRAN COMPARISON
# ============================================================

fig, ax = plt.subplots(

    figsize=(10, 5.5)
)

y = np.arange(len(consolidated))

left = np.zeros(len(consolidated))

for column, category in [

    ("Favored_pct", "favored"),

    ("Allowed_pct", "allowed"),

    ("Outlier_pct", "outlier")
]:

    values = consolidated[column].to_numpy()

    ax.barh(

        y,

        values,

        left=left,

        color=COLORS[category],

        height=0.65,

        label=category.capitalize(),

        edgecolor="white",

        linewidth=0.6
    )

    for i, value in enumerate(values):

        if value >= 8:

            ax.text(

                left[i] + value / 2,

                y[i],

                f"{value:.1f}%",

                ha="center",

                va="center",

                color="white" if category != "allowed"

                else "black",

                fontsize=9
            )

    left += values

ax.set_yticks(

    y,

    [

        f"{row.Structural_group} (n={row.Proteins})"

        for row in consolidated.itertuples()
    ]
)

ax.invert_yaxis()

ax.set_xlim(0, 100)

ax.set_xlabel("Pooled Ramachandran classification (%)")

ax.set_title("Stereochemical quality across structural groups")

ax.legend(

    ncol=3,

    loc="upper center",

    bbox_to_anchor=(0.5, -0.13)
)

fig.tight_layout()

save_figure(

    fig,

    "Figure_B_consolidated_ramachandran"
)

# ============================================================
# 10. FIGURE C — PAIRED EXPERIMENTAL RMSD
# ============================================================

fig, axes = plt.subplots(

    1, 2,

    figsize=(11, 4.8),

    gridspec_kw={"width_ratios": [1, 1.5]}
)

ax = axes[0]

for row in paired.itertuples():

    ax.plot(

        [0, 1],

        [

            row.AlphaFold_RMSD_A,

            row.ESMFold_RMSD_A
        ],

        color="0.65",

        alpha=0.75,

        linewidth=0.9,

        zorder=1
    )

ax.scatter(

    np.zeros(len(paired)),

    paired.AlphaFold_RMSD_A,

    color=COLORS["alphafold"],

    s=38,

    zorder=3
)

ax.scatter(

    np.ones(len(paired)),

    paired.ESMFold_RMSD_A,

    color=COLORS["esmfold"],

    s=38,

    zorder=3
)

ax.set_xticks([0, 1], ["AlphaFold", "ESMFold"])

ax.set_ylabel("Cα RMSD against X-ray (Å)")

ax.set_title("Paired structural accuracy")

style_axis(ax)

panel_label(ax, "A")

ax = axes[1]

ordered = paired.sort_values(

    "RMSD_difference_AF_minus_ESM"
)

x = np.arange(len(ordered))

ax.barh(

    x,

    ordered.RMSD_difference_AF_minus_ESM,

    color=[

        COLORS["alphafold"] if value < 0

        else COLORS["esmfold"]

        for value in ordered.RMSD_difference_AF_minus_ESM
    ]
)

ax.set_yticks(x, ordered.Accession)

ax.axvline(0, color="black", linewidth=0.8)

ax.set_xlabel("RMSD difference: AF − ESM (Å)")

ax.set_title("Protein-specific differences")

panel_label(ax, "B")

fig.tight_layout()

save_figure(

    fig,

    "Figure_C_experimental_RMSD"
)

# ============================================================
# 11. FIGURE D — FIXED-SUPERPOSITION TM-SCORE
# ============================================================

fig, ax = plt.subplots(

    figsize=(6.2, 4.8)
)

for row in paired.itertuples():

    ax.plot(

        [0, 1],

        [

            row.AlphaFold_fixed_TM,

            row.ESMFold_fixed_TM
        ],

        color="0.65",

        linewidth=1,

        alpha=0.8
    )

ax.scatter(

    np.zeros(len(paired)),

    paired.AlphaFold_fixed_TM,

    color=COLORS["alphafold"],

    s=45,

    zorder=3
)

ax.scatter(

    np.ones(len(paired)),

    paired.ESMFold_fixed_TM,

    color=COLORS["esmfold"],

    s=45,

    zorder=3
)

ax.set_xticks([0, 1], ["AlphaFold", "ESMFold"])

ax.set_xlim(-0.4, 1.4)

ax.set_ylim(0, 1.04)

ax.set_ylabel("Fixed-superposition TM-score")

ax.set_title("Experimental structural similarity")

style_axis(ax)

fig.tight_layout()

save_figure(

    fig,

    "Figure_D_experimental_fixed_TM"
)

# ============================================================
# 12. FIGURE E — FIXED GDT-TS AND GDT-HA
# ============================================================

fig, axes = plt.subplots(

    1, 2,

    figsize=(9.5, 4.6),

    sharey=True
)

gdt_metrics = [

    (

        "Fixed_GDT_TS_matched_pct",

        "Fixed GDT-TS"
    ),

    (

        "Fixed_GDT_HA_matched_pct",

        "Fixed GDT-HA"
    )
]

af_data = struct_protein.loc[

    struct_protein.Group == "AlphaFold_vs_Xray"

].set_index("Accession")

esm_data = struct_protein.loc[

    struct_protein.Group == "ESMFold_vs_Xray"

].set_index("Accession")

accessions = sorted(

    set(af_data.index) & set(esm_data.index)
)

for ax, (column, title) in zip(

    axes, gdt_metrics
):

    a = af_data.loc[accessions, column].to_numpy()

    e = esm_data.loc[accessions, column].to_numpy()

    for av, ev in zip(a, e):

        ax.plot(

            [0, 1],

            [av, ev],

            color="0.7",

            linewidth=0.8
        )

    ax.scatter(

        np.zeros(len(a)),

        a,

        color=COLORS["alphafold"],

        s=35,

        zorder=3
    )

    ax.scatter(

        np.ones(len(e)),

        e,

        color=COLORS["esmfold"],

        s=35,

        zorder=3
    )

    ax.set_xticks([0, 1], ["AlphaFold", "ESMFold"])

    ax.set_xlim(-0.35, 1.35)

    ax.set_ylim(0, 104)

    ax.set_title(title)

    style_axis(ax)

axes[0].set_ylabel("Fixed-superposition score (%)")

panel_label(axes[0], "A")

panel_label(axes[1], "B")

fig.tight_layout()

save_figure(

    fig,

    "Figure_E_experimental_fixed_GDT"
)

# ============================================================
# 13. FIGURE F — RESIDUE-LEVEL DEVIATION DISTRIBUTIONS
#
# Empirical cumulative distributions use actual observations.
# ============================================================

fig, axes = plt.subplots(

    1, 2,

    figsize=(11, 4.6)
)

for group, title, color in [

    (

        "AlphaFold_vs_Xray",

        "AlphaFold",

        COLORS["alphafold"]
    ),

    (

        "ESMFold_vs_Xray",

        "ESMFold",

        COLORS["esmfold"]
    )
]:

    values = np.sort(

        struct_residue.loc[

            struct_residue.Group == group,

            "CA_deviation_A"
        ].to_numpy()
    )

    assert np.isfinite(values).all()

    assert (values >= 0).all()

    ecdf = 100 * (

        np.arange(1, len(values) + 1)

        / len(values)
    )

    axes[0].step(

        values,

        ecdf,

        where="post",

        color=color,

        linewidth=1.8,

        label=title
    )

    thresholds = np.array(

        [0.5, 1, 2, 4, 8]
    )

    percentages = [

        100 * np.mean(values <= threshold)

        for threshold in thresholds
    ]

    axes[1].plot(

        thresholds,

        percentages,

        marker="o",

        linewidth=1.7,

        color=color,

        label=title
    )

axes[0].set_xlabel("Cα deviation (Å)")

axes[0].set_ylabel("Cumulative residues (%)")

axes[0].set_title("Empirical cumulative distribution")

axes[0].set_ylim(0, 103)

axes[1].set_xlabel("Distance threshold (Å)")

axes[1].set_ylabel("Residues within threshold (%)")

axes[1].set_title("Experimental coordinate agreement")

axes[1].set_xticks([0.5, 1, 2, 4, 8])

axes[1].set_ylim(0, 103)

for ax in axes:

    ax.legend()

    style_axis(ax)

panel_label(axes[0], "A")

panel_label(axes[1], "B")

fig.tight_layout()

save_figure(

    fig,

    "Figure_F_residue_deviation_distributions"
)

# ============================================================
# 14. FIGURE G — EXPERIMENTAL REFERENCE QUALITY
# ============================================================

fig, axes = plt.subplots(

    1, 2,

    figsize=(11, 5.3)
)

ordered = refs.sort_values("Resolution_A")

y = np.arange(len(ordered))

axes[0].barh(

    y,

    ordered.Resolution_A,

    color=COLORS["xray"],

    height=0.65
)

axes[0].set_yticks(

    y,

    [

        f"{row.Accession} ({row.PDB_ID})"

        for row in ordered.itertuples()
    ]
)

axes[0].invert_yaxis()

axes[0].set_xlabel("X-ray resolution (Å)")

axes[0].set_title("Experimental resolution")

axes[0].axvline(

    2.5,

    color="0.4",

    linestyle="--",

    linewidth=1,

    label="Selection threshold"
)

axes[0].legend()

axes[1].barh(

    y - 0.17,

    100 * ordered.Sequence_identity,

    height=0.3,

    color=COLORS["alphafold"],

    label="Sequence identity"
)

axes[1].barh(

    y + 0.17,

    100 * ordered.Resolved_reference_coverage,

    height=0.3,

    color=COLORS["xray"],

    label="Resolved coverage"
)

axes[1].set_yticks(y, ordered.Accession)

axes[1].invert_yaxis()

axes[1].set_xlim(0, 105)

axes[1].set_xlabel("Sequence verification (%)")

axes[1].set_title("Identity and resolved coverage")

axes[1].legend(

    loc="upper center",

    bbox_to_anchor=(0.5, -0.10)
)

panel_label(axes[0], "A")

panel_label(axes[1], "B")

fig.tight_layout()

save_figure(

    fig,

    "Figure_G_experimental_reference_quality"
)

# ============================================================
# 15. FIGURE H — CONSOLIDATED STRUCTURAL QUALITY
# ============================================================

fig, axes = plt.subplots(

    2, 2,

    figsize=(12, 9)
)

ax = axes[0, 0]

ax.barh(

    np.arange(len(consolidated)),

    consolidated.Favored_pct,

    color=[

        COLORS["raw"],

        COLORS["refined"],

        COLORS["generated"],

        COLORS["natural"],

        COLORS["esmfold"],

        COLORS["alphafold"],

        COLORS["xray"]
    ]
)

ax.set_yticks(

    np.arange(len(consolidated)),

    consolidated.Structural_group
)

ax.invert_yaxis()

ax.set_xlim(0, 105)

ax.set_xlabel("Favored residues (%)")

ax.set_title("Overall stereochemical quality")

panel_label(ax, "A")

ax = axes[0, 1]

matched_order = [

    "experimental_xray",

    "matched_alphafold",

    "matched_esmfold"
]

matched_plot = (

    rama_matched_summary

    .set_index("Group")

    .loc[matched_order]
)

ax.bar(

    ["X-ray", "AlphaFold", "ESMFold"],

    matched_plot.Favored_pct,

    color=[

        COLORS["xray"],

        COLORS["alphafold"],

        COLORS["esmfold"]
    ],

    width=0.65
)

ax.set_ylim(0, 105)

ax.set_ylabel("Matched favored residues (%)")

ax.set_title("Matched stereochemical comparison")

style_axis(ax)

panel_label(ax, "B")

ax = axes[1, 0]

for row in paired.itertuples():

    ax.plot(

        [0, 1],

        [

            row.AlphaFold_RMSD_A,

            row.ESMFold_RMSD_A
        ],

        color="0.7",

        linewidth=0.8
    )

ax.scatter(

    np.zeros(len(paired)),

    paired.AlphaFold_RMSD_A,

    color=COLORS["alphafold"],

    s=30
)

ax.scatter(

    np.ones(len(paired)),

    paired.ESMFold_RMSD_A,

    color=COLORS["esmfold"],

    s=30
)

ax.set_xticks([0, 1], ["AlphaFold", "ESMFold"])

ax.set_ylabel("Cα RMSD (Å)")

ax.set_title("Experimental structural accuracy")

style_axis(ax)

panel_label(ax, "C")

ax = axes[1, 1]

for row in paired.itertuples():

    ax.plot(

        [0, 1],

        [

            row.AlphaFold_fixed_TM,

            row.ESMFold_fixed_TM
        ],

        color="0.7",

        linewidth=0.8
    )

ax.scatter(

    np.zeros(len(paired)),

    paired.AlphaFold_fixed_TM,

    color=COLORS["alphafold"],

    s=30
)

ax.scatter(

    np.ones(len(paired)),

    paired.ESMFold_fixed_TM,

    color=COLORS["esmfold"],

    s=30
)

ax.set_xticks([0, 1], ["AlphaFold", "ESMFold"])

ax.set_ylim(0, 1.04)

ax.set_ylabel("Fixed-superposition TM-score")

ax.set_title("Experimental structural similarity")

style_axis(ax)

panel_label(ax, "D")

fig.suptitle(

    "BioGeoDiff structural validation",

    fontsize=15,

    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, 0.96])

save_figure(

    fig,

    "Figure_H_consolidated_structural_validation"
)

# ============================================================
# 16. CALCULATE ACTUAL CONSOLIDATED STATISTICS
# ============================================================

rama_index = consolidated.set_index("Group")

struct_index = struct_summary.set_index("Group")

af = struct_index.loc["AlphaFold_vs_Xray"]

esm = struct_index.loc["ESMFold_vs_Xray"]

xray = rama_index.loc["experimental_xray"]

raw = rama_index.loc["raw_generated"]

refined = rama_index.loc["refined_generated"]

rmsd_stats = paired_stats[

    "RMSD_difference_AF_minus_ESM"
]

rmsd_reduction_pct = 100 * (

    esm.Mean_CA_RMSD_A - af.Mean_CA_RMSD_A

) / esm.Mean_CA_RMSD_A

summary_metrics = {

    "Experimental_proteins": int(len(refs)),

    "Mean_resolution_A":

        float(refs.Resolution_A.mean()),

    "Mean_sequence_identity_pct":

        float(100 * refs.Sequence_identity.mean()),

    "Mean_resolved_coverage_pct":

        float(100 * refs.Resolved_reference_coverage.mean()),

    "Experimental_favored_pct":

        float(xray.Favored_pct),

    "Experimental_outlier_pct":

        float(xray.Outlier_pct),

    "Raw_generated_favored_pct":

        float(raw.Favored_pct),

    "Refined_generated_favored_pct":

        float(refined.Favored_pct),

    "Raw_generated_outlier_pct":

        float(raw.Outlier_pct),

    "Refined_generated_outlier_pct":

        float(refined.Outlier_pct),

    "Experimental_minus_raw_favored_pp":

        float(xray.Favored_pct - raw.Favored_pct),

    "Refinement_favored_change_pp":

        float(refined.Favored_pct - raw.Favored_pct),

    "Refinement_outlier_change_pp":

        float(refined.Outlier_pct - raw.Outlier_pct),

    "Matched_ramachandran_positions":

        int(len(rama_matched)),

    "Matched_CA_positions_per_predictor":

        int(af.Matched_residues),

    "AlphaFold_mean_RMSD_A":

        float(af.Mean_CA_RMSD_A),

    "ESMFold_mean_RMSD_A":

        float(esm.Mean_CA_RMSD_A),

    "AlphaFold_mean_RMSD_reduction_pct":

        float(rmsd_reduction_pct),

    "AlphaFold_mean_fixed_TM":

        float(af.Mean_fixed_TM_matched),

    "ESMFold_mean_fixed_TM":

        float(esm.Mean_fixed_TM_matched),

    "RMSD_difference_Holm_p":

        float(rmsd_stats["Wilcoxon_p_Holm"]),

    "AlphaFold_lower_RMSD_proteins":

        int(

            (

                paired.RMSD_difference_AF_minus_ESM < 0

            ).sum()
        )
}

(OUT / "consolidated_statistics.json").write_text(

    json.dumps(

        summary_metrics,

        indent=2,

        allow_nan=False
    )
)

# ============================================================
# 17. IDENTIFY LARGEST STRUCTURAL DEVIATIONS
# ============================================================

largest_deviations = (

    struct_protein.sort_values(

        "CA_RMSD_A",

        ascending=False
    )

    [[

        "Accession",

        "PDB_ID",

        "Group",

        "CA_RMSD_A",

        "Matched_coverage_pct",

        "Fixed_TM_matched"
    ]]

    .reset_index(drop=True)
)

save_table(

    largest_deviations,

    "Table_07_structural_failure_analysis"
)

print("\nLARGEST STRUCTURAL DEVIATIONS")

print(

    largest_deviations.head(6)

    .round(4)

    .to_string(index=False)
)

# ============================================================
# 18. GENERATE MANUSCRIPT FIGURE CAPTIONS
# ============================================================

captions = {

    "Figure_A_matched_ramachandran":

        f"Ramachandran distributions for experimental X-ray, "
        f"AlphaFold and ESMFold structures across "
        f"{len(rama_matched):,} matched residue positions. "
        f"Points are colored according to actual CCTBX "
        f"Ramalyze classifications. Ambiguous duplicate "
        f"conformation records were excluded from the "
        f"matched comparison.",

    "Figure_B_consolidated_ramachandran":

        "Pooled favored, allowed and outlier proportions "
        "across seven structural groups. Group sizes and "
        "residue coverage differ; the comparison is "
        "descriptive rather than fully matched.",

    "Figure_C_experimental_RMSD":

        "Paired sequence-matched C-alpha RMSD comparisons "
        "against experimental X-ray structures. Connecting "
        "lines represent the same protein. Protein-specific "
        "differences are calculated as AlphaFold minus ESMFold.",

    "Figure_D_experimental_fixed_TM":

        "Fixed-correspondence TM-scores calculated after "
        "Kabsch superposition of predicted and experimental "
        "coordinates. These scores are not independently "
        "optimized TM-align scores.",

    "Figure_E_experimental_fixed_GDT":

        "Fixed-superposition GDT-TS and GDT-HA scores for "
        "AlphaFold and ESMFold predictions. Both predictors "
        "were evaluated using identical mapped residues. "
        "Scores were not independently optimized using LGA.",

    "Figure_F_residue_deviation_distributions":

        "Empirical distributions of C-alpha deviations "
        "from experimental coordinates after protein-level "
        "Kabsch alignment. Residue-level observations are "
        "descriptive and are not treated as independent "
        "proteins in statistical inference.",

    "Figure_G_experimental_reference_quality":

        "Experimental resolution, sequence identity and "
        "resolved sequence coverage of the verified X-ray "
        "reference subset.",

    "Figure_H_consolidated_structural_validation":

        "Consolidated structural validation showing overall "
        "Ramachandran favored proportions, matched "
        "stereochemical quality, experimental RMSD and "
        "fixed-superposition TM-score. Experimental comparisons "
        "concern selected natural proteins and do not directly "
        "validate generated BioGeoDiff structures."
}

caption_text = "# Figure captions\n\n"

for name, caption in captions.items():

    caption_text += (

        f"## {name}\n\n{caption}\n\n"
    )

(OUT / "figure_captions.md").write_text(

    caption_text,

    encoding="utf-8"
)

# ============================================================
# 19. GENERATE CONSOLIDATED SCIENTIFIC REPORT
# ============================================================

m = summary_metrics

report = f"""
# BioGeoDiff — Consolidated structural validation

## 1. Experimental reference dataset

The experimental reference subset comprised
{m['Experimental_proteins']} verified X-ray structures.

Mean experimental resolution was
{m['Mean_resolution_A']:.3f} Å.

Mean sequence identity and resolved sequence coverage
were {m['Mean_sequence_identity_pct']:.2f}% and
{m['Mean_resolved_coverage_pct']:.2f}%, respectively.

## 2. Independent stereochemical validation

Experimental X-ray structures exhibited
{m['Experimental_favored_pct']:.2f}% favored
and {m['Experimental_outlier_pct']:.3f}% outlier
Ramachandran conformations.

The matched stereochemical comparison included
{m['Matched_ramachandran_positions']:,}
corresponding residue positions.

BioGeoDiff raw structures exhibited
{m['Raw_generated_favored_pct']:.2f}% favored
conformations, whereas refined structures exhibited
{m['Refined_generated_favored_pct']:.2f}%.

The experimental-minus-raw favored difference was
{m['Experimental_minus_raw_favored_pp']:.2f}
percentage points.

Refinement changed the favored proportion by
{m['Refinement_favored_change_pp']:+.2f}
percentage points and the outlier proportion by
{m['Refinement_outlier_change_pp']:+.2f}
percentage points.

These results must be considered alongside the
different evaluated-residue coverage of the raw
and refined structures.

## 3. Experimental structural accuracy

Both prediction models were evaluated across
{m['Matched_CA_positions_per_predictor']:,}
identical mapped C-alpha residue positions.

AlphaFold achieved a mean RMSD of
{af.Mean_CA_RMSD_A:.3f} ± {af.SD_CA_RMSD_A:.3f} Å.

ESMFold achieved a mean RMSD of
{esm.Mean_CA_RMSD_A:.3f} ± {esm.SD_CA_RMSD_A:.3f} Å.

The corresponding fixed-superposition TM-scores
were {af.Mean_fixed_TM_matched:.4f} and
{esm.Mean_fixed_TM_matched:.4f}, respectively.

AlphaFold exhibited lower RMSD in
{m['AlphaFold_lower_RMSD_proteins']}
of {len(paired)} proteins.

## 4. Paired statistical analysis

The mean paired RMSD difference
(AlphaFold minus ESMFold) was
{rmsd_stats['Mean_difference']:.3f} Å.

The protein-level bootstrap 95% confidence interval
was {rmsd_stats['Bootstrap_95CI_lower']:.3f}
to {rmsd_stats['Bootstrap_95CI_upper']:.3f} Å.

The Holm-adjusted Wilcoxon p-value was
{rmsd_stats['Wilcoxon_p_Holm']:.6g}.

These statistical comparisons are exploratory and
conditional on the selected experimental subset.

## 5. Limitations

- The experimental subset contains only selected
  natural proteins.
- Potential predictor training-set overlap has
  not been excluded.
- Experimental comparisons do not directly
  validate generated BioGeoDiff structures.
- Ramachandran analysis evaluates local
  stereochemistry, not overall biological function.
- Raw and refined structures have different
  Ramachandran evaluation coverage.
- Fixed-superposition TM-score and GDT metrics
  are not independently optimized TM-align or
  LGA scores.
- Low generated-structure stereochemical quality
  remains a substantive limitation.
- No experimental evidence of generated protein
  function, stability or biological activity
  is established by this analysis.

## 6. Conclusion

The experimental comparison supports the use of
AlphaFold-derived structural references within the
selected natural-protein subset. However, the
generated structures remain substantially below
the experimental stereochemical reference quality.

The findings support transparent reporting of
BioGeoDiff's current capabilities and limitations,
rather than claims of experimentally validated
de novo protein generation.
"""

(OUT / "consolidated_structural_report.md").write_text(

    report.strip(),

    encoding="utf-8"
)

# ============================================================
# 20. GENERATE STANDALONE HTML REPORT
# ============================================================

html_parts = [

    """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>BioGeoDiff Structural Validation</title>
<style>
body {
    font-family: Arial, sans-serif;
    max-width: 1100px;
    margin: 40px auto;
    padding: 20px;
    color: #222;
    line-height: 1.6;
}
h1, h2, h3 {
    color: #18364A;
}
table {
    border-collapse: collapse;
    width: 100%;
    font-size: 12px;
    margin-bottom: 30px;
}
th, td {
    border-bottom: 1px solid #ddd;
    padding: 8px;
    text-align: left;
}
th {
    background: #edf2f5;
}
img {
    max-width: 100%;
    height: auto;
}
figure {
    margin: 35px 0;
}
figcaption {
    font-size: 13px;
    color: #444;
}
</style>
</head>
<body>
<h1>BioGeoDiff</h1>
<h2>Consolidated structural validation report</h2>
"""
]

for paragraph in report.strip().split("\n\n"):

    paragraph = paragraph.strip()

    if paragraph.startswith("## "):

        html_parts.append(

            "<h2>"

            + html.escape(paragraph[3:])

            + "</h2>"
        )

    elif paragraph.startswith("# "):

        continue

    else:

        html_parts.append(

            "<p style='white-space:pre-line'>"

            + html.escape(paragraph)

            + "</p>"
        )

html_parts.append(

    "<h2>Consolidated Ramachandran results</h2>"
)

html_parts.append(

    consolidated[

        [

            "Structural_group",

            "Proteins",

            "Favored_pct",

            "Allowed_pct",

            "Outlier_pct"
        ]

    ].round(4).to_html(index=False)
)

html_parts.append(

    "<h2>Experimental structural comparison</h2>"
)

html_parts.append(

    struct_summary.round(4).to_html(index=False)
)

html_parts.append(

    "<h2>Matched Ramachandran comparison</h2>"
)

html_parts.append(

    rama_matched_summary.round(4).to_html(index=False)
)

html_parts.append(

    "<h2>Publication figures</h2>"
)

for name, caption in captions.items():

    html_parts.append(

        "<figure>"

        f"<img src='figures/{name}.png' "

        f"alt='{html.escape(name)}'>"

        f"<figcaption>{html.escape(caption)}</figcaption>"

        "</figure>"
    )

html_parts.append("</body></html>")

(OUT / "consolidated_structural_report.html").write_text(

    "\n".join(html_parts),

    encoding="utf-8"
)

# ============================================================
# 21. SOURCE PROVENANCE
# ============================================================

provenance = []

for path in sorted(source_files):

    p = Path(path)

    provenance.append({

        "Source_file": str(p),

        "SHA256": sha256(p),

        "Size_bytes": p.stat().st_size
    })

save_table(

    pd.DataFrame(provenance),

    "source_provenance"
)

pd.DataFrame(created_figures).to_csv(

    OUT / "figure_manifest.csv",

    index=False
)

# ============================================================
# 22. FINAL QUALITY CONTROL
# ============================================================

assert len(created_figures) == 8

assert len(consolidated) == 7

assert len(paired) == 12

assert len(struct_protein) == 24

assert len(rama_protein) == 36

for figure in created_figures:

    for extension in ["PNG", "PDF", "SVG"]:

        path = Path(figure[extension])

        assert path.exists()

        assert path.stat().st_size > 0

figure_count = len(created_figures)

figure_file_count = figure_count * 3

status = {

    "step": "32E.5",

    "version": VERSION,

    "completed": True,

    "experimental_reference_proteins":

        int(len(refs)),

    "structural_groups": int(len(consolidated)),

    "experimental_ramachandran_structures":

        int(len(rama_protein)),

    "experimental_structural_comparisons":

        int(len(struct_protein)),

    "matched_ramachandran_positions":

        int(len(rama_matched)),

    "residue_level_structural_comparisons":

        int(len(struct_residue)),

    "publication_figures": figure_count,

    "figure_files": figure_file_count,

    "figure_resolution_DPI": DPI,

    "figure_formats": ["PNG", "PDF", "SVG"],

    "consolidated_report_completed": True,

    "figure_captions_completed": True,

    "source_provenance_completed": True,

    "actual_measured_results_used": True,

    "hardcoded_evaluation_results_used": False,

    "synthetic_structures_used": False,

    "standard_TMalign_scores_claimed": False,

    "standard_LGA_scores_claimed": False,

    "experimental_validation_of_generated_proteins":

        False,

    "publication_ready": False,

    "output_directory": str(OUT)
}

(OUT / "STEP32E5_STATUS.json").write_text(

    json.dumps(

        status,

        indent=2
    )
)

print("\n" + "=" * 70)
print("CONSOLIDATED STRUCTURAL STATISTICS")
print("=" * 70)

print(

    json.dumps(

        summary_metrics,

        indent=2
    )
)

print("\n" + "=" * 70)
print("STEP 32E.5 — FINAL STATUS")
print("=" * 70)

print(

    json.dumps(

        status,

        indent=2
    )
)

print("\nFigures:", FIG)

print("Tables:", TABLE)

print("Report:", OUT / "consolidated_structural_report.html")

print("\nSTEP 32E.5 SUCCESSFULLY COMPLETED")