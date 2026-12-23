# ============================================================
# BIOGEODIFF — BIOLOGICAL FEATURE SPACE ANALYSIS
# PCA + t-SNE + UMAP + Physicochemical Statistics
# ============================================================

import sys
import subprocess
import importlib.util

packages = {
    "umap": "umap-learn",
    "Bio": "biopython",
    "seaborn": "seaborn",
    "statsmodels": "statsmodels"
}

for module, package in packages.items():
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([
            sys.executable, "-m", "pip",
            "install", "-q", package
        ])

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from Bio.SeqUtils.ProtParam import ProteinAnalysis
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

import umap

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

R = ROOT / "results"

OUT = R / "BIOLOGICAL_FEATURE_SPACE"

FIG = OUT / "figures"
TAB = OUT / "tables"

FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

SEED = 42

np.random.seed(SEED)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

PALETTE = {
    "Generated": "#4477AA",
    "Natural": "#228833"
}

def save_figure(fig, name):

    fig.tight_layout()

    for ext in ["png", "pdf", "svg"]:

        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.show()
    plt.close(fig)

    print("Saved:", name)

# ============================================================
# 2. LOAD ACTUAL GENERATED AND NATURAL PROTEINS
# ============================================================

GEN = (
    R / "step30_integrated"
    / "c8224ff512f0740d346b"
)

generated = pd.read_csv(
    GEN / "generated.csv"
)

controls = pd.read_csv(
    GEN / "controls.csv"
)

train = pd.read_parquet(
    ROOT / "dataset/final/biogeodiff_v2"
    / "generative_train.parquet"
)

assert {"ID", "Sequence"}.issubset(
    generated.columns
)

assert "ID" in controls.columns

assert {"Entry", "Sequence"}.issubset(
    train.columns
)

lookup = (
    train[["Entry", "Sequence"]]
    .drop_duplicates("Entry")
    .set_index("Entry")["Sequence"]
)

generated = generated[
    ["ID", "Sequence"]
].copy()

generated["Group"] = "Generated"

natural = controls[["ID"]].copy()

natural["Sequence"] = natural.ID.map(lookup)

natural["Group"] = "Natural"

assert natural.Sequence.notna().all(), (
    "Some natural control sequences could not be recovered."
)

data = pd.concat(
    [generated, natural],
    ignore_index=True
)

data["Sequence"] = (
    data.Sequence.astype(str)
    .str.strip()
    .str.upper()
)

AA = "ACDEFGHIKLMNPQRSTVWY"

assert data.Sequence.map(
    lambda s: len(s) > 0 and set(s).issubset(AA)
).all()

assert len(generated) == 100
assert len(natural) == 100

print("\nBIOLOGICAL DATASET")
print(data.Group.value_counts())

# ============================================================
# 3. BIOLOGICAL AND PHYSICOCHEMICAL FEATURES
# ============================================================

rows = []

for row in data.itertuples(index=False):

    seq = row.Sequence
    length = len(seq)

    analysis = ProteinAnalysis(seq)

    composition = {
        aa: seq.count(aa) / length
        for aa in AA
    }

    fractions = np.array(
        list(composition.values())
    )

    positive = fractions[fractions > 0]

    entropy = -np.sum(
        positive * np.log2(positive)
    )

    features = {
        "ID": row.ID,
        "Group": row.Group,
        "Length": length,
        "Molecular_weight_Da":
            analysis.molecular_weight(),
        "Isoelectric_point":
            analysis.isoelectric_point(),
        "GRAVY":
            analysis.gravy(),
        "Aromaticity":
            analysis.aromaticity(),
        "Instability_index":
            analysis.instability_index(),
        "Charge_at_pH7":
            analysis.charge_at_pH(7.0),
        "Sequence_entropy":
            float(entropy),
        "Hydrophobic_fraction":
            sum(composition[a] for a in "AVILMFWY"),
        "Polar_fraction":
            sum(composition[a] for a in "STNQ"),
        "Acidic_fraction":
            sum(composition[a] for a in "DE"),
        "Basic_fraction":
            sum(composition[a] for a in "KRH"),
        "Cysteine_fraction":
            composition["C"],
        "Proline_fraction":
            composition["P"],
        "Glycine_fraction":
            composition["G"]
    }

    features.update({
        f"AA_{aa}": composition[aa]
        for aa in AA
    })

    rows.append(features)

features = pd.DataFrame(rows)

features.to_csv(
    TAB / "biological_features.csv",
    index=False
)

print("\nFeature matrix:", features.shape)

# ============================================================
# 4. PREPARE EXPLORATORY FEATURE SPACE
# ============================================================

# Exclude molecular weight and length from dimensionality
# reduction to reduce direct size-driven separation.
#
# Exclude redundant amino acid group fractions because
# individual amino acid frequencies are already included.

feature_columns = [
    "Isoelectric_point",
    "GRAVY",
    "Aromaticity",
    "Instability_index",
    "Sequence_entropy"
] + [
    f"AA_{aa}" for aa in AA
]

X = features[feature_columns].to_numpy(
    dtype=np.float64
)

assert np.isfinite(X).all()

variable = X.std(axis=0) > 1e-12

feature_columns = [
    c for c, keep in zip(feature_columns, variable)
    if keep
]

X = X[:, variable]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

assert np.isfinite(X_scaled).all()

labels = features.Group.to_numpy()

# ============================================================
# 5. PRINCIPAL COMPONENT ANALYSIS
# ============================================================

pca = PCA(random_state=SEED)

X_pca = pca.fit_transform(X_scaled)

variance = pca.explained_variance_ratio_

pca_coordinates = features[
    ["ID", "Group"]
].copy()

pca_coordinates["PC1"] = X_pca[:, 0]
pca_coordinates["PC2"] = X_pca[:, 1]
pca_coordinates["PC3"] = X_pca[:, 2]

pca_coordinates.to_csv(
    TAB / "pca_coordinates.csv",
    index=False
)

loadings = pd.DataFrame(
    pca.components_.T,
    index=feature_columns,
    columns=[
        f"PC{i+1}"
        for i in range(pca.components_.shape[0])
    ]
)

loadings.to_csv(
    TAB / "pca_feature_loadings.csv"
)

variance_table = pd.DataFrame({
    "Component": np.arange(1, len(variance)+1),
    "Explained_variance_pct": 100 * variance,
    "Cumulative_variance_pct":
        100 * np.cumsum(variance)
})

variance_table.to_csv(
    TAB / "pca_explained_variance.csv",
    index=False
)

# ============================================================
# 6. t-SNE
# ============================================================

tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate="auto",
    init="pca",
    max_iter=2000,
    random_state=SEED
)

X_tsne = tsne.fit_transform(X_scaled)

tsne_coordinates = features[
    ["ID", "Group"]
].copy()

tsne_coordinates["tSNE1"] = X_tsne[:, 0]
tsne_coordinates["tSNE2"] = X_tsne[:, 1]

tsne_coordinates.to_csv(
    TAB / "tsne_coordinates.csv",
    index=False
)

# ============================================================
# 7. UMAP
# ============================================================

reducer = umap.UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric="euclidean",
    random_state=SEED,
    n_jobs=1
)

X_umap = reducer.fit_transform(X_scaled)

umap_coordinates = features[
    ["ID", "Group"]
].copy()

umap_coordinates["UMAP1"] = X_umap[:, 0]
umap_coordinates["UMAP2"] = X_umap[:, 1]

umap_coordinates.to_csv(
    TAB / "umap_coordinates.csv",
    index=False
)

# ============================================================
# 8. PCA, t-SNE AND UMAP FIGURES
# ============================================================

def scatter_embedding(
    ax, coordinates, xlabel, ylabel, title
):

    for group in ["Generated", "Natural"]:

        mask = labels == group

        ax.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            c=PALETTE[group],
            label=group,
            s=36,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.35
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(alpha=0.12)

fig, axes = plt.subplots(
    1, 3, figsize=(17, 5)
)

scatter_embedding(
    axes[0],
    X_pca,
    f"PC1 ({variance[0]*100:.1f}%)",
    f"PC2 ({variance[1]*100:.1f}%)",
    "A. PCA"
)

scatter_embedding(
    axes[1],
    X_tsne,
    "t-SNE 1",
    "t-SNE 2",
    "B. t-SNE"
)

scatter_embedding(
    axes[2],
    X_umap,
    "UMAP 1",
    "UMAP 2",
    "C. UMAP"
)

fig.suptitle(
    "Physicochemical feature space of generated "
    "and natural proteins",
    fontsize=14
)

save_figure(
    fig,
    "01_combined_PCA_tSNE_UMAP"
)

for name, coordinates, xlabel, ylabel in [
    (
        "PCA",
        X_pca,
        f"PC1 ({variance[0]*100:.1f}%)",
        f"PC2 ({variance[1]*100:.1f}%)"
    ),
    ("tSNE", X_tsne, "t-SNE 1", "t-SNE 2"),
    ("UMAP", X_umap, "UMAP 1", "UMAP 2")
]:

    fig, ax = plt.subplots(figsize=(7, 6))

    scatter_embedding(
        ax,
        coordinates,
        xlabel,
        ylabel,
        f"{name}: biological feature space"
    )

    save_figure(fig, f"02_{name}")

# ============================================================
# 9. PCA EXPLAINED VARIANCE
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    variance_table.Component,
    variance_table.Explained_variance_pct,
    alpha=0.8,
    label="Individual variance"
)

ax.plot(
    variance_table.Component,
    variance_table.Cumulative_variance_pct,
    marker="o",
    markersize=3,
    label="Cumulative variance"
)

ax.set_xlabel("Principal component")
ax.set_ylabel("Explained variance (%)")
ax.set_ylim(0, 105)
ax.legend(frameon=False)

save_figure(fig, "03_PCA_explained_variance")

# ============================================================
# 10. PCA FEATURE LOADINGS
# ============================================================

fig, ax = plt.subplots(figsize=(7, 10))

sns.heatmap(
    loadings[["PC1", "PC2", "PC3"]],
    cmap="vlag",
    center=0,
    annot=True,
    fmt=".2f",
    ax=ax
)

ax.set_title("Principal component feature loadings")

save_figure(fig, "04_PCA_feature_loadings")

# ============================================================
# 11. AMINO ACID COMPOSITION HEATMAP
# ============================================================

aa_columns = [f"AA_{aa}" for aa in AA]

composition = (
    features.groupby("Group")[aa_columns]
    .mean()
    .reindex(["Generated", "Natural"])
    * 100
)

composition.columns = list(AA)

composition.to_csv(
    TAB / "amino_acid_composition_pct.csv"
)

fig, ax = plt.subplots(figsize=(15, 3.5))

sns.heatmap(
    composition,
    cmap="YlGnBu",
    annot=True,
    fmt=".1f",
    cbar_kws={"label": "Mean composition (%)"},
    ax=ax
)

ax.set_xlabel("Amino acid")
ax.set_ylabel("")
ax.set_title("Amino acid composition comparison")

save_figure(
    fig,
    "05_amino_acid_composition_heatmap"
)

# ============================================================
# 12. PHYSICOCHEMICAL FEATURE DISTRIBUTIONS
# ============================================================

selected = [
    "Length",
    "Molecular_weight_Da",
    "Isoelectric_point",
    "GRAVY",
    "Aromaticity",
    "Instability_index",
    "Charge_at_pH7",
    "Sequence_entropy",
    "Hydrophobic_fraction"
]

fig, axes = plt.subplots(
    3, 3, figsize=(14, 12)
)

for ax, column in zip(
    axes.ravel(), selected
):

    sns.boxplot(
        data=features,
        x="Group",
        y=column,
        hue="Group",
        palette=PALETTE,
        order=["Generated", "Natural"],
        legend=False,
        showfliers=False,
        ax=ax
    )

    sns.stripplot(
        data=features,
        x="Group",
        y=column,
        order=["Generated", "Natural"],
        color="black",
        size=2,
        alpha=0.2,
        jitter=0.15,
        ax=ax
    )

    ax.set_xlabel("")
    ax.set_ylabel(column.replace("_", " "))

fig.suptitle(
    "Biological and physicochemical feature distributions"
)

save_figure(
    fig,
    "06_physicochemical_boxplots"
)

# ============================================================
# 13. FEATURE CORRELATION HEATMAP
# ============================================================

corr_columns = [
    "Length",
    "Isoelectric_point",
    "GRAVY",
    "Aromaticity",
    "Instability_index",
    "Charge_at_pH7",
    "Sequence_entropy",
    "Hydrophobic_fraction",
    "Polar_fraction",
    "Acidic_fraction",
    "Basic_fraction"
]

correlation = features[corr_columns].corr(
    method="spearman"
)

correlation.to_csv(
    TAB / "spearman_correlations.csv"
)

fig, ax = plt.subplots(figsize=(11, 9))

sns.heatmap(
    correlation,
    cmap="vlag",
    center=0,
    vmin=-1,
    vmax=1,
    annot=True,
    fmt=".2f",
    square=True,
    ax=ax
)

ax.set_title("Spearman feature correlations")

save_figure(
    fig,
    "07_feature_correlation_heatmap"
)

# ============================================================
# 14. EXPLORATORY STATISTICAL COMPARISONS
# ============================================================

stat_rows = []

numeric_features = [
    c for c in features.columns
    if c not in ["ID", "Group"]
]

for column in numeric_features:

    a = features.loc[
        features.Group.eq("Generated"),
        column
    ].to_numpy()

    b = features.loc[
        features.Group.eq("Natural"),
        column
    ].to_numpy()

    u, p = mannwhitneyu(
        a,
        b,
        alternative="two-sided"
    )

    rank_biserial = (
        2*u/(len(a)*len(b)) - 1
    )

    stat_rows.append({
        "Feature": column,
        "Generated_n": len(a),
        "Natural_n": len(b),
        "Generated_mean": a.mean(),
        "Generated_SD": a.std(ddof=1),
        "Generated_median": np.median(a),
        "Natural_mean": b.mean(),
        "Natural_SD": b.std(ddof=1),
        "Natural_median": np.median(b),
        "Mean_difference": a.mean()-b.mean(),
        "Mann_Whitney_U": u,
        "P_value": p,
        "Rank_biserial_effect": rank_biserial
    })

statistics = pd.DataFrame(stat_rows)

statistics["FDR_adjusted_P"] = multipletests(
    statistics.P_value,
    method="fdr_bh"
)[1]

statistics["Exploratory_FDR_below_0_05"] = (
    statistics.FDR_adjusted_P < 0.05
)

statistics = statistics.sort_values(
    "FDR_adjusted_P"
)

statistics.to_csv(
    TAB / "biological_feature_statistics.csv",
    index=False
)

# ============================================================
# 15. DESCRIPTIVE FEATURE-SPACE SEPARATION
# ============================================================

separation = pd.DataFrame([
    {
        "Representation": "Standardized features",
        "Silhouette_score":
            silhouette_score(X_scaled, labels)
    },
    {
        "Representation": "PCA 2D",
        "Silhouette_score":
            silhouette_score(X_pca[:, :2], labels)
    },
    {
        "Representation": "t-SNE 2D",
        "Silhouette_score":
            silhouette_score(X_tsne, labels)
    },
    {
        "Representation": "UMAP 2D",
        "Silhouette_score":
            silhouette_score(X_umap, labels)
    }
])

separation.to_csv(
    TAB / "descriptive_group_separation.csv",
    index=False
)

# ============================================================
# 16. MANUSCRIPT METHODS AND LIMITATIONS
# ============================================================

methods = """
Biological feature-space analysis

Generated proteins and length-matched natural human protein
controls were characterized using amino acid composition
and sequence-derived physicochemical descriptors calculated
with Biopython ProtParam.

Selected features were standardized before exploratory
dimensionality reduction using principal component analysis
(PCA), t-distributed stochastic neighbor embedding (t-SNE)
and uniform manifold approximation and projection (UMAP).

Protein length and molecular weight were excluded from
dimensionality reduction to reduce direct size-related
separation. PCA explained variance and component loadings
were retained to support interpretation.

Exploratory feature comparisons used two-sided Mann–Whitney
U tests with Benjamini–Hochberg false discovery rate
correction and rank-biserial effect sizes.

These analyses characterize sequence-derived feature
distributions rather than experimentally validated
biological functionality. Natural controls originate from
the generative training dataset. Dependence between
proteins and the matched sampling design may limit
interpretation of nominal significance tests.

Proximity in PCA, t-SNE or UMAP space does not establish
structural similarity, foldability, safety or functional
equivalence. Nonlinear embedding distances and apparent
clusters should be interpreted cautiously.
"""

(OUT / "manuscript_methods.txt").write_text(
    methods.strip(),
    encoding="utf-8"
)

# ============================================================
# 17. FINAL STATUS
# ============================================================

status = {
    "analysis_completed": True,
    "generated_proteins": len(generated),
    "natural_proteins": len(natural),
    "total_proteins": len(features),
    "dimensionality_reduction_features":
        len(feature_columns),
    "PCA_completed": True,
    "tSNE_completed": True,
    "UMAP_completed": True,
    "PCA_PC1_variance_pct":
        float(variance[0]*100),
    "PCA_PC2_variance_pct":
        float(variance[1]*100),
    "PCA_PC1_PC2_variance_pct":
        float(variance[:2].sum()*100),
    "statistical_comparisons":
        len(statistics),
    "figure_files":
        len(list(FIG.glob("*"))),
    "table_files":
        len(list(TAB.glob("*.csv"))),
    "random_seed": SEED,
    "figure_DPI": 600,
    "natural_controls_from_training": True,
    "exploratory_analysis": True,
    "experimental_functionality_verified": False,
    "model_modified": False,
    "output_directory": str(OUT)
}

(OUT / "FINAL_STATUS.json").write_text(
    json.dumps(status, indent=2)
)

print("\n" + "="*70)
print("BIOLOGICAL FEATURE SPACE ANALYSIS")
print("="*70)

print("\nPCA EXPLAINED VARIANCE")
print(variance_table.head(5).round(4).to_string(index=False))

print("\nDESCRIPTIVE GROUP SEPARATION")
print(separation.round(4).to_string(index=False))

print("\nBIOLOGICAL FEATURE COMPARISONS")

print(
    statistics[
        [
            "Feature",
            "Generated_mean",
            "Natural_mean",
            "Rank_biserial_effect",
            "FDR_adjusted_P"
        ]
    ].round(6).to_string(index=False)
)

print("\nFINAL STATUS")
print(json.dumps(status, indent=2))

print("\nFigures:", FIG)
print("Tables:", TAB)
print("\nANALYSIS COMPLETED")