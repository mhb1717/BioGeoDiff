# ============================================================
# BIOGEODIFF — ADVANCED GENERATION ANALYSIS PART II
# Sequence diversity, structural PCA, torsion distributions,
# structural overlays, contact organization and novelty
# ============================================================

from pathlib import Path
from collections import Counter
from itertools import combinations
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from scipy.spatial.distance import cdist, pdist
from scipy.stats import entropy
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

R = ROOT / "results"

RAW = R / "step30_integrated/c8224ff512f0740d346b"
REF = R / "step30b_refinement/ceb2ac0cb6dcb7c6b620"
FOLD = R / "step32a_esmfold/9f6e98bd8671ac19d658"

OUT = R / "ADVANCED_GENERATION_ANALYSIS_II"
FIG = OUT / "figures"
TAB = OUT / "tables"

FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

SEED = 42
AA = "ACDEFGHIKLMNPQRSTVWY"

COLORS = {
    "Generated": "#4477AA",
    "Natural": "#228833",
    "Raw": "#4477AA",
    "Refined": "#EE7733",
    "Refolded": "#AA3377"
}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none"
})

completed = []
errors = []

def save(fig, name):

    fig.tight_layout()

    for ext in ["png", "pdf", "svg"]:

        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.show()
    plt.close(fig)

    completed.append(name)

    print("Saved:", name)


def run(name, fn):

    try:
        fn()

    except Exception as e:

        errors.append({
            "Task": name,
            "Error": repr(e)
        })

        plt.close("all")

        print(name, "FAILED:", e)


# ============================================================
# LOAD REAL SEQUENCES
# ============================================================

generated = pd.read_csv(RAW / "generated.csv")
controls = pd.read_csv(RAW / "controls.csv")

train = pd.read_parquet(
    ROOT / "dataset/final/biogeodiff_v2/"
    "generative_train.parquet"
)

lookup = (
    train.drop_duplicates("Entry")
    .set_index("Entry")["Sequence"]
)

g = generated[["ID", "Sequence"]].copy()
g["Group"] = "Generated"

n = controls[["ID"]].copy()
n["Sequence"] = n.ID.map(lookup)
n["Group"] = "Natural"

assert n.Sequence.notna().all()

data = pd.concat([g, n], ignore_index=True)

assert data.Sequence.map(
    lambda s: set(s).issubset(set(AA))
).all()

data["Length"] = data.Sequence.str.len()

print(data.Group.value_counts())


# ============================================================
# 1. AMINO ACID FREQUENCY RADAR
# ============================================================

def amino_acid_radar():

    angles = np.linspace(
        0, 2*np.pi, 20, endpoint=False
    )

    angles = np.r_[angles, angles[0]]

    fig, ax = plt.subplots(
        figsize=(9, 9),
        subplot_kw={"projection": "polar"}
    )

    for group in ["Generated", "Natural"]:

        seqs = data.loc[
            data.Group.eq(group), "Sequence"
        ]

        values = np.mean([
            [s.count(a)/len(s) for a in AA]
            for s in seqs
        ], axis=0)*100

        values = np.r_[values, values[0]]

        ax.plot(
            angles, values,
            linewidth=2,
            color=COLORS[group],
            label=group
        )

        ax.fill(
            angles, values,
            alpha=0.12,
            color=COLORS[group]
        )

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(list(AA))

    ax.set_title(
        "Amino acid composition profiles",
        pad=25
    )

    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.25, 1.1)
    )

    save(fig, "01_amino_acid_radar")


run("Amino acid radar", amino_acid_radar)


# ============================================================
# 2. DIPEPTIDE FREQUENCY HEATMAPS
# ============================================================

def dipeptide_heatmaps():

    matrices = {}

    for group in ["Generated", "Natural"]:

        counts = Counter()

        for s in data.loc[
            data.Group.eq(group), "Sequence"
        ]:

            counts.update(
                s[i:i+2]
                for i in range(len(s)-1)
            )

        total = sum(counts.values())

        matrix = np.array([
            [counts[a+b]/total*100 for b in AA]
            for a in AA
        ])

        matrices[group] = matrix

        pd.DataFrame(
            matrix,
            index=list(AA),
            columns=list(AA)
        ).to_csv(
            TAB / f"dipeptide_{group}.csv"
        )

    vmax = max(
        m.max() for m in matrices.values()
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(19, 6)
    )

    for ax, group in zip(
        axes[:2], ["Generated", "Natural"]
    ):

        sns.heatmap(
            matrices[group],
            cmap="viridis",
            vmin=0,
            vmax=vmax,
            xticklabels=list(AA),
            yticklabels=list(AA),
            square=True,
            ax=ax
        )

        ax.set_title(group)

    difference = (
        matrices["Generated"] - matrices["Natural"]
    )

    sns.heatmap(
        difference,
        cmap="vlag",
        center=0,
        xticklabels=list(AA),
        yticklabels=list(AA),
        square=True,
        ax=axes[2]
    )

    axes[2].set_title("Generated − Natural")

    fig.suptitle(
        "Dipeptide composition and sequence organization"
    )

    save(fig, "02_dipeptide_heatmaps")


run("Dipeptide heatmaps", dipeptide_heatmaps)


# ============================================================
# 3. SEQUENCE ENTROPY AND REPETITION
# ============================================================

sequence_rows = []

for row in data.itertuples(index=False):

    s = row.Sequence

    p = np.array([
        s.count(a)/len(s) for a in AA
    ])

    h = entropy(p, base=2)

    repeat = np.mean([
        s[i] == s[i+1]
        for i in range(len(s)-1)
    ])

    kmers = [
        s[i:i+3]
        for i in range(len(s)-2)
    ]

    sequence_rows.append({
        "ID": row.ID,
        "Group": row.Group,
        "Length": len(s),
        "Shannon_entropy_bits": h,
        "Normalized_entropy": h/np.log2(20),
        "Adjacent_repeat_fraction": repeat,
        "Unique_tripeptide_fraction":
            len(set(kmers))/len(kmers),
        "Dominant_AA_fraction": p.max()
    })

seq_metrics = pd.DataFrame(sequence_rows)

seq_metrics.to_csv(
    TAB / "sequence_complexity.csv",
    index=False
)


def sequence_complexity():

    columns = [
        "Normalized_entropy",
        "Adjacent_repeat_fraction",
        "Unique_tripeptide_fraction",
        "Dominant_AA_fraction"
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 10)
    )

    for ax, column in zip(
        axes.ravel(), columns
    ):

        sns.violinplot(
            data=seq_metrics,
            x="Group",
            y=column,
            hue="Group",
            palette=COLORS,
            legend=False,
            cut=0,
            inner="box",
            ax=ax
        )

        ax.set_xlabel("")
        ax.set_ylabel(column.replace("_", " "))

    save(fig, "03_sequence_complexity")


run("Sequence complexity", sequence_complexity)


# ============================================================
# 4. PAIRWISE SEQUENCE COMPOSITION DIVERSITY
# ============================================================

def composition_diversity():

    rows = []

    for group in ["Generated", "Natural"]:

        subset = data[
            data.Group.eq(group)
        ]

        X = np.array([
            [s.count(a)/len(s) for a in AA]
            for s in subset.Sequence
        ])

        distances = pdist(
            X, metric="jensenshannon"
        )

        rows.extend([
            {
                "Group": group,
                "Jensen_Shannon_distance": v
            }
            for v in distances
        ])

    df = pd.DataFrame(rows)

    df.to_csv(
        TAB / "composition_pairwise_diversity.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    for group in ["Generated", "Natural"]:

        sns.ecdfplot(
            data=df[df.Group.eq(group)],
            x="Jensen_Shannon_distance",
            color=COLORS[group],
            label=group,
            linewidth=2,
            ax=ax
        )

    ax.set_title(
        "Within-group amino acid composition diversity"
    )

    ax.set_xlabel("Jensen–Shannon distance")
    ax.legend(frameon=False)

    save(fig, "04_composition_diversity")


run("Composition diversity", composition_diversity)


# ============================================================
# LOAD ACTUAL STRUCTURES
# ============================================================

parser = PDBParser(QUIET=True)

pdb_index = {
    p.stem: p
    for p in FOLD.rglob("*.pdb")
}

structures = {}
backbones = {}

def npz_backbone(folder, identifier):

    with np.load(
        folder / f"{identifier}.npz",
        allow_pickle=False
    ) as f:

        bb = np.asarray(
            f["backbone"], dtype=float
        )

    assert bb.ndim == 3
    assert bb.shape[1:] == (3, 3)
    assert np.isfinite(bb).all()

    return bb


def pdb_backbone(identifier, sequence):

    model = parser.get_structure(
        identifier, pdb_index[identifier]
    )[0]

    for chain in model:

        residues = [
            r for r in chain
            if r.id[0] == " "
        ]

        observed = "".join(
            seq1(r.resname)
            for r in residues
        )

        if observed != sequence:
            continue

        bb = np.array([
            [
                r["N"].coord,
                r["CA"].coord,
                r["C"].coord
            ]
            for r in residues
        ], dtype=float)

        assert np.isfinite(bb).all()

        return bb

    raise ValueError(
        f"Sequence mismatch: {identifier}"
    )


for row in g.itertuples(index=False):

    for group, folder in [
        ("Raw", RAW),
        ("Refined", REF)
    ]:

        try:

            bb = npz_backbone(
                folder, row.ID
            )

            assert len(bb) == len(row.Sequence)

            backbones[(group, row.ID)] = bb
            structures[(group, row.ID)] = bb[:, 1]

        except Exception as e:

            errors.append({
                "Task": f"{group}/{row.ID}",
                "Error": repr(e)
            })

    try:

        bb = pdb_backbone(
            row.ID, row.Sequence
        )

        backbones[("Refolded", row.ID)] = bb
        structures[("Refolded", row.ID)] = bb[:, 1]

    except Exception as e:

        errors.append({
            "Task": f"Refolded/{row.ID}",
            "Error": repr(e)
        })


for row in n.itertuples(index=False):

    try:

        bb = pdb_backbone(
            f"natural_{row.ID}",
            row.Sequence
        )

        backbones[("Natural", row.ID)] = bb
        structures[("Natural", row.ID)] = bb[:, 1]

    except Exception as e:

        errors.append({
            "Task": f"Natural/{row.ID}",
            "Error": repr(e)
        })

print("Structures loaded:", len(structures))


# ============================================================
# 5. BACKBONE TORSION ANGLES
# ============================================================

def dihedral(p0, p1, p2, p3):

    b0 = p0-p1
    b1 = p2-p1
    b2 = p3-p2

    norm = np.linalg.norm(b1)

    if norm < 1e-8:
        return np.nan

    b1 = b1/norm

    v = b0-np.dot(b0, b1)*b1
    w = b2-np.dot(b2, b1)*b1

    if min(
        np.linalg.norm(v),
        np.linalg.norm(w)
    ) < 1e-8:
        return np.nan

    return np.degrees(
        np.arctan2(
            np.dot(np.cross(b1, v), w),
            np.dot(v, w)
        )
    )


torsions = []

for (group, identifier), bb in backbones.items():

    for i in range(1, len(bb)-1):

        # Exclude peptide discontinuities.
        previous_cn = np.linalg.norm(
            bb[i-1, 2]-bb[i, 0]
        )

        next_cn = np.linalg.norm(
            bb[i, 2]-bb[i+1, 0]
        )

        if not (
            1.0 <= previous_cn <= 1.8
            and 1.0 <= next_cn <= 1.8
        ):
            continue

        phi = dihedral(
            bb[i-1, 2],
            bb[i, 0],
            bb[i, 1],
            bb[i, 2]
        )

        psi = dihedral(
            bb[i, 0],
            bb[i, 1],
            bb[i, 2],
            bb[i+1, 0]
        )

        omega = dihedral(
            bb[i, 1],
            bb[i, 2],
            bb[i+1, 0],
            bb[i+1, 1]
        )

        torsions.append({
            "Group": group,
            "ID": identifier,
            "Residue": i+1,
            "Phi": phi,
            "Psi": psi,
            "Omega": omega
        })

torsion_df = pd.DataFrame(torsions).dropna()

torsion_df.to_csv(
    TAB / "backbone_torsions.csv",
    index=False
)


def ramachandran_density():

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 11)
    )

    for ax, group in zip(
        axes.ravel(),
        ["Raw", "Refined", "Refolded", "Natural"]
    ):

        subset = torsion_df[
            torsion_df.Group.eq(group)
        ]

        image = ax.hist2d(
            subset.Phi,
            subset.Psi,
            bins=72,
            range=[[-180, 180], [-180, 180]],
            density=True,
            cmap="magma"
        )

        ax.set_title(
            f"{group} (n={len(subset):,} residues)"
        )

        ax.set_xlabel("Phi (degrees)")
        ax.set_ylabel("Psi (degrees)")
        ax.set_aspect("equal")

        fig.colorbar(
            image[3], ax=ax,
            fraction=0.045
        )

    fig.suptitle(
        "Backbone torsion density distributions"
    )

    save(fig, "05_ramachandran_density")


run("Ramachandran density", ramachandran_density)


# ============================================================
# 6. PEPTIDE OMEGA ANGLE DISTRIBUTION
# ============================================================

def omega_distribution():

    fig, ax = plt.subplots(figsize=(10, 6))

    for group in ["Raw", "Refined", "Refolded", "Natural"]:

        values = torsion_df.loc[
            torsion_df.Group.eq(group),
            "Omega"
        ]

        ax.hist(
            values,
            bins=np.linspace(-180, 180, 91),
            density=True,
            histtype="step",
            linewidth=2,
            color=COLORS[group],
            label=group
        )

    ax.set_xlabel("Omega angle (degrees)")
    ax.set_ylabel("Density")
    ax.set_title("Peptide bond torsion distribution")
    ax.legend(frameon=False)

    save(fig, "06_omega_angle_distribution")


run("Omega angles", omega_distribution)


# ============================================================
# 7. STRUCTURAL DESCRIPTORS
# ============================================================

rows = []
contact_profiles = []

for (group, identifier), x in structures.items():

    L = len(x)

    centered = x-x.mean(axis=0)

    distances = cdist(x, x)

    sep = np.abs(
        np.arange(L)[:, None]
        - np.arange(L)[None, :]
    )

    cov = centered.T @ centered / L

    eig = np.maximum(
        np.linalg.eigvalsh(cov),
        0
    )

    rg = np.sqrt(eig.sum())

    asphericity = (
        1.5*np.sum(
            (eig-eig.mean())**2
        ) / max(eig.sum()**2, 1e-12)
    )

    bonds = np.linalg.norm(
        np.diff(x, axis=0),
        axis=1
    )

    nonlocal_mask = np.triu(
        sep >= 3, k=1
    )

    contacts = (
        (distances < 8)
        & nonlocal_mask
    )

    contact_order = (
        sep[contacts].mean()/L
        if contacts.any() else 0
    )

    rows.append({
        "Group": group,
        "ID": identifier,
        "Length": L,
        "Radius_of_gyration": rg,
        "Normalized_Rg": rg/(L**(1/3)),
        "Asphericity": asphericity,
        "End_to_end_distance":
            np.linalg.norm(x[-1]-x[0]),
        "Mean_CA_distance": bonds.mean(),
        "SD_CA_distance": bonds.std(),
        "Contact_density":
            contacts.sum()/nonlocal_mask.sum(),
        "Relative_contact_order": contact_order,
        "Nonlocal_proximity_fraction":
            np.mean(distances[nonlocal_mask] < 3)
    })

    for lower, upper in [
        (3, 6), (6, 12), (12, 24),
        (24, 48), (48, 96), (96, 512)
    ]:

        mask = np.triu(
            (sep >= lower) & (sep < upper),
            k=1
        )

        if mask.any():

            contact_profiles.append({
                "Group": group,
                "ID": identifier,
                "Sequence_separation":
                    f"{lower}–{upper-1}",
                "Contact_probability":
                    np.mean(distances[mask] < 8)
            })

struct = pd.DataFrame(rows)
profiles = pd.DataFrame(contact_profiles)

struct.to_csv(
    TAB / "structural_feature_matrix.csv",
    index=False
)

profiles.to_csv(
    TAB / "contact_probability_profiles.csv",
    index=False
)


# ============================================================
# 8. STRUCTURAL PCA AND t-SNE
# ============================================================

def structural_embedding():

    columns = [
        "Normalized_Rg",
        "Asphericity",
        "Mean_CA_distance",
        "SD_CA_distance",
        "Contact_density",
        "Relative_contact_order",
        "Nonlocal_proximity_fraction"
    ]

    X = StandardScaler().fit_transform(
        struct[columns]
    )

    pca = PCA(n_components=2)

    P = pca.fit_transform(X)

    E = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        random_state=SEED
    ).fit_transform(X)

    coords = struct[["ID", "Group"]].copy()

    coords["PC1"] = P[:, 0]
    coords["PC2"] = P[:, 1]
    coords["tSNE1"] = E[:, 0]
    coords["tSNE2"] = E[:, 1]

    coords.to_csv(
        TAB / "structural_embeddings.csv",
        index=False
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 6)
    )

    for group in [
        "Raw", "Refined", "Refolded", "Natural"
    ]:

        mask = struct.Group.eq(group)

        for ax, Z in zip(axes, [P, E]):

            ax.scatter(
                Z[mask, 0],
                Z[mask, 1],
                s=28,
                alpha=0.7,
                color=COLORS[group],
                label=group
            )

    axes[0].set_title("Structural PCA")

    axes[0].set_xlabel(
        f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)"
    )

    axes[0].set_ylabel(
        f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)"
    )

    axes[1].set_title("Structural t-SNE")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")

    for ax in axes:
        ax.legend(frameon=False)

    save(fig, "07_structural_PCA_tSNE")


run("Structural feature space", structural_embedding)


# ============================================================
# 9. CONTACT PROBABILITY VS SEQUENCE SEPARATION
# ============================================================

def contact_probability():

    fig, ax = plt.subplots(figsize=(10, 6))

    order = [
        "3–5", "6–11", "12–23",
        "24–47", "48–95", "96–511"
    ]

    for group in [
        "Raw", "Refined", "Refolded", "Natural"
    ]:

        stats = (
            profiles[
                profiles.Group.eq(group)
            ]
            .groupby("Sequence_separation")
            .Contact_probability
            .agg(["mean", "std", "count"])
            .reindex(order)
        )

        ax.plot(
            order,
            stats["mean"],
            marker="o",
            linewidth=2,
            color=COLORS[group],
            label=group
        )

    ax.set_xlabel("Sequence separation (residues)")
    ax.set_ylabel("Mean contact probability")
    ax.set_title("Local and long-range contact organization")
    ax.legend(frameon=False)

    save(fig, "08_contact_probability")


run("Contact organization", contact_probability)


# ============================================================
# 10. STRUCTURAL SHAPE AND CONTACT ORDER
# ============================================================

def structural_shape():

    columns = [
        "Normalized_Rg",
        "Asphericity",
        "Relative_contact_order",
        "Contact_density"
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 10)
    )

    for ax, column in zip(
        axes.ravel(), columns
    ):

        sns.boxplot(
            data=struct,
            x="Group",
            y=column,
            hue="Group",
            palette=COLORS,
            legend=False,
            ax=ax
        )

        ax.set_xlabel("")
        ax.set_ylabel(
            column.replace("_", " ")
        )

    save(fig, "09_structural_shape")


run("Structural shape", structural_shape)


# ============================================================
# 11. KABSCH-ALIGNED STRUCTURAL OVERLAYS
# ============================================================

def align(A, B):

    a = A-A.mean(axis=0)
    b = B-B.mean(axis=0)

    U, _, Vt = np.linalg.svd(a.T @ b)

    D = np.eye(3)
    D[-1, -1] = np.sign(
        np.linalg.det(U @ Vt)
    )

    rotation = U @ D @ Vt

    aligned = a @ rotation

    rmsd = np.sqrt(
        np.mean(
            np.sum((aligned-b)**2, axis=1)
        )
    )

    return aligned, b, rmsd


def structural_overlays():

    ids = [
        identifier
        for group, identifier in structures
        if group == "Raw"
        and ("Refined", identifier) in structures
        and ("Refolded", identifier) in structures
    ]

    ids = sorted(ids)[:6]

    fig = plt.figure(figsize=(14, 15))

    for i, identifier in enumerate(ids):

        raw = structures[("Raw", identifier)]
        refined = structures[("Refined", identifier)]
        refolded = structures[("Refolded", identifier)]

        for j, (A, B, label) in enumerate([
            (raw, refined, "Raw / Refined"),
            (refined, refolded, "Refined / Refolded")
        ]):

            a, b, rmsd = align(A, B)

            ax = fig.add_subplot(
                6, 2, i*2+j+1,
                projection="3d"
            )

            ax.plot(
                *a.T,
                color="#4477AA",
                linewidth=1.3,
                alpha=0.8
            )

            ax.plot(
                *b.T,
                color="#EE7733",
                linewidth=1.3,
                alpha=0.8
            )

            limit = max(
                np.abs(a).max(),
                np.abs(b).max()
            )

            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
            ax.set_zlim(-limit, limit)
            ax.set_box_aspect([1, 1, 1])

            ax.set_title(
                f"{identifier}: {label}\n"
                f"RMSD = {rmsd:.2f} Å"
            )

            ax.set_axis_off()

    save(fig, "10_aligned_structural_overlays")


run("Structural overlays", structural_overlays)


# ============================================================
# 12. PER-RESIDUE STRUCTURAL DISPLACEMENT
# ============================================================

def residue_displacement():

    ids = sorted([
        identifier
        for group, identifier in structures
        if group == "Raw"
        and ("Refined", identifier) in structures
        and ("Refolded", identifier) in structures
    ])

    grid = np.linspace(0, 1, 100)

    rows = []

    for identifier in ids:

        for A, B in [
            ("Raw", "Refined"),
            ("Raw", "Refolded"),
            ("Refined", "Refolded")
        ]:

            a, b, _ = align(
                structures[(A, identifier)],
                structures[(B, identifier)]
            )

            displacement = np.linalg.norm(
                a-b, axis=1
            )

            normalized = np.interp(
                grid,
                np.linspace(0, 1, len(displacement)),
                displacement
            )

            rows.extend([
                {
                    "ID": identifier,
                    "Comparison": f"{A} vs {B}",
                    "Relative_position": pos,
                    "Displacement_A": value
                }
                for pos, value in zip(
                    grid, normalized
                )
            ])

    df = pd.DataFrame(rows)

    df.to_csv(
        TAB / "residue_displacement.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    for comparison, subset in df.groupby(
        "Comparison"
    ):

        stats = subset.groupby(
            "Relative_position"
        ).Displacement_A.agg(["mean", "std"])

        x = stats.index.to_numpy()

        ax.plot(
            x, stats["mean"],
            label=comparison,
            linewidth=2
        )

    ax.set_xlabel(
        "Normalized sequence position (N to C terminus)"
    )

    ax.set_ylabel("Mean Cα displacement (Å)")
    ax.set_title("Residue-level structural disagreement")
    ax.legend(frameon=False)

    save(fig, "11_residue_displacement")


run("Residue displacement", residue_displacement)


# ============================================================
# 13. CONTACT MAP AGREEMENT
# ============================================================

def contact_agreement():

    rows = []

    for group, identifier in structures:

        if group != "Raw":
            continue

        for A, B in [
            ("Raw", "Refined"),
            ("Raw", "Refolded"),
            ("Refined", "Refolded")
        ]:

            if not all(
                (k, identifier) in structures
                for k in [A, B]
            ):
                continue

            x = structures[(A, identifier)]
            y = structures[(B, identifier)]

            mask = np.triu(
                np.ones((len(x), len(x)), dtype=bool),
                k=3
            )

            c1 = (cdist(x, x) < 8)[mask]
            c2 = (cdist(y, y) < 8)[mask]

            intersection = np.sum(c1 & c2)
            union = np.sum(c1 | c2)

            rows.append({
                "ID": identifier,
                "Comparison": f"{A} vs {B}",
                "Contact_Jaccard":
                    intersection/union
                    if union else np.nan
            })

    df = pd.DataFrame(rows)

    df.to_csv(
        TAB / "contact_map_agreement.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.violinplot(
        data=df,
        x="Comparison",
        y="Contact_Jaccard",
        cut=0,
        inner="box",
        ax=ax
    )

    ax.set_ylim(0, 1.02)
    ax.set_xlabel("")
    ax.set_ylabel("Contact-map Jaccard similarity")
    ax.set_title("Preservation of residue contact patterns")

    save(fig, "12_contact_map_agreement")


run("Contact agreement", contact_agreement)


# ============================================================
# 14. EXACT SEQUENCE NOVELTY
# ============================================================

def exact_novelty():

    registry = pd.read_parquet(
        ROOT / "dataset/splits/homology_aware/"
        "unified_registry_with_splits.parquet",
        columns=["Sequence"]
    )

    reference = set(registry.Sequence)

    rows = g[["ID", "Sequence"]].copy()

    rows["Exact_reference_match"] = (
        rows.Sequence.isin(reference)
    )

    rows["Within_generated_duplicate"] = (
        rows.Sequence.duplicated(keep=False)
    )

    rows.drop(columns="Sequence").to_csv(
        TAB / "exact_sequence_novelty.csv",
        index=False
    )

    values = [
        (~rows.Exact_reference_match).sum(),
        rows.Exact_reference_match.sum(),
        rows.Sequence.nunique()
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        [
            "No exact\nreference match",
            "Exact\nreference match",
            "Unique generated\nsequences"
        ],
        values,
        color=["#4477AA", "#CC6677", "#228833"]
    )

    ax.bar_label(bars)

    ax.set_ylim(0, len(rows)*1.15)
    ax.set_ylabel("Number of sequences")

    ax.set_title(
        "Exact-match sequence novelty and uniqueness"
    )

    save(fig, "13_exact_sequence_novelty")


run("Exact sequence novelty", exact_novelty)


# ============================================================
# FINAL REPORT
# ============================================================

pd.DataFrame(
    errors,
    columns=["Task", "Error"]
).to_csv(
    TAB / "errors.csv",
    index=False
)

struct.groupby("Group").agg({
    "Normalized_Rg": ["mean", "std"],
    "Asphericity": ["mean", "std"],
    "Contact_density": ["mean", "std"],
    "Relative_contact_order": ["mean", "std"]
}).to_csv(
    TAB / "structural_shape_summary.csv"
)

status = {
    "expected_figures": 13,
    "completed_figures": len(completed),
    "figure_files": 3*len(completed),
    "structures_loaded": len(structures),
    "torsion_residues_evaluated": len(torsion_df),
    "generated_sequences": len(g),
    "natural_sequences": len(n),
    "completed_figure_names": completed,
    "errors": len(errors),
    "dpi": 600,
    "model_modified": False,
    "new_generation_performed": False,
    "experimental_validation": False,
    "homology_novelty_established": False,
    "output": str(OUT)
}

(OUT / "FINAL_STATUS.json").write_text(
    json.dumps(status, indent=2)
)

print("\n" + "="*70)
print("ADVANCED GENERATION ANALYSIS II")
print("="*70)

print(json.dumps(status, indent=2))

if errors:
    print(pd.DataFrame(errors).to_string(index=False))

print("\nSaved:", OUT)