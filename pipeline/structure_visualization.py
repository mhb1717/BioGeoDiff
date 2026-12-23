# ============================================================
# BIOGEODIFF — ADVANCED STRUCTURAL VISUALIZATION
# Actual generated, refined, refolded and natural proteins
# ============================================================

from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.spatial.distance import cdist
from Bio.PDB import PDBParser
from mpl_toolkits.mplot3d.art3d import Line3DCollection

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

R = ROOT / "results"

RAW = R / "step30_integrated/c8224ff512f0740d346b"

REF = R / "step30b_refinement/ceb2ac0cb6dcb7c6b620"

FOLD = R / "step32a_esmfold/9f6e98bd8671ac19d658"

T = R / "FINAL_MANUSCRIPT_ANALYSIS/tables"

OUT = R / "ADVANCED_STRUCTURAL_FIGURES"

FIG = OUT / "figures"
TAB = OUT / "tables"

FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white"
})

COLORS = {
    "Raw generated": "#4477AA",
    "Refined generated": "#EE7733",
    "Refolded generated": "#AA3377",
    "Natural": "#228833"
}

completed = []
errors = []

def save_fig(fig, name):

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


def run(name, function):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    try:
        function()

    except Exception as error:

        errors.append({
            "Task": name,
            "Error": repr(error)
        })

        plt.close("all")

        print("ERROR:", error)


# ============================================================
# 2. LOAD ACTUAL STRUCTURAL DATA
# ============================================================

generated = pd.read_csv(RAW / "generated.csv")
controls = pd.read_csv(RAW / "controls.csv")

assert len(generated) == 100
assert len(controls) == 100

parser = PDBParser(QUIET=True)

pdb_index = {
    p.stem: p
    for p in FOLD.rglob("*.pdb")
}

def load_npz_coords(folder, identifier):

    path = folder / f"{identifier}.npz"

    assert path.exists(), path

    with np.load(path, allow_pickle=False) as f:

        if "coords" in f.files:
            coords = f["coords"]

        elif "centered_coords" in f.files:
            coords = f["centered_coords"]

        elif "backbone" in f.files:
            coords = f["backbone"][:, 1, :]

        else:
            raise KeyError(path)

    coords = np.asarray(coords, dtype=float)

    assert coords.ndim == 2
    assert coords.shape[1] == 3
    assert np.isfinite(coords).all()

    return coords


def load_pdb_coords(identifier):

    path = pdb_index.get(identifier)

    if path is None:
        raise FileNotFoundError(identifier)

    structure = parser.get_structure(identifier, path)

    residues = [
        r for r in structure[0].get_residues()
        if r.id[0] == " " and "CA" in r
    ]

    coords = np.array([
        r["CA"].coord for r in residues
    ], dtype=float)

    assert len(coords) > 0
    assert np.isfinite(coords).all()

    return coords


# Cache structures in memory.

structures = {}

for row in generated.itertuples(index=False):

    identifier = row.ID

    for group, folder in [
        ("Raw generated", RAW),
        ("Refined generated", REF)
    ]:

        try:

            coords = load_npz_coords(
                folder, identifier
            )

            assert len(coords) == len(row.Sequence)

            structures[(group, identifier)] = coords

        except Exception as error:

            errors.append({
                "Task": f"{group}/{identifier}",
                "Error": repr(error)
            })

    try:

        coords = load_pdb_coords(identifier)

        assert len(coords) == len(row.Sequence)

        structures[
            ("Refolded generated", identifier)
        ] = coords

    except Exception as error:

        errors.append({
            "Task": f"Refolded/{identifier}",
            "Error": repr(error)
        })

for row in controls.itertuples(index=False):

    identifier = str(row.ID)

    try:

        coords = load_pdb_coords(
            f"natural_{identifier}"
        )

        if hasattr(row, "Length"):
            assert len(coords) == int(row.Length)

        structures[
            ("Natural", identifier)
        ] = coords

    except Exception as error:

        errors.append({
            "Task": f"Natural/{identifier}",
            "Error": repr(error)
        })

inventory = pd.DataFrame([
    {
        "Group": group,
        "ID": identifier,
        "Residues": len(coords)
    }
    for (group, identifier), coords
    in structures.items()
])

inventory.to_csv(
    TAB / "structure_inventory.csv",
    index=False
)

print("\nSTRUCTURES LOADED")
print(inventory.Group.value_counts())

# ============================================================
# 3. THREE-DIMENSIONAL BACKBONE VISUALIZATION
# ============================================================

def draw_backbone(ax, coords, title):

    coords = coords - coords.mean(axis=0)

    segments = np.stack([
        coords[:-1],
        coords[1:]
    ], axis=1)

    collection = Line3DCollection(
        segments,
        cmap="viridis",
        linewidths=1.8
    )

    collection.set_array(
        np.linspace(0, 1, len(segments))
    )

    ax.add_collection3d(collection)

    limit = max(
        np.abs(coords).max(),
        1
    ) * 1.05

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-limit, limit)

    ax.set_box_aspect([1, 1, 1])

    ax.scatter(
        *coords[0],
        color="#440154",
        s=18
    )

    ax.scatter(
        *coords[-1],
        color="#FDE725",
        s=18
    )

    ax.view_init(elev=20, azim=35)
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()


# ============================================================
# FIGURE 1: GENERATED PROTEIN STRUCTURE GALLERY
# ============================================================

def figure_gallery():

    # Fixed ID order, not selected by quality.

    ids = sorted([
        identifier
        for group, identifier in structures
        if group == "Raw generated"
    ])[:12]

    assert len(ids) > 0

    fig = plt.figure(figsize=(15, 11))

    for i, identifier in enumerate(ids):

        ax = fig.add_subplot(
            3, 4, i+1,
            projection="3d"
        )

        coords = structures[
            ("Raw generated", identifier)
        ]

        draw_backbone(
            ax,
            coords,
            f"{identifier}\n{len(coords)} residues"
        )

    fig.suptitle(
        "Representative generated Cα backbone traces",
        fontsize=15
    )

    save_fig(fig, "01_generated_structure_gallery")

    pd.DataFrame({
        "Selected_ID": ids,
        "Selection": "First 12 sorted IDs"
    }).to_csv(
        TAB / "gallery_selection.csv",
        index=False
    )


run("Generated structure gallery", figure_gallery)


# ============================================================
# FIGURE 2: RAW VS REFINED VS REFOLDED STRUCTURES
# ============================================================

def figure_structural_comparison():

    groups = [
        "Raw generated",
        "Refined generated",
        "Refolded generated"
    ]

    ids = sorted([
        identifier
        for group, identifier in structures
        if group == "Raw generated"
        and all(
            (g, identifier) in structures
            for g in groups
        )
    ])[:6]

    assert len(ids) > 0

    fig = plt.figure(
        figsize=(12, 3.3 * len(ids))
    )

    for i, identifier in enumerate(ids):

        for j, group in enumerate(groups):

            ax = fig.add_subplot(
                len(ids), 3,
                i*3+j+1,
                projection="3d"
            )

            coords = structures[
                (group, identifier)
            ]

            draw_backbone(
                ax,
                coords,
                f"{identifier}\n{group}"
            )

    fig.suptitle(
        "Generated, geometrically refined and "
        "independently refolded backbones",
        fontsize=14
    )

    save_fig(
        fig,
        "02_raw_refined_refolded_comparison"
    )


run(
    "Structural comparison gallery",
    figure_structural_comparison
)


# ============================================================
# FIGURE 3: NATURAL PROTEIN STRUCTURE GALLERY
# ============================================================

def figure_natural_gallery():

    ids = sorted([
        identifier
        for group, identifier in structures
        if group == "Natural"
    ])[:12]

    assert len(ids) > 0

    fig = plt.figure(figsize=(15, 11))

    for i, identifier in enumerate(ids):

        ax = fig.add_subplot(
            3, 4, i+1,
            projection="3d"
        )

        coords = structures[
            ("Natural", identifier)
        ]

        draw_backbone(
            ax,
            coords,
            f"{identifier}\n{len(coords)} residues"
        )

    fig.suptitle(
        "Natural human protein control backbones",
        fontsize=15
    )

    save_fig(
        fig,
        "03_natural_structure_gallery"
    )


run("Natural structure gallery", figure_natural_gallery)


# ============================================================
# FIGURE 4: CONTACT MAP COMPARISON
# ============================================================

def figure_contact_maps():

    groups = [
        "Raw generated",
        "Refined generated",
        "Refolded generated"
    ]

    ids = sorted([
        identifier
        for group, identifier in structures
        if group == "Raw generated"
        and all(
            (g, identifier) in structures
            for g in groups
        )
    ])[:4]

    assert len(ids) > 0

    fig, axes = plt.subplots(
        len(ids), 3,
        figsize=(12, 3.8*len(ids)),
        squeeze=False
    )

    for i, identifier in enumerate(ids):

        for j, group in enumerate(groups):

            coords = structures[
                (group, identifier)
            ]

            distance = cdist(coords, coords)

            sequence_separation = np.abs(
                np.arange(len(coords))[:, None]
                - np.arange(len(coords))[None, :]
            )

            contacts = (
                (distance < 8.0)
                & (sequence_separation >= 3)
            )

            ax = axes[i, j]

            ax.imshow(
                contacts,
                cmap="Greys",
                interpolation="nearest",
                origin="lower"
            )

            ax.set_title(
                f"{identifier}\n{group}"
            )

            ax.set_xlabel("Residue index")
            ax.set_ylabel("Residue index")

    fig.suptitle(
        "Cα contact maps: distance < 8 Å, "
        "sequence separation ≥ 3"
    )

    save_fig(fig, "04_contact_maps")


run("Contact map comparison", figure_contact_maps)


# ============================================================
# FIGURE 5: PAIRWISE DISTANCE MAPS
# ============================================================

def figure_distance_maps():

    groups = [
        "Raw generated",
        "Refined generated",
        "Refolded generated"
    ]

    ids = sorted([
        identifier
        for group, identifier in structures
        if group == "Raw generated"
        and all(
            (g, identifier) in structures
            for g in groups
        )
    ])[:3]

    assert len(ids) > 0

    fig, axes = plt.subplots(
        len(ids), 3,
        figsize=(12, 3.8*len(ids)),
        squeeze=False
    )

    for i, identifier in enumerate(ids):

        for j, group in enumerate(groups):

            coords = structures[
                (group, identifier)
            ]

            distances = cdist(
                coords, coords
            )

            ax = axes[i, j]

            image = ax.imshow(
                distances,
                cmap="magma",
                vmin=0,
                vmax=40,
                origin="lower"
            )

            ax.set_title(
                f"{identifier}\n{group}"
            )

            ax.set_xlabel("Residue index")
            ax.set_ylabel("Residue index")

            fig.colorbar(
                image,
                ax=ax,
                fraction=0.046,
                label="Cα distance (Å)"
            )

    save_fig(fig, "05_pairwise_distance_maps")


run("Pairwise distance maps", figure_distance_maps)


# ============================================================
# 4. AGGREGATE STRUCTURAL DESCRIPTORS
# ============================================================

structural_rows = []
bond_rows = []

for (group, identifier), coords in structures.items():

    centered = coords - coords.mean(axis=0)

    rg = np.sqrt(
        np.mean(
            np.sum(centered**2, axis=1)
        )
    )

    bonds = np.linalg.norm(
        np.diff(coords, axis=0),
        axis=1
    )

    distance = cdist(coords, coords)

    separation = np.abs(
        np.arange(len(coords))[:, None]
        - np.arange(len(coords))[None, :]
    )

    upper = np.triu(
        np.ones(distance.shape, dtype=bool),
        k=3
    )

    structural_rows.append({
        "Group": group,
        "ID": identifier,
        "Length": len(coords),
        "Radius_of_gyration_A": rg,
        "Mean_CA_distance_A": bonds.mean(),
        "SD_CA_distance_A": bonds.std(),
        "Valid_CA_fraction":
            np.mean((bonds >= 3.0) & (bonds <= 4.5)),
        "Maximum_CA_distance_A": distance.max(),
        "Mean_nonlocal_distance_A":
            distance[upper].mean(),
        "Nonlocal_contact_fraction":
            np.mean(distance[upper] < 8.0),
        "Nonlocal_CA_proximity_pairs":
            int(np.sum(distance[upper] < 3.0))
    })

    bond_rows.extend([
        {
            "Group": group,
            "ID": identifier,
            "Residue_index": i+1,
            "CA_distance_A": float(value)
        }
        for i, value in enumerate(bonds)
    ])

structural = pd.DataFrame(structural_rows)
bonds = pd.DataFrame(bond_rows)

structural.to_csv(
    TAB / "structural_descriptors.csv",
    index=False
)

bonds.to_csv(
    TAB / "consecutive_CA_distances.csv",
    index=False
)

groups = [
    g for g in COLORS
    if g in structural.Group.unique()
]


# ============================================================
# FIGURE 6: BACKBONE GEOMETRY DISTRIBUTIONS
# ============================================================

def figure_geometry():

    columns = [
        "Mean_CA_distance_A",
        "Valid_CA_fraction",
        "Radius_of_gyration_A",
        "Maximum_CA_distance_A",
        "Nonlocal_contact_fraction",
        "Nonlocal_CA_proximity_pairs"
    ]

    fig, axes = plt.subplots(
        2, 3, figsize=(16, 10)
    )

    for ax, column in zip(
        axes.ravel(), columns
    ):

        sns.boxplot(
            data=structural,
            x="Group",
            y=column,
            hue="Group",
            order=groups,
            palette=COLORS,
            legend=False,
            ax=ax
        )

        ax.tick_params(
            axis="x",
            rotation=25
        )

        ax.set_xlabel("")
        ax.set_ylabel(
            column.replace("_", " ")
        )

    fig.suptitle(
        "Comparative backbone structural descriptors"
    )

    save_fig(fig, "06_backbone_geometry")


run("Backbone geometry distributions", figure_geometry)


# ============================================================
# FIGURE 7: Cα BOND DISTANCE HISTOGRAM
# ============================================================

def figure_bond_distances():

    fig, ax = plt.subplots(figsize=(10, 6))

    bins = np.linspace(0, 12, 121)

    for group in groups:

        values = bonds.loc[
            bonds.Group.eq(group),
            "CA_distance_A"
        ].to_numpy()

        ax.hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            label=group,
            color=COLORS[group]
        )

    ax.axvline(
        3.8,
        linestyle="--",
        color="black",
        label="Approximate typical Cα spacing"
    )

    ax.set_xlabel(
        "Consecutive Cα distance (Å)"
    )

    ax.set_ylabel("Density")
    ax.legend(frameon=False)

    ax.set_title(
        "Distribution of consecutive backbone distances"
    )

    save_fig(fig, "07_CA_distance_distribution")

    # Explicitly report values outside the displayed range.

    bonds.assign(
        Outside_plot_range=(
            (bonds.CA_distance_A < 0)
            | (bonds.CA_distance_A > 12)
        )
    ).groupby("Group")[
        "Outside_plot_range"
    ].sum().to_csv(
        TAB / "bond_histogram_outside_range.csv"
    )


run("Cα bond distance histogram", figure_bond_distances)


# ============================================================
# FIGURE 8: STRUCTURAL COMPACTNESS VS LENGTH
# ============================================================

def figure_compactness():

    fig, ax = plt.subplots(figsize=(9, 6))

    for group in groups:

        subset = structural[
            structural.Group.eq(group)
        ]

        ax.scatter(
            subset.Length,
            subset.Radius_of_gyration_A,
            s=30,
            alpha=0.65,
            color=COLORS[group],
            label=group
        )

    ax.set_xlabel("Protein length (residues)")
    ax.set_ylabel("Radius of gyration (Å)")
    ax.legend(frameon=False)

    ax.set_title(
        "Protein size and structural compactness"
    )

    save_fig(fig, "08_length_vs_compactness")


run("Structural compactness", figure_compactness)


# ============================================================
# FIGURE 9: PAIRED REFINEMENT CHANGES
# ============================================================

def figure_paired_refinement():

    columns = [
        "Mean_CA_distance_A",
        "Valid_CA_fraction",
        "Radius_of_gyration_A",
        "Nonlocal_CA_proximity_pairs"
    ]

    raw = structural[
        structural.Group.eq("Raw generated")
    ].set_index("ID")

    refined = structural[
        structural.Group.eq("Refined generated")
    ].set_index("ID")

    ids = raw.index.intersection(refined.index)

    assert len(ids) > 0

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 10)
    )

    paired = []

    for ax, column in zip(
        axes.ravel(), columns
    ):

        a = raw.loc[ids, column]
        b = refined.loc[ids, column]

        for x, y in zip(a, b):

            ax.plot(
                [0, 1],
                [x, y],
                color="gray",
                alpha=0.18,
                linewidth=0.7
            )

        ax.plot(
            [0, 1],
            [a.mean(), b.mean()],
            color="#AA3377",
            marker="o",
            linewidth=3,
            label="Group mean"
        )

        ax.set_xticks(
            [0, 1],
            ["Raw", "Refined"]
        )

        ax.set_ylabel(
            column.replace("_", " ")
        )

        ax.legend(frameon=False)

        paired.append({
            "Metric": column,
            "Matched_proteins": len(ids),
            "Raw_mean": a.mean(),
            "Refined_mean": b.mean(),
            "Mean_paired_change": (b-a).mean()
        })

    pd.DataFrame(paired).to_csv(
        TAB / "paired_refinement_changes.csv",
        index=False
    )

    save_fig(fig, "09_paired_refinement_changes")


run("Paired refinement changes", figure_paired_refinement)


# ============================================================
# FIGURE 10: SECONDARY STRUCTURE COMPOSITION
# ============================================================

def figure_secondary_structure():

    df = pd.read_csv(
        T / "34C_secondary_structure.csv"
    )

    columns = [
        "helix_protein_mean_percent",
        "sheet_protein_mean_percent",
        "coil_protein_mean_percent"
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bottom = np.zeros(len(df))

    for column, label, color in zip(
        columns,
        ["Helix", "Sheet", "Coil"],
        ["#CC6677", "#4477AA", "#BBBBBB"]
    ):

        values = df[column].to_numpy()

        ax.bar(
            df.Group,
            values,
            bottom=bottom,
            label=label,
            color=color
        )

        for i, value in enumerate(values):

            if value > 4:

                ax.text(
                    i,
                    bottom[i] + value/2,
                    f"{value:.1f}%",
                    ha="center",
                    va="center"
                )

        bottom += values

    ax.set_ylim(0, 100)
    ax.set_ylabel("Mean residue composition (%)")
    ax.legend(frameon=False)

    ax.set_title(
        "DSSP secondary structure composition"
    )

    save_fig(fig, "10_secondary_structure")


run("Secondary structure", figure_secondary_structure)


# ============================================================
# FIGURE 11: RAMACHANDRAN QUALITY COMPARISON
# ============================================================

def figure_ramachandran_quality():

    df = pd.read_csv(
        T / "32E_seven_group_ramachandran.csv"
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    y = np.arange(len(df))
    left = np.zeros(len(df))

    for column, color in zip(
        ["Favored", "Allowed", "Outliers"],
        ["#228833", "#EECC66", "#CC6677"]
    ):

        values = df[column].to_numpy()

        ax.barh(
            y,
            values,
            left=left,
            color=color,
            label=column
        )

        for i, value in enumerate(values):

            if value >= 5:

                ax.text(
                    left[i]+value/2,
                    i,
                    f"{value:.1f}",
                    ha="center",
                    va="center"
                )

        left += values

    ax.set_yticks(
        y,
        df.Group.str.replace("_", " ")
    )

    ax.set_xlim(0, 100)
    ax.set_xlabel("Evaluated residues (%)")
    ax.invert_yaxis()
    ax.legend(frameon=False)

    save_fig(
        fig,
        "11_ramachandran_quality_comparison"
    )


run("Ramachandran quality", figure_ramachandran_quality)


# ============================================================
# FIGURE 12: STRUCTURAL AGREEMENT
# ============================================================

def figure_structural_agreement():

    df = pd.read_csv(
        T / "34C_predicted_structure_comparison.csv"
    )

    labels = df.Comparison.str.replace("_", " ")

    y = np.arange(len(df))

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 6)
    )

    axes[0].barh(
        y,
        df.Mean_CA_RMSD_A,
        xerr=df.SD_CA_RMSD_A,
        capsize=3
    )

    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean Cα RMSD ± SD (Å)")

    axes[1].barh(
        y,
        df.Mean_TM_score,
        xerr=df.SD_TM_score,
        capsize=3
    )

    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Mean TM-score ± SD")
    axes[1].set_xlim(0, 1.1)

    fig.suptitle(
        "Structural agreement across prediction "
        "and refinement protocols"
    )

    save_fig(fig, "12_structural_agreement")


run("Structural agreement", figure_structural_agreement)


# ============================================================
# FIGURE 13: DIFFUSION PERFORMANCE
# ============================================================

def figure_diffusion_performance():

    df = pd.read_csv(
        T / "34A_heldout_model_performance.csv"
    )

    noisy = df[
        df.protocol.str.match(
            r"^t\d+_integrated$"
        )
    ].copy()

    noisy["Timestep"] = (
        noisy.protocol.str.extract(
            r"^t(\d+)"
        )[0].astype(int)
    )

    noisy = noisy.sort_values("Timestep")

    assert len(noisy) > 0

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.5)
    )

    axes[0].plot(
        noisy.Timestep,
        noisy.accuracy*100,
        marker="o",
        linewidth=2
    )

    axes[0].set_xlabel("Diffusion timestep")
    axes[0].set_ylabel("Sequence recovery (%)")

    axes[1].plot(
        noisy.Timestep,
        noisy.perplexity,
        marker="o",
        linewidth=2
    )

    axes[1].set_xlabel("Diffusion timestep")
    axes[1].set_ylabel("Perplexity")

    fig.suptitle(
        "Held-out model performance at evaluated "
        "noise levels"
    )

    save_fig(fig, "13_diffusion_performance")


run("Diffusion performance", figure_diffusion_performance)


# ============================================================
# FIGURE 14: PROVISIONAL STRUCTURE CONFIDENCE
# ============================================================

def figure_confidence():

    df = pd.read_csv(
        T / "34C_corrected_plddt.csv"
    )

    columns = [
        "Pooled_pct_below_50",
        "Pooled_pct_50_to_70",
        "Pooled_pct_70_to_90",
        "Pooled_pct_ge90"
    ]

    labels = [
        "Below 50",
        "50–70",
        "70–90",
        "90 or higher"
    ]

    colors = [
        "#EE7733",
        "#EECC66",
        "#66CCEE",
        "#4477AA"
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bottom = np.zeros(len(df))

    for column, label, color in zip(
        columns, labels, colors
    ):

        values = df[column].to_numpy()

        ax.bar(
            df.Group,
            values,
            bottom=bottom,
            label=label,
            color=color
        )

        bottom += values

    ax.set_ylim(0, 100)
    ax.set_ylabel("Residues (%)")

    ax.set_title(
        "Provisional ESMFold confidence distribution\n"
        "Export-scale convention not independently verified"
    )

    ax.legend(frameon=False)

    save_fig(fig, "14_provisional_confidence")


run("Structure confidence", figure_confidence)


# ============================================================
# 5. STRUCTURAL STATISTICAL SUMMARY
# ============================================================

numeric = structural.select_dtypes(
    include=np.number
).columns.tolist()

summary = structural.groupby("Group")[
    numeric
].agg([
    "count",
    "mean",
    "std",
    "median"
])

summary.to_csv(
    TAB / "structural_statistical_summary.csv"
)

# ============================================================
# 6. FIGURE CAPTIONS AND LIMITATIONS
# ============================================================

captions = """
BIOGEODIFF — STRUCTURAL FIGURE CAPTIONS

01. Generated Cα backbone gallery.
Structures are selected using fixed identifier order,
not favorable structural quality.

02. Raw, refined and independently refolded structures.
The panels show corresponding protein identifiers.
The structures are centered for visualization but are
not necessarily rotationally aligned.

03. Natural human protein control gallery.
These are predicted structures, not experimental models.

04. Cα contact maps.
Contacts are defined by distances below 8 Å and
sequence separation of at least three residues.

05. Pairwise Cα distance maps.
The displayed distance scale is capped at 40 Å.

06. Backbone geometry distributions.
Each observation represents one available protein.

07. Consecutive Cα distance distributions.
The displayed histogram range is 0–12 Å.
Values outside the range are reported separately.

08. Protein length and radius of gyration.
Compactness alone does not establish correct folding.

09. Paired refinement changes.
Matched proteins are connected between raw and refined
conditions. Local geometry improvements do not
establish overall stereochemical improvements.

10. DSSP secondary structure composition.
Helix includes H, G and I assignments.
Sheet includes E and B assignments.
Remaining assignments are grouped as coil.

11. Independent Ramachandran quality assessment.
Evaluated-residue coverage differs across groups.

12. Structural agreement.
RMSD and TM-score are reported from existing
structural comparison results. Error bars are SD,
not confidence intervals.

13. Held-out diffusion performance.
Sequence recovery and perplexity are shown at the
evaluated noise levels. These are not generation
trajectory measurements.

14. Provisional structure confidence.
Absolute confidence values depend on verification
of the ESMFold export convention.

GENERAL LIMITATIONS

The backbone visualizations are Cα traces rather
than experimentally validated molecular structures.

The figures describe existing computational results.
No additional proteins were generated, optimized,
selected for biological activity or experimentally tested.

Docking affinity and redocking RMSD remain unavailable.
"""

(OUT / "figure_captions.txt").write_text(
    captions.strip(),
    encoding="utf-8"
)

# ============================================================
# 7. FINAL STATUS
# ============================================================

error_df = pd.DataFrame(
    errors,
    columns=["Task", "Error"]
)

error_df.to_csv(
    TAB / "errors.csv",
    index=False
)

status = {
    "expected_figures": 14,
    "completed_figures": len(completed),
    "figure_files_created_this_run":
        3*len(completed),
    "all_figures_completed":
        len(completed) == 14,
    "structures_loaded": len(structures),
    "expected_structures": 400,
    "all_expected_structures_loaded":
        len(structures) == 400,
    "structures_by_group":
        inventory.Group.value_counts().to_dict(),
    "errors": len(errors),
    "figure_resolution_DPI": 600,
    "new_proteins_generated": False,
    "new_model_training": False,
    "experimental_validation": False,
    "docking_completed": False,
    "completed_figure_names": completed,
    "output_directory": str(OUT)
}

(OUT / "FINAL_STATUS.json").write_text(
    json.dumps(status, indent=2, default=str)
)

print("\n" + "="*70)
print("ADVANCED STRUCTURAL VISUALIZATION COMPLETED")
print("="*70)

print(summary.round(4).to_string())

print("\nFINAL STATUS")
print(json.dumps(status, indent=2, default=str))

if errors:
    print("\nERRORS")
    print(error_df.to_string(index=False))

print("\nFigures:", FIG)
print("Tables:", TAB)
print("Captions:", OUT / "figure_captions.txt")