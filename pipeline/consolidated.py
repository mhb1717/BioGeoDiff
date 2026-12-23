# ============================================================
# BIOGEODIFF — FINAL CONSOLIDATED REVISION ANALYSIS
#
# 32E.5 : Structural figures and report
# 33D   : Combined property assessment
# 34A   : Model performance
# 34B   : Architecture and ablation figures
# 34C   : Final statistical tables
#
# No retraining, no new predictions, no manual upload
# ============================================================

from pathlib import Path
import json
import hashlib
import traceback
import shutil
import html
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import FancyBboxPatch

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

R = ROOT / "results"

OUT = R / "FINAL_MANUSCRIPT_ANALYSIS"

FIG = OUT / "figures"
TABLE = OUT / "tables"
REPORT = OUT / "reports"
AUDIT = OUT / "audit"

for p in [OUT, FIG, TABLE, REPORT, AUDIT]:
    p.mkdir(parents=True, exist_ok=True)

assert ROOT.exists()

DPI = 600

STATUS = {}
SOURCES = set()
FIGURES = []
TABLES = []

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": 150
})

C = {
    "generated": "#C44E52",
    "natural": "#4C72B0",
    "alphafold": "#2878B5",
    "esmfold": "#E18727",
    "xray": "#32936F",
    "favored": "#32936F",
    "allowed": "#E6B655",
    "outlier": "#C44E52",
    "integrated": "#8172B3"
}

print("=" * 70)
print("BIOGEODIFF — FINAL CONSOLIDATED REVISION ANALYSIS")
print("=" * 70)

# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def load_csv(path):
    path = Path(path)
    assert path.exists(), f"Missing CSV: {path}"
    data = pd.read_csv(path)
    assert not data.empty, f"Empty CSV: {path}"
    SOURCES.add(str(path))
    return data


def load_json(path):
    path = Path(path)
    assert path.exists(), f"Missing JSON: {path}"
    SOURCES.add(str(path))
    return json.loads(path.read_text())


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            data,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )
    tmp.replace(path)


def save_table(df, name):
    path = TABLE / f"{name}.csv"
    df.to_csv(path, index=False)
    TABLES.append(str(path))
    return path


def save_fig(fig, name):
    fig.tight_layout()

    for ext in ["png", "pdf", "svg"]:
        path = FIG / f"{name}.{ext}"

        fig.savefig(
            path,
            dpi=DPI,
            bbox_inches="tight",
            facecolor="white"
        )

        assert path.stat().st_size > 0

    FIGURES.append(name)
    plt.close(fig)
    print("Figure saved:", name)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def run_step(name, function):

    print("\n" + "=" * 70)
    print("RUNNING:", name)
    print("=" * 70)

    try:
        result = function()

        STATUS[name] = {
            "completed": True,
            "details": result
        }

        print(name, "COMPLETED")

    except Exception as error:

        STATUS[name] = {
            "completed": False,
            "error": repr(error)
        }

        (AUDIT / f"{name}_error.txt").write_text(
            traceback.format_exc()
        )

        print(name, "FAILED:", repr(error))

    write_json(
        OUT / "INTERMEDIATE_STATUS.json",
        STATUS
    )


def paired_plot(
    ax, a, b, ylabel,
    labels=("AlphaFold", "ESMFold")
):

    a = np.asarray(a)
    b = np.asarray(b)

    assert len(a) == len(b)

    for x, y in zip(a, b):
        ax.plot(
            [0, 1], [x, y],
            color="0.7",
            linewidth=0.8
        )

    ax.scatter(
        np.zeros(len(a)), a,
        color=C["alphafold"],
        s=35, zorder=3
    )

    ax.scatter(
        np.ones(len(b)), b,
        color=C["esmfold"],
        s=35, zorder=3
    )

    ax.set_xticks([0, 1], labels)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)


# ============================================================
# 3. STEP 32E.5 — STRUCTURAL VALIDATION
# ============================================================

def step32e5():

    base = R / "step32e_xray_reference"
    rama = base / "ramachandran"
    struct = base / "structural_comparison"

    s3 = load_json(
        rama / "STEP32E3_STATUS.json"
    )

    s4 = load_json(
        struct / "STEP32E4_STATUS.json"
    )

    assert s3["completed"]
    assert s3["successful_structures"] == 36

    assert s4["completed"]
    assert s4["successful_comparisons"] == 24

    refs = load_csv(
        base / "verified_xray_references.csv"
    )

    rs = load_csv(rama / "summary.csv")

    rm = load_csv(
        rama / "matched_classification_summary.csv"
    )

    residues = load_csv(
        rama / "matched_residues.csv"
    )

    ss = load_csv(struct / "summary.csv")

    sp = load_csv(struct / "per_protein.csv")

    sr = load_csv(
        struct / "per_residue_deviations.csv"
    )

    paired = load_csv(
        struct / "paired_comparison.csv"
    )

    stats = load_json(
        struct / "paired_statistics.json"
    )

    assert len(refs) == 12
    assert len(sp) == 24
    assert len(paired) == 12

    assert len(residues) == s3["matched_positions"]
    assert len(sr) == s4["total_residue_comparisons"]

    save_table(refs, "32E_verified_xray_references")
    save_table(rs, "32E_experimental_ramachandran")
    save_table(rm, "32E_matched_ramachandran")
    save_table(ss, "32E_structural_accuracy")
    save_table(paired, "32E_paired_comparison")

    save_table(
        pd.DataFrame([
            {"Metric": k, **v}
            for k, v in stats.items()
        ]),
        "32E_paired_statistics"
    )

    # --------------------------------------------------------
    # A. Matched Ramachandran distributions
    # --------------------------------------------------------

    groups = [
        ("experimental_xray", "X-ray"),
        ("matched_alphafold", "AlphaFold"),
        ("matched_esmfold", "ESMFold")
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4.3),
        sharex=True,
        sharey=True
    )

    for ax, (group, label) in zip(axes, groups):

        phi = residues[group + "_phi"].to_numpy()
        psi = residues[group + "_psi"].to_numpy()

        cls = (
            residues[group + "_classification"]
            .astype(str).str.lower().str.strip()
        )

        assert np.isfinite(phi).all()
        assert np.isfinite(psi).all()

        assert cls.isin([
            "favored", "allowed", "outlier"
        ]).all()

        for category in [
            "favored", "allowed", "outlier"
        ]:

            mask = cls == category

            ax.scatter(
                phi[mask], psi[mask],
                s=7 if category == "favored" else 14,
                alpha=0.4 if category == "favored" else 0.85,
                color=C[category],
                linewidths=0,
                label=category.capitalize(),
                rasterized=True
            )

        ax.set_xlim(-180, 180)
        ax.set_ylim(-180, 180)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_yticks([-180, -90, 0, 90, 180])
        ax.set_aspect("equal")
        ax.set_xlabel("Phi (degrees)")

        ax.set_title(
            f"{label}\n"
            f"Favored: {100*(cls=='favored').mean():.2f}%"
        )

    axes[0].set_ylabel("Psi (degrees)")
    axes[-1].legend(loc="upper right")

    save_fig(fig, "32E_A_matched_ramachandran")

    # --------------------------------------------------------
    # B. Matched stereochemical classification
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 4))

    m = rm.set_index("Group").loc[
        [g for g, _ in groups]
    ]

    left = np.zeros(len(m))

    for column, category in [
        ("Favored_pct", "favored"),
        ("Allowed_pct", "allowed"),
        ("Outlier_pct", "outlier")
    ]:

        values = m[column].to_numpy()

        ax.barh(
            np.arange(len(m)),
            values,
            left=left,
            color=C[category],
            label=category.capitalize()
        )

        left += values

    ax.set_yticks(
        np.arange(len(m)),
        [label for _, label in groups]
    )

    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Matched residues (%)")
    ax.legend(ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, -0.3))

    save_fig(fig, "32E_B_matched_classification")

    # --------------------------------------------------------
    # C. RMSD and fixed TM-score
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1, 2, figsize=(9, 4.5)
    )

    paired_plot(
        axes[0],
        paired.AlphaFold_RMSD_A,
        paired.ESMFold_RMSD_A,
        "Cα RMSD against X-ray (Å)"
    )

    axes[0].set_title("Experimental accuracy")

    paired_plot(
        axes[1],
        paired.AlphaFold_fixed_TM,
        paired.ESMFold_fixed_TM,
        "Fixed-superposition TM-score"
    )

    axes[1].set_ylim(0, 1.04)
    axes[1].set_title("Structural similarity")

    save_fig(fig, "32E_C_RMSD_TM")

    # --------------------------------------------------------
    # D. GDT metrics
    # --------------------------------------------------------

    a = sp[
        sp.Group == "AlphaFold_vs_Xray"
    ].set_index("Accession")

    e = sp[
        sp.Group == "ESMFold_vs_Xray"
    ].set_index("Accession")

    ids = sorted(set(a.index) & set(e.index))
    assert len(ids) == 12

    fig, axes = plt.subplots(
        1, 2, figsize=(9, 4.5)
    )

    for ax, metric, title in [
        (
            axes[0],
            "Fixed_GDT_TS_matched_pct",
            "Fixed GDT-TS"
        ),
        (
            axes[1],
            "Fixed_GDT_HA_matched_pct",
            "Fixed GDT-HA"
        )
    ]:

        paired_plot(
            ax,
            a.loc[ids, metric],
            e.loc[ids, metric],
            "Score (%)"
        )

        ax.set_ylim(0, 104)
        ax.set_title(title)

    save_fig(fig, "32E_D_fixed_GDT")

    # --------------------------------------------------------
    # E. Residue deviation distributions
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for group, label, color in [
        (
            "AlphaFold_vs_Xray",
            "AlphaFold",
            C["alphafold"]
        ),
        (
            "ESMFold_vs_Xray",
            "ESMFold",
            C["esmfold"]
        )
    ]:

        v = np.sort(
            sr.loc[
                sr.Group == group,
                "CA_deviation_A"
            ].to_numpy()
        )

        ax.step(
            v,
            100*np.arange(1, len(v)+1)/len(v),
            where="post",
            label=label,
            color=color,
            linewidth=1.7
        )

    ax.set_xlabel("Cα deviation (Å)")
    ax.set_ylabel("Cumulative residues (%)")
    ax.legend()
    ax.grid(alpha=0.2)

    save_fig(fig, "32E_E_residue_deviations")

    # --------------------------------------------------------
    # F. Experimental reference quality
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5)
    )

    ordered = refs.sort_values("Resolution_A")
    y = np.arange(len(ordered))

    axes[0].barh(
        y, ordered.Resolution_A,
        color=C["xray"]
    )

    axes[0].set_yticks(
        y,
        ordered.Accession + " (" +
        ordered.PDB_ID + ")"
    )

    axes[0].invert_yaxis()
    axes[0].set_xlabel("Resolution (Å)")

    axes[1].barh(
        y-0.17,
        100*ordered.Sequence_identity,
        height=0.3,
        color=C["alphafold"],
        label="Identity"
    )

    axes[1].barh(
        y+0.17,
        100*ordered.Resolved_reference_coverage,
        height=0.3,
        color=C["xray"],
        label="Coverage"
    )

    axes[1].set_yticks(y, ordered.Accession)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 105)
    axes[1].set_xlabel("Percentage")
    axes[1].legend()

    save_fig(fig, "32E_F_reference_quality")

    # --------------------------------------------------------
    # G. Preserve previous four-group Ramachandran results
    # --------------------------------------------------------

    old_dir = R / "step32b_fix_ramachandran"

    old_summary = None

    for path in sorted(old_dir.glob("*summary*.csv")):

        candidate = pd.read_csv(path)

        if "Group" not in candidate.columns:
            continue

        if len(candidate) != 4:
            continue

        expected = {
            "raw_generated",
            "refined_generated",
            "refolded_generated",
            "refolded_natural"
        }

        if set(candidate.Group) == expected:

            old_summary = candidate
            SOURCES.add(str(path))
            break

    previous_rama_included = old_summary is not None

    if previous_rama_included:

        save_table(
            old_summary,
            "32B_generated_natural_ramachandran"
        )

        def get_pct(df, category):

            candidates = [
                f"Pooled_{category}_pct",
                f"Pooled_{category}_percent",
                f"{category.capitalize()}_pooled_pct"
            ]

            for column in candidates:
                if column in df.columns:
                    return df[column].to_numpy()

            raise KeyError(
                f"Missing pooled {category} column"
            )

        try:

            old = pd.DataFrame({
                "Group": old_summary.Group,
                "Favored": get_pct(old_summary, "favored"),
                "Allowed": get_pct(old_summary, "allowed"),
                "Outliers": get_pct(old_summary, "outlier")
            })

            new = pd.DataFrame({
                "Group": rs.Group,
                "Favored": rs.Pooled_favored_pct,
                "Allowed": rs.Pooled_allowed_pct,
                "Outliers": rs.Pooled_outlier_pct
            })

            combined = pd.concat(
                [old, new], ignore_index=True
            )

            assert np.allclose(
                combined[
                    ["Favored", "Allowed", "Outliers"]
                ].sum(axis=1),
                100,
                atol=0.1
            )

            save_table(
                combined,
                "32E_seven_group_ramachandran"
            )

            fig, ax = plt.subplots(
                figsize=(10, 5.5)
            )

            left = np.zeros(len(combined))

            for column, category in [
                ("Favored", "favored"),
                ("Allowed", "allowed"),
                ("Outliers", "outlier")
            ]:

                v = combined[column].to_numpy()

                ax.barh(
                    np.arange(len(combined)),
                    v,
                    left=left,
                    color=C[category],
                    label=column
                )

                left += v

            ax.set_yticks(
                np.arange(len(combined)),
                combined.Group.str.replace("_", " ")
            )

            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xlabel("Pooled residue percentage")
            ax.legend(ncol=3)

            save_fig(
                fig,
                "32E_G_all_structural_groups"
            )

        except KeyError as error:

            print(
                "Seven-group figure unavailable:",
                error
            )

    # --------------------------------------------------------
    # H. Structural report
    # --------------------------------------------------------

    report = f"""
# Experimental structural validation

Experimental references: {len(refs)}

Mean resolution: {refs.Resolution_A.mean():.3f} Å

Mean sequence identity:
{100*refs.Sequence_identity.mean():.3f}%

Mean resolved coverage:
{100*refs.Resolved_reference_coverage.mean():.3f}%

Experimental structural comparisons: {len(sp)}

Matched Ramachandran positions: {len(residues)}

Residue-level structural comparisons: {len(sr)}

## Interpretation

The experimental comparison concerns selected
natural proteins, not generated proteins.

The fixed TM-score and GDT measurements use
Kabsch superposition with fixed residue correspondence.

They are not optimized TM-align or LGA scores.

The reference subset is small and potential
predictor training-set overlap remains unverified.

Generated and natural Ramachandran groups have
different evaluation coverage.
"""

    (REPORT / "32E_structural_report.md").write_text(
        report.strip()
    )

    print("\nEXPERIMENTAL STRUCTURAL SUMMARY")
    print(ss.round(6).to_string(index=False))

    return {
        "experimental_proteins": len(refs),
        "comparisons": len(sp),
        "matched_ramachandran_positions": len(residues),
        "previous_ramachandran_table_included":
            previous_rama_included,
        "generated_experimental_validation": False
    }


# ============================================================
# 4. STEP 33D — CORRECTED PROPERTY ASSESSMENT
# ============================================================

def step33d():

    prop = (
        R / "step33a_properties"
        / "19e60abcdc44df355d49"
    )

    tox = (
        R / "step33b7_toxicity"
        / "503f81fd26298aed1d33"
    )

    ps = load_json(prop / "status.json")

    # Exact completion filename from original source.
    ts = load_json(
        tox / "STEP33B7_COMPLETE.json"
    )

    assert ps["completed"]
    assert ts["completed"]
    assert ps["count"] == 200
    assert ts["count"] == 200

    p = load_csv(prop / "summary.csv")

    # Existing aggregate toxicity summary only.
    t = load_csv(tox / "summary.csv")

    p = p.copy()
    p["Group"] = p.Group.str.lower()

    assert set(p.Group) == {
        "generated", "natural"
    }

    assert p.N.eq(100).all()
    assert len(p) == 24

    assert p.mean_probability.between(
        0, 1
    ).all()

    assert not p.duplicated(
        ["Task", "Group"]
    ).any()

    t = t.loc[
        t.scope == "all"
    ].copy()

    t["Group"] = t.Group.str.lower()

    assert len(t) == 2
    assert t.n.eq(100).all()

    assert set(t.Group) == {
        "generated", "natural"
    }

    assert t.mean_probability.between(
        0, 1
    ).all()

    save_table(
        p,
        "33D_property_summary"
    )

    save_table(
        t,
        "33D_aggregate_classifier_summary"
    )

    pivot = p.pivot(
        index="Task",
        columns="Group",
        values="mean_probability"
    ).reset_index()

    pivot["Measurement"] = (
        "Predicted probability"
    )

    classifier = pd.DataFrame([{
        "Task": "Toxicity classifier positive class",
        "generated": float(
            t.loc[
                t.Group == "generated",
                "mean_probability"
            ].iloc[0]
        ),
        "natural": float(
            t.loc[
                t.Group == "natural",
                "mean_probability"
            ].iloc[0]
        ),
        "Measurement":
            "Aggregate classifier output; "
            "label semantics unverified"
    }])

    missing = pd.DataFrame([{
        "Task": "Docking affinity",
        "generated": np.nan,
        "natural": np.nan,
        "Measurement":
            "Unavailable: verified inputs missing"
    }])

    combined = pd.concat(
        [pivot, classifier, missing],
        ignore_index=True
    )

    save_table(
        combined,
        "33D_combined_property_assessment"
    )

    # --------------------------------------------------------
    # A. Localization probabilities
    # --------------------------------------------------------

    loc = pivot[
        pivot.Task.str.startswith("loc_")
    ].copy()

    fig, ax = plt.subplots(figsize=(9, 5.5))

    y = np.arange(len(loc))

    ax.barh(
        y-0.17,
        loc.generated,
        height=0.32,
        color=C["generated"],
        label="Generated"
    )

    ax.barh(
        y+0.17,
        loc.natural,
        height=0.32,
        color=C["natural"],
        label="Natural"
    )

    ax.set_yticks(
        y,
        loc.Task.str.replace(
            "loc_", "", regex=False
        ).str.replace("_", " ").str.title()
    )

    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.legend()

    save_fig(fig, "33D_A_localization")

    # --------------------------------------------------------
    # B. Combined descriptive property figure
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2, 2, figsize=(9, 7)
    )

    tasks = [
        "Solubility",
        "Usability",
        "membrane_association"
    ]

    for ax, task in zip(axes.flat, tasks):

        row = pivot.loc[
            pivot.Task.str.lower() == task.lower()
        ].iloc[0]

        values = [
            row.generated,
            row.natural
        ]

        ax.bar(
            ["Generated", "Natural"],
            values,
            color=[
                C["generated"],
                C["natural"]
            ],
            width=0.55
        )

        for i, value in enumerate(values):
            ax.text(
                i, value+0.025,
                f"{value:.3f}",
                ha="center"
            )

        ax.set_ylim(0, 1)
        ax.set_ylabel("Mean predicted probability")
        ax.set_title(
            task.replace("_", " ").title()
        )

    ax = axes[1, 1]

    values = [
        classifier.generated.iloc[0],
        classifier.natural.iloc[0]
    ]

    ax.bar(
        ["Generated", "Natural"],
        values,
        color=[
            C["generated"],
            C["natural"]
        ],
        width=0.55
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean positive-class probability")
    ax.set_title("Toxicity classifier*")

    fig.text(
        0.5, 0.005,
        "* Class semantics and generated-protein "
        "calibration unverified.\n"
        "Docking affinity unavailable.",
        ha="center",
        fontsize=9
    )

    fig.subplots_adjust(bottom=0.13)

    save_fig(
        fig,
        "33D_B_combined_properties"
    )

    (REPORT / "33D_property_report.md").write_text(
        """
# Computational property assessment

The assessment uses existing predictions for
100 generated proteins and 100 natural controls.

Localization is multilabel, and its probabilities
are not expected to sum to 100%.

Solubility and usability are separate tasks.

The toxicity-classifier results are aggregate
positive-class probabilities. Original label
semantics and calibration on generated proteins
remain unverified.

Natural controls originate from generative training.

No experimental safety or functional validation
is established.

Docking affinity and redocking RMSD are unavailable.

No candidate ranking or composite suitability
score was calculated.
""".strip()
    )

    print("\nCOMBINED PROPERTY ASSESSMENT")
    print(combined.round(6).to_string(index=False))

    return {
        "generated_proteins": 100,
        "natural_controls": 100,
        "property_tasks": p.Task.nunique(),
        "aggregate_classifier_available": True,
        "toxicity_label_semantics_verified": False,
        "docking_available": False
    }


# ============================================================
# 5. FIND VERIFIED INTEGRATED V6 RESULTS
# ============================================================

def find_integrated_results():

    base = R / "step29_integrated"

    matches = []

    for path in sorted(base.glob("*/status.json")):

        status = json.loads(path.read_text())

        if (
            status.get("test_complete") is True
            and status.get("checkpoint_epoch") == 4
            and status.get("proteins") == 1252
            and status.get("residues") == 314810
        ):

            matches.append(path.parent)

    assert len(matches) == 1, (
        f"Expected one verified integrated V6 result, "
        f"found {len(matches)}"
    )

    return matches[0]


# ============================================================
# 6. STEP 34A — CONSOLIDATED MODEL PERFORMANCE
# ============================================================

def step34a():

    source = find_integrated_results()

    status = load_json(source / "status.json")
    metrics = load_csv(source / "metrics.csv")

    assert metrics.protocol.is_unique

    assert metrics.accuracy.between(0, 1).all()
    assert (metrics.perplexity >= 1).all()

    metrics["Accuracy_pct"] = (
        100*metrics.accuracy
    )

    metrics["Proteins"] = status["proteins"]
    metrics["Residues"] = status["residues"]

    labels = {
        "esm_native": "ESM-IF1 native",
        "geo_native": "BioGeoDiff geometry",
        "integrated_native": "Integrated native",
        "esm_reconstructed": "ESM-IF1 reconstructed",
        "integrated_reconstructed":
            "Integrated reconstructed"
    }

    metrics["Model"] = (
        metrics.protocol.map(labels)
        .fillna(metrics.protocol)
    )

    save_table(
        metrics,
        "34A_heldout_model_performance"
    )

    # --------------------------------------------------------
    # ProteinMPNN benchmark recovery
    # --------------------------------------------------------

    mpnn = None

    for folder in sorted(R.glob("*23*")):

        for path in folder.rglob("*.json"):

            try:
                data = json.loads(path.read_text())

                if (
                    isinstance(data, dict)
                    and "teacher_forced_accuracy" in data
                    and "teacher_forced_perplexity" in data
                ):

                    mpnn = data
                    SOURCES.add(str(path))
                    break

            except Exception:
                continue

        if mpnn is not None:
            break

    if mpnn is not None:

        mpnn_table = pd.DataFrame([{
            "Model": "ProteinMPNN",
            "Accuracy_pct":
                100*mpnn["teacher_forced_accuracy"],
            "perplexity":
                mpnn["teacher_forced_perplexity"],
            "Protocol":
                "Clean-backbone teacher-forced",
            "Pretraining_overlap_unknown": True
        }])

        save_table(
            mpnn_table,
            "34A_ProteinMPNN_benchmark"
        )

    else:

        print(
            "ProteinMPNN summary not recovered "
            "automatically; no value substituted."
        )

    # --------------------------------------------------------
    # Benchmark figure
    # --------------------------------------------------------

    plot = metrics.copy()

    if mpnn is not None:

        plot = pd.concat([
            plot,
            pd.DataFrame([{
                "Model": "ProteinMPNN",
                "Accuracy_pct":
                    100*mpnn["teacher_forced_accuracy"],
                "perplexity":
                    mpnn["teacher_forced_perplexity"]
            }])
        ], ignore_index=True)

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    y = np.arange(len(plot))

    colors = [
        C["integrated"]
        if "Integrated" in name
        else C["natural"]
        for name in plot.Model
    ]

    axes[0].barh(
        y, plot.Accuracy_pct,
        color=colors
    )

    axes[0].set_yticks(y, plot.Model)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Teacher-forced recovery (%)")

    axes[1].barh(
        y, plot.perplexity,
        color=colors
    )

    axes[1].set_yticks(y, plot.Model)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Perplexity")

    save_fig(
        fig,
        "34A_A_model_benchmark"
    )

    # --------------------------------------------------------
    # Training history
    # --------------------------------------------------------

    ck = (
        ROOT / "checkpoints/integrated_v6"
        / "fdda4a49cef1faecdf89"
    )

    history = load_csv(ck / "history.csv")

    save_table(
        history,
        "34A_integrated_training_history"
    )

    numeric = [
        column for column in history.columns
        if column != "epoch"
        and pd.api.types.is_numeric_dtype(
            history[column]
        )
    ]

    selected = [
        column for column in numeric
        if any(
            token in column.lower()
            for token in [
                "acc", "ppl", "rmse", "mse"
            ]
        )
    ]

    for column in selected:

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        ax.plot(
            history.epoch,
            history[column],
            marker="o",
            color=C["integrated"]
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(column.replace("_", " "))
        ax.set_title(
            column.replace("_", " ").title()
        )

        ax.grid(alpha=0.2)

        save_fig(
            fig,
            f"34A_history_{column}"
        )

    # --------------------------------------------------------
    # Geometry diffusion evaluation
    # --------------------------------------------------------

    geometry = status.get("geometry")

    if isinstance(geometry, list):

        save_table(
            pd.DataFrame(geometry),
            "34A_diffusion_geometry_metrics"
        )

    elif isinstance(geometry, dict):

        write_json(
            REPORT / "34A_diffusion_geometry_metrics.json",
            geometry
        )

    print("\nHELD-OUT MODEL PERFORMANCE")
    print(metrics.round(6).to_string(index=False))

    return {
        "heldout_proteins": status["proteins"],
        "heldout_residues": status["residues"],
        "selected_checkpoint_epoch": 4,
        "protocols": len(metrics),
        "ProteinMPNN_recovered": mpnn is not None,
        "teacher_forced": True,
        "de_novo_equivalence_claimed": False
    }


# ============================================================
# 7. STEP 34B — ARCHITECTURE AND ABLATION
# ============================================================

def step34b():

    source = find_integrated_results()

    ablation = (
        R / "step31_ablation" / source.name
    )

    status = load_json(
        ablation / "status.json"
    )

    assert status["completed"]
    assert status["inference_ablation_only"]

    component = load_csv(
        ablation / "component_metrics.csv"
    )

    contrasts = load_csv(
        ablation / "paired_contrasts.csv"
    )

    save_table(
        component,
        "34B_component_metrics"
    )

    save_table(
        contrasts,
        "34B_paired_ablation_contrasts"
    )

    # --------------------------------------------------------
    # A. Accuracy with cluster-bootstrap intervals
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    y = np.arange(len(component))

    mean = 100*component.accuracy

    lower = 100*component.accuracy_ci_low
    upper = 100*component.accuracy_ci_high

    ax.errorbar(
        mean, y,
        xerr=[
            np.maximum(0, mean-lower),
            np.maximum(0, upper-mean)
        ],
        fmt="o",
        color=C["integrated"],
        capsize=4
    )

    ax.set_yticks(
        y,
        component.protocol.str.replace("_", " ")
    )

    ax.invert_yaxis()
    ax.set_xlabel("Recovery (%) with 95% CI")
    ax.grid(axis="x", alpha=0.2)

    save_fig(
        fig,
        "34B_A_component_accuracy"
    )

    # --------------------------------------------------------
    # B. Paired ablation contrasts
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    y = np.arange(len(contrasts))

    mean = contrasts.accuracy_delta_pp

    ax.errorbar(
        mean, y,
        xerr=[
            np.maximum(
                0, mean-contrasts.delta_ci_low
            ),
            np.maximum(
                0, contrasts.delta_ci_high-mean
            )
        ],
        fmt="o",
        color=C["integrated"],
        capsize=4
    )

    labels = [
        a.replace("_", " ") + "\nvs " +
        b.replace("_", " ")
        for a, b in zip(
            contrasts.model,
            contrasts.reference
        )
    ]

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlabel(
        "Recovery difference (percentage points)"
    )

    ax.grid(axis="x", alpha=0.2)

    save_fig(
        fig,
        "34B_B_ablation_contrasts"
    )

    # --------------------------------------------------------
    # C. Actual integrated V6 architecture
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(14, 8)
    )

    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")

    def box(x, y, w, h, text, color):

        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08",
            facecolor=color,
            edgecolor="#34495E",
            linewidth=1.2
        )

        ax.add_patch(patch)

        ax.text(
            x+w/2,
            y+h/2,
            text,
            ha="center",
            va="center",
            fontsize=10
        )

    def arrow(x1, y1, x2, y2):

        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "->",
                "linewidth": 1.4,
                "color": "#34495E"
            }
        )

    box(
        0.4, 6.2, 3.5, 1.0,
        "Sequence tokens + Cα geometry\n"
        "Diffusion timestep / observed conditions",
        "#DCEAF7"
    )

    box(
        0.4, 4.3, 3.5, 1.1,
        "BioGeoDiff geometry branch\n"
        "EGNN + Transformer\n"
        "Hidden dimension: 256",
        "#DDE9F2"
    )

    box(
        0.4, 2.5, 3.5, 1.0,
        "Geometry sequence logits\n"
        "20 amino-acid classes",
        "#DDE9F2"
    )

    box(
        5.2, 6.2, 3.5, 1.0,
        "Cα backbone coordinates",
        "#E5F1E4"
    )

    box(
        5.2, 4.3, 3.5, 1.1,
        "Local equivariant reconstruction\n"
        "MLP: 3 → 64 → 6\n"
        "N, Cα, C backbone",
        "#E5F1E4"
    )

    box(
        10.0, 4.3, 3.5, 1.1,
        "Native N, Cα, C backbone\n"
        "Alternative evaluation input",
        "#F5E9D6"
    )

    box(
        5.2, 2.5, 3.5, 1.0,
        "Frozen fine-tuned ESM-IF1\n"
        "Inverse-folding logits",
        "#E5F1E4"
    )

    box(
        4.3, 0.6, 5.3, 1.0,
        "Residual logit fusion\n"
        "ESM logits + MLP(concatenated logits)\n"
        "40 → 128 → 20",
        "#E8E0F4"
    )

    arrow(2.15, 6.2, 2.15, 5.4)
    arrow(2.15, 4.3, 2.15, 3.5)

    arrow(6.95, 6.2, 6.95, 5.4)
    arrow(6.95, 4.3, 6.95, 3.5)

    arrow(10.0, 4.6, 8.7, 3.2)

    arrow(2.15, 2.5, 4.8, 1.6)
    arrow(6.95, 2.5, 6.95, 1.6)

    ax.set_title(
        "Integrated BioGeoDiff V6 architecture\n"
        "Sequence prediction pathways",
        fontsize=15
    )

    save_fig(
        fig,
        "34B_C_integrated_architecture"
    )

    (REPORT / "34B_ablation_report.md").write_text(
        """
# Architecture and ablation

The integrated model combines the BioGeoDiff
geometry branch, local equivariant backbone
reconstruction and a frozen fine-tuned ESM-IF1
inverse-folding branch through residual logit fusion.

The architecture figure represents the sequence
prediction pathways, not every internal layer
or the complete diffusion training algorithm.

Ablation comparisons use inference-time component
outputs from the same held-out proteins.

They are not independently retrained EGNN-only
or Transformer-only ablation experiments.

Confidence intervals were obtained using the
existing cluster-bootstrap analysis.
""".strip()
    )

    print("\nABLATION CONTRASTS")
    print(contrasts.round(6).to_string(index=False))

    return {
        "component_protocols": len(component),
        "paired_contrasts": len(contrasts),
        "architecture_figure_completed": True,
        "inference_ablation_only": True,
        "retrained_architecture_ablation": False
    }


# ============================================================
# 8. STEP 34C — FINAL STATISTICAL TABLES
# ============================================================

def step34c():

    # Explicitly preserve successful source reports.
    # Do not substitute missing results.

    dataset_reports = [
        "dataset_statistics.json",
        "structure_statistics.json",
        "heterogeneous_dataset_statistics.json",
        "homology_split_statistics.json",
        "biophysical_dataset_statistics.json",
        "esm2_embedding_statistics.json",
        "final_dataset_statistics.json"
    ]

    rows = []

    for filename in dataset_reports:

        path = ROOT / "reports" / filename

        if not path.exists():

            rows.append({
                "Source": filename,
                "Metric": "Source available",
                "Value": False
            })

            continue

        data = load_json(path)

        for key, value in data.items():

            if isinstance(
                value,
                (str, int, float, bool)
            ):

                rows.append({
                    "Source": filename,
                    "Metric": key,
                    "Value": value
                })

    save_table(
        pd.DataFrame(rows),
        "34C_dataset_statistics"
    )

    # --------------------------------------------------------
    # Recover additional completed validation tables
    # --------------------------------------------------------

    additional = [
        (
            R / "step32d_structural_comparison"
            / "summary.csv",
            "34C_predicted_structure_comparison"
        ),
        (
            R / "step32a_fix_plddt"
            / "summary_corrected.csv",
            "34C_corrected_plddt"
        ),
        (
            R / "step32c_dssp"
            / "e5320b32d64a54ad270b"
            / "summary.csv",
            "34C_secondary_structure"
        ),
        (
            R / "step30b_refinement"
            / "ceb2ac0cb6dcb7c6b620"
            / "summary.csv",
            "34C_refinement_geometry"
        )
    ]

    recovered = []

    for path, name in additional:

        if path.exists():

            data = load_csv(path)
            save_table(data, name)

            recovered.append(name)

        else:

            print("Optional source unavailable:", path)

    # --------------------------------------------------------
    # Final limitations table
    # --------------------------------------------------------

    limitations = pd.DataFrame([
        {
            "Component": "Experimental reference",
            "Limitation":
                "Selected subset of 12 natural proteins"
        },
        {
            "Component": "Generated structures",
            "Limitation":
                "Poor stereochemical quality remains"
        },
        {
            "Component": "Refinement",
            "Limitation":
                "Improved local bond geometry does not "
                "establish improved torsional quality"
        },
        {
            "Component": "pLDDT",
            "Limitation":
                "Export scale correction requires "
                "independent convention verification"
        },
        {
            "Component": "Inverse folding",
            "Limitation":
                "Teacher-forced recovery is not "
                "de novo generation performance"
        },
        {
            "Component": "Ablation",
            "Limitation":
                "Inference comparison, not separately "
                "retrained architectural variants"
        },
        {
            "Component": "Natural controls",
            "Limitation":
                "Selected from generative training data"
        },
        {
            "Component": "Toxicity classifier",
            "Limitation":
                "Label semantics and generated-protein "
                "calibration unverified"
        },
        {
            "Component": "Docking",
            "Limitation":
                "Verified receptor, ligand, native pose "
                "and pocket inputs unavailable"
        },
        {
            "Component": "Experimental function",
            "Limitation":
                "No direct experimental validation "
                "of generated proteins"
        }
    ])

    save_table(
        limitations,
        "34C_scientific_limitations"
    )

    return {
        "additional_validation_tables": recovered,
        "limitations_documented": len(limitations),
        "missing_results_imputed": False
    }


# ============================================================
# 9. EXECUTE ALL FIVE MAJOR STEPS
# ============================================================

run_step("32E5", step32e5)

run_step("33D", step33d)

run_step("34A", step34a)

run_step("34B", step34b)

run_step("34C", step34c)

# ============================================================
# 10. SOURCE PROVENANCE
# ============================================================

provenance = []

for path in sorted(SOURCES):

    p = Path(path)

    provenance.append({
        "Source": str(p),
        "SHA256": sha256(p),
        "Size_bytes": p.stat().st_size
    })

save_table(
    pd.DataFrame(provenance),
    "FINAL_source_provenance"
)

# ============================================================
# 11. FIGURE MANIFEST
# ============================================================

figure_manifest = []

for name in FIGURES:

    record = {"Figure": name}

    for ext in ["png", "pdf", "svg"]:

        path = FIG / f"{name}.{ext}"

        assert path.exists()
        assert path.stat().st_size > 0

        record[ext.upper()] = str(path)

    figure_manifest.append(record)

save_table(
    pd.DataFrame(figure_manifest),
    "FINAL_figure_manifest"
)

# ============================================================
# 12. FINAL STATUS TABLE
# ============================================================

step_names = {
    "32E5": "Structural validation figures",
    "33D": "Combined property assessment",
    "34A": "Consolidated model performance",
    "34B": "Architecture and ablation",
    "34C": "Final statistical tables"
}

status_rows = []

for key, result in STATUS.items():

    status_rows.append({
        "Step": key,
        "Task": step_names[key],
        "Status":
            "Completed"
            if result["completed"]
            else "Requires correction",
        "Error": result.get("error", "")
    })

status_df = pd.DataFrame(status_rows)

save_table(
    status_df,
    "FINAL_revision_status"
)

# ============================================================
# 13. CONSOLIDATED HTML REPORT
# ============================================================

parts = [
    """<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>BioGeoDiff Final Revision Analysis</title>
<style>
body {
    font-family: Arial, sans-serif;
    max-width: 1200px;
    margin: 40px auto;
    padding: 20px;
    color: #222;
}
h1,h2,h3 {color:#18364A;}
table {
    border-collapse: collapse;
    width: 100%;
    font-size: 12px;
}
td,th {
    border-bottom: 1px solid #ddd;
    padding: 8px;
    text-align: left;
}
th {background:#edf2f5;}
img {max-width:100%; height:auto;}
pre {white-space:pre-wrap;}
</style>
</head>
<body>
<h1>BioGeoDiff — Final revision analysis</h1>
<h2>Execution status</h2>
""",
    status_df.to_html(index=False)
]

for path in sorted(REPORT.glob("*.md")):

    parts.append(
        "<h2>" + html.escape(path.stem) + "</h2>"
    )

    parts.append(
        "<pre>" +
        html.escape(path.read_text()) +
        "</pre>"
    )

parts.append("<h2>Figures</h2>")

for name in FIGURES:

    parts.append(
        f"<h3>{html.escape(name)}</h3>"
        f"<img src='figures/{name}.png'>"
    )

parts.append("<h2>Statistical tables</h2>")

for filename in TABLES:

    path = Path(filename)

    parts.append(
        f"<p><a href='tables/{path.name}'>"
        f"{html.escape(path.name)}</a></p>"
    )

parts.append("</body></html>")

(OUT / "FINAL_BioGeoDiff_Report.html").write_text(
    "\n".join(parts),
    encoding="utf-8"
)

# ============================================================
# 14. FINAL COMPLETION STATUS
# ============================================================

completed = sum(
    result["completed"]
    for result in STATUS.values()
)

final = {
    "workflow": "32E5_33D_34ABC",
    "expected_major_steps": 5,
    "completed_major_steps": completed,
    "failed_major_steps": 5-completed,
    "all_requested_steps_completed":
        completed == 5,
    "figures_created": len(FIGURES),
    "figure_files_created": 3*len(FIGURES),
    "statistical_tables_created": len(TABLES),
    "figure_resolution_DPI": DPI,
    "new_model_training": False,
    "new_model_predictions": False,
    "synthetic_evaluation_data_used": False,
    "docking_available": False,
    "experimental_validation_of_generated_proteins":
        False,
    "publication_ready": False,
    "steps": STATUS,
    "output_directory": str(OUT)
}

write_json(
    OUT / "FINAL_ANALYSIS_STATUS.json",
    final
)

# ============================================================
# 15. PACKAGE ALL GENERATED RESULTS
# ============================================================

archive = shutil.make_archive(
    str(R / "BioGeoDiff_Final_Revision_Analysis"),
    "zip",
    root_dir=OUT
)

print("\n" + "=" * 70)
print("FINAL REVISION WORKFLOW STATUS")
print("=" * 70)

print(status_df.to_string(index=False))

print("\n" + "=" * 70)
print("FINAL ANALYSIS STATUS")
print("=" * 70)

print(json.dumps(final, indent=2))

print("\nFigures:", FIG)
print("Tables:", TABLE)
print("Reports:", REPORT)
print("Archive:", archive)

if completed == 5:

    print(
        "\nALL FIVE REQUESTED MAJOR STEPS EXECUTED "
        "SUCCESSFULLY"
    )

else:

    print(
        "\nSuccessful results preserved. "
        "Inspect only the failed steps."
    )