# ============================================================
# BIOGEODIFF — FINAL PROPERTY ANALYSIS AND REVIEWER RESPONSE
# Existing Integrated V6 results only
# ============================================================

from google.colab import drive, files
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import zipfile

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

OUT = ROOT / "results/FINAL_PROPERTY_REVIEWER_ANALYSIS"
FIG = OUT / "figures"
TAB = OUT / "tables"
REP = OUT / "reports"

for p in [OUT, FIG, TAB, REP]:
    p.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. LOAD ACTUAL RESULTS
# ============================================================

SOL = (
    ROOT / "results/step33a_properties/"
    "19e60abcdc44df355d49/summary.csv"
)

TOX = (
    ROOT / "results/step33b7_toxicity/"
    "503f81fd26298aed1d33/summary.csv"
)

assert SOL.exists(), f"Missing: {SOL}"
assert TOX.exists(), f"Missing: {TOX}"

sol = pd.read_csv(SOL)
tox = pd.read_csv(TOX)

sol["Group"] = sol["Group"].str.lower()
tox["Group"] = tox["Group"].str.lower()

sol = sol[
    sol["Task"].str.lower().eq("solubility")
].copy()

tox_all = tox[
    tox["scope"].eq("all")
].copy()

tox_clean = tox[
    tox["scope"].eq("no_exact_classifier_overlap")
].copy()

groups = ["generated", "natural"]

for df in [sol, tox_all, tox_clean]:
    assert set(groups).issubset(set(df["Group"]))
    assert not df["Group"].duplicated().any()

sol = sol.set_index("Group").loc[groups]
tox_all = tox_all.set_index("Group").loc[groups]
tox_clean = tox_clean.set_index("Group").loc[groups]

# ============================================================
# 2. CONSOLIDATED PROPERTY TABLE
# ============================================================

rows = []

for group in groups:

    rows.append({
        "Group": group,
        "Solubility_N": int(sol.loc[group, "N"]),
        "Solubility_mean_probability":
            float(sol.loc[group, "mean_probability"]),
        "Solubility_SD":
            float(sol.loc[group, "sd_probability"]),
        "Solubility_fraction_ge_0_5":
            float(sol.loc[group, "fraction_ge_0_5"]),
        "Toxicity_N":
            int(tox_all.loc[group, "n"]),
        "Toxicity_mean_positive_class_probability":
            float(tox_all.loc[group, "mean_probability"]),
        "Toxicity_SD":
            float(tox_all.loc[group, "std_probability"]),
        "Toxicity_positive_fraction":
            float(tox_all.loc[group, "positive_fraction"]),
        "Binding_affinity_kcal_mol": np.nan,
        "Redocking_RMSD_A": np.nan,
        "Docking_status": "Not evaluated"
    })

summary = pd.DataFrame(rows)

summary.to_csv(
    TAB / "01_combined_property_summary.csv",
    index=False
)

tox_clean.to_csv(
    TAB / "02_toxicity_overlap_sensitivity.csv"
)

# ============================================================
# 3. PUBLICATION FIGURE SETTINGS
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": 150,
    "savefig.dpi": 600
})

colors = ["#C44E52", "#4C72B0"]
labels = ["BioGeoDiff", "Natural"]

def save_figure(fig, name):

    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            FIG / f"{name}.{ext}",
            bbox_inches="tight",
            dpi=600,
            facecolor="white"
        )

    plt.show()
    plt.close(fig)

def panel_label(ax, letter):

    ax.text(
        -0.13, 1.06, letter,
        transform=ax.transAxes,
        fontsize=15,
        fontweight="bold"
    )

def probability_bar(ax, means, errors, title):

    bars = ax.bar(
        labels,
        means,
        yerr=errors,
        color=colors,
        capsize=5,
        width=0.58,
        edgecolor="black",
        linewidth=0.6
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Predicted probability")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.18)

    for bar, mean, error in zip(bars, means, errors):

        ax.text(
            bar.get_x() + bar.get_width()/2,
            mean + error + 0.025,
            f"{mean:.3f}",
            ha="center",
            fontsize=10
        )

# ============================================================
# 4. COMBINED SOLUBILITY, TOXICITY AND AFFINITY FIGURE
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(13, 4.3),
    constrained_layout=True
)

probability_bar(
    axes[0],
    sol["mean_probability"].to_numpy(),
    sol["sd_probability"].to_numpy(),
    "Predicted solubility"
)

panel_label(axes[0], "A")

probability_bar(
    axes[1],
    tox_all["mean_probability"].to_numpy(),
    tox_all["std_probability"].to_numpy(),
    "Toxicity classifier output"
)

panel_label(axes[1], "B")

axes[2].set_title("Binding affinity")
axes[2].set_xticks([])
axes[2].set_yticks([])
axes[2].spines["left"].set_visible(False)
axes[2].spines["bottom"].set_visible(False)

axes[2].text(
    0.5, 0.55,
    "Not evaluated",
    ha="center",
    va="center",
    fontsize=14,
    transform=axes[2].transAxes
)

axes[2].text(
    0.5, 0.35,
    "No verified docking or\nredocking results",
    ha="center",
    va="center",
    fontsize=10,
    color="dimgray",
    transform=axes[2].transAxes
)

panel_label(axes[2], "C")

save_figure(
    fig,
    "01_combined_solubility_toxicity_affinity"
)

# ============================================================
# 5. CLASSIFIER THRESHOLD COMPARISON
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(8, 4.2),
    constrained_layout=True
)

values = [
    100 * sol["fraction_ge_0_5"].to_numpy(),
    100 * tox_all["positive_fraction"].to_numpy()
]

titles = [
    "Solubility classifier ≥ 0.5",
    "Toxicity classifier positive calls"
]

for i, ax in enumerate(axes):

    bars = ax.bar(
        labels,
        values[i],
        color=colors,
        width=0.58,
        edgecolor="black",
        linewidth=0.6
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Sequences (%)")
    ax.set_title(titles[i])
    ax.grid(axis="y", alpha=0.18)

    for bar, value in zip(bars, values[i]):

        ax.text(
            bar.get_x() + bar.get_width()/2,
            value + 2,
            f"{value:.1f}%",
            ha="center"
        )

    panel_label(ax, chr(65+i))

save_figure(
    fig,
    "02_classifier_threshold_comparison"
)

# ============================================================
# 6. TOXICITY CLASSIFIER OVERLAP SENSITIVITY
# ============================================================

fig, ax = plt.subplots(figsize=(6.5, 4.5))

x = np.arange(2)
width = 0.34

ax.bar(
    x-width/2,
    tox_all["mean_probability"],
    width,
    label="All sequences",
    color="#8172B2",
    edgecolor="black",
    linewidth=0.6
)

ax.bar(
    x+width/2,
    tox_clean["mean_probability"],
    width,
    label="Exact classifier overlaps excluded",
    color="#55A868",
    edgecolor="black",
    linewidth=0.6
)

ax.set_xticks(x, labels)
ax.set_ylabel("Mean positive-class probability")
ax.set_title("Exact-overlap sensitivity analysis")
ax.set_ylim(0, 1)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.18)

save_figure(
    fig,
    "03_toxicity_overlap_sensitivity"
)

# ============================================================
# 7. DESCRIPTIVE GROUP DIFFERENCES
# ============================================================

differences = pd.DataFrame([
    {
        "Metric": "Solubility mean probability",
        "Generated": sol.loc[
            "generated", "mean_probability"
        ],
        "Natural": sol.loc[
            "natural", "mean_probability"
        ]
    },
    {
        "Metric": "Toxicity positive-class probability",
        "Generated": tox_all.loc[
            "generated", "mean_probability"
        ],
        "Natural": tox_all.loc[
            "natural", "mean_probability"
        ]
    }
])

differences["Generated_minus_natural"] = (
    differences["Generated"] -
    differences["Natural"]
)

differences.to_csv(
    TAB / "03_descriptive_group_differences.csv",
    index=False
)

# ============================================================
# 8. MANUSCRIPT RESULTS
# ============================================================

gs = sol.loc["generated", "mean_probability"]
ns = sol.loc["natural", "mean_probability"]

gt = tox_all.loc["generated", "mean_probability"]
nt = tox_all.loc["natural", "mean_probability"]

gsd = sol.loc["generated", "sd_probability"]
nsd = sol.loc["natural", "sd_probability"]

gtd = tox_all.loc["generated", "std_probability"]
ntd = tox_all.loc["natural", "std_probability"]

results_text = f"""
PROPERTY CHARACTERIZATION OF GENERATED PROTEINS

The generated sequences and length-matched natural protein
controls were compared using sequence-based property
classifiers.

The mean predicted solubility probability was
{gs:.4f} ± {gsd:.4f} for generated sequences and
{ns:.4f} ± {nsd:.4f} for natural controls.

The corresponding toxicity classifier positive-class
probabilities were {gt:.4f} ± {gtd:.4f} and
{nt:.4f} ± {ntd:.4f}, respectively.

These results indicate differences in predicted property
distributions between generated and natural proteins.

The reported probabilities represent computational
classifier outputs rather than experimentally measured
solubility or toxicity. Toxicity label semantics and
calibration on generated proteins remain unverified.

An additional sensitivity analysis excluded exact sequence
overlaps with the toxicity classifier dataset. This does
not establish the absence of homologous sequences.

Natural controls were selected from the generative training
dataset and therefore do not constitute an independent
external generation benchmark.

Binding affinity and redocking RMSD were not evaluated
because verified docking inputs and reference poses were
unavailable. No numerical affinity values are reported.

All reported uncertainties are standard deviations across
sequences, not confidence intervals.
"""

(REP / "manuscript_property_results.txt").write_text(
    results_text.strip()
)

# ============================================================
# 9. REVIEWER RESPONSE DRAFT
# ============================================================

reviewer_text = f"""
REVIEWER COMMENT

Please provide a combined visualization of solubility,
toxicity and binding affinity for generated proteins.

RESPONSE

We thank the reviewer for this constructive suggestion.

We have expanded the computational property characterization
by comparing the generated sequences with length-matched
natural protein controls.

The revised analysis reports mean predicted solubility
probabilities of {gs:.4f} and {ns:.4f} for generated and
natural sequences, respectively.

The toxicity classifier yielded mean positive-class
probabilities of {gt:.4f} and {nt:.4f}, respectively.

We additionally report classifier threshold summaries and
an exact-sequence-overlap sensitivity analysis.

A combined multipanel figure has been prepared to summarize
the available property predictions. The binding-affinity
panel is explicitly marked as not evaluated.

We acknowledge that the requested docking and redocking
experiments remain incomplete. Consequently, we do not
claim improved binding affinity or validated docking
performance.

We have also clarified that classifier predictions cannot
establish experimental toxicity, biological safety or
measured solubility.

MANUSCRIPT CHANGES

1. Expanded computational property characterization.
2. Added natural protein control comparisons.
3. Added a combined property visualization.
4. Added classifier overlap sensitivity analysis.
5. Explicitly disclosed missing docking validation.
6. Clarified the limitations of predicted properties.

STATUS: PARTIALLY ADDRESSED
"""

(REP / "reviewer_property_response.txt").write_text(
    reviewer_text.strip()
)

# ============================================================
# 10. FIGURE CAPTIONS
# ============================================================

captions = """
Figure 1. Computational property characterization of
BioGeoDiff-generated proteins and length-matched natural
controls. (A) Predicted solubility probabilities.
(B) Toxicity classifier positive-class probabilities.
Bars represent means and error bars represent standard
deviations. (C) Binding affinity was not evaluated.

Figure 2. Percentage of sequences satisfying the reported
classifier thresholds. These percentages represent
computational classifier decisions, not experimentally
validated properties.

Figure 3. Sensitivity of mean toxicity classifier outputs
to exclusion of exact classifier-dataset sequence overlaps.
Homology-level independence has not been established.
"""

(REP / "figure_captions.txt").write_text(
    captions.strip()
)

# ============================================================
# 11. COMPLETION STATUS
# ============================================================

status = {
    "actual_existing_results_used": True,
    "dummy_data_used": False,
    "fabricated_affinity_values": False,
    "combined_property_figure_completed": True,
    "solubility_summary_completed": True,
    "toxicity_summary_completed": True,
    "exact_overlap_sensitivity_summary_completed": True,
    "reviewer_response_draft_completed": True,
    "manuscript_results_draft_completed": True,
    "toxicity_label_semantics_verified": False,
    "generated_classifier_calibration_verified": False,
    "experimental_safety_verified": False,
    "docking_completed": False,
    "redocking_completed": False,
    "all_reviewer_requirements_completed": False,
    "existing_model_modified": False,
    "source_solubility": str(SOL),
    "source_toxicity": str(TOX)
}

(OUT / "FINAL_STATUS.json").write_text(
    json.dumps(status, indent=2)
)

# ============================================================
# 12. ZIP AND DOWNLOAD
# ============================================================

ZIP = ROOT / "results/BioGeoDiff_Final_Property_Analysis.zip"

with zipfile.ZipFile(
    ZIP, "w", zipfile.ZIP_DEFLATED
) as archive:

    for f in sorted(OUT.rglob("*")):

        if f.is_file():
            archive.write(f, f.relative_to(OUT))

print("\n" + "="*70)
print("FINAL PROPERTY ANALYSIS")
print("="*70)

print(summary.to_string(index=False))

print("\nDESCRIPTIVE DIFFERENCES")
print(differences.to_string(index=False))

print("\nCOMPLETION STATUS")
print(json.dumps(status, indent=2))

print("\nFigures:", len(list(FIG.glob("*"))))
print("Tables:", len(list(TAB.glob("*"))))
print("Reports:", len(list(REP.glob("*"))))
print("Output:", OUT)
print("ZIP:", ZIP)

files.download(str(ZIP))