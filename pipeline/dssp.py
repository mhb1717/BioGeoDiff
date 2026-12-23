# ============================================================
# BIOGEODIFF V6 INTEGRATED
# STEP 32C — INDEPENDENT DSSP SECONDARY STRUCTURE VALIDATION
# Parallel CPU processing + persistent recovery
# ============================================================

from pathlib import Path
import os
import sys
import json
import hashlib
import shutil
import subprocess
import tempfile
import warnings

from concurrent.futures import ThreadPoolExecutor, as_completed
from google.colab import drive

# ============================================================
# 1. GOOGLE DRIVE
# ============================================================

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

R = ROOT / "results"

assert ROOT.exists(), ROOT

# ============================================================
# 2. DEPENDENCIES
# ============================================================

try:
    import Bio

except ImportError:

    subprocess.check_call([
        sys.executable,
        "-m", "pip", "install",
        "-q", "biopython"
    ])

import pandas as pd
import numpy as np

from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from Bio.PDB.DSSP import make_dssp_dict
from tqdm.auto import tqdm

warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning
)

WORKERS = min(8, os.cpu_count() or 2)

print("=" * 65)
print("BIOGEODIFF V6 — DSSP VALIDATION")
print("=" * 65)

print("CPU workers:", WORKERS)

# ============================================================
# 3. INSTALL INDEPENDENT DSSP VALIDATOR
# ============================================================

if not shutil.which("mkdssp"):

    print("Installing DSSP...")

    env = dict(
        os.environ,
        DEBIAN_FRONTEND="noninteractive"
    )

    subprocess.check_call([
        "apt-get", "update", "-qq"
    ], env=env)

    subprocess.check_call([
        "apt-get", "install",
        "-y", "-qq", "dssp"
    ], env=env)

EXE = shutil.which("mkdssp")

assert EXE, "DSSP installation failed"

VERSION = subprocess.check_output(
    [EXE, "--version"],
    text=True,
    stderr=subprocess.STDOUT
).strip()

print("DSSP executable:", EXE)
print("DSSP version:", VERSION)

# ============================================================
# 4. LOCATE COMPLETED ESMFOLD RESULTS
# ============================================================

runs = []

for p in (R / "step32a_esmfold").glob("*/status.json"):

    try:

        if json.loads(p.read_text()).get("completed"):

            runs.append(p.parent)

    except Exception:

        continue

assert len(runs) == 1, (
    f"Expected one completed Step 32A run: {runs}"
)

SRC = runs[0]

manifest = pd.read_csv(SRC / "manifest.csv")

required = {"ID", "Group", "Sequence"}

assert required.issubset(manifest.columns)
assert len(manifest) == 200
assert manifest.ID.is_unique
assert manifest.Sequence.notna().all()

assert manifest.Group.value_counts().to_dict() == {
    "generated": 100,
    "natural": 100
}

print("\nESMFold source:", SRC)
print("Total structures:", len(manifest))

print(
    manifest.Group.value_counts().to_string()
)

# ============================================================
# 5. VERIFY INPUT FILES AND CREATE FINGERPRINT
# ============================================================

inputs = []

for row in manifest.itertuples():

    pdb = SRC / (str(row.ID) + ".pdb")

    assert pdb.is_file(), pdb

    inputs.append({
        "ID": str(row.ID),
        "Group": str(row.Group),
        "Sequence": str(row.Sequence),
        "sha256": hashlib.sha256(
            pdb.read_bytes()
        ).hexdigest()
    })

configuration = {
    "pipeline": "Step32C_DSSP_v3",
    "dssp_version": VERSION,
    "source": str(SRC),
    "inputs": inputs,
    "helix_codes": ["H", "G", "I"],
    "sheet_codes": ["E", "B"],
    "coil_codes": ["T", "S", "P", "-", " "]
}

KEY = hashlib.sha256(
    json.dumps(
        configuration,
        sort_keys=True
    ).encode()
).hexdigest()[:20]

OUT = R / "step32c_dssp" / KEY

REPORTS = OUT / "dssp_reports"
CHECKPOINTS = OUT / "checkpoints"
ERRORS = OUT / "errors"

for folder in [
    OUT,
    REPORTS,
    CHECKPOINTS,
    ERRORS
]:

    folder.mkdir(
        parents=True,
        exist_ok=True
    )


def atomic_write(path, content):

    path = Path(path)

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    tmp.write_text(
        content,
        encoding="utf-8"
    )

    os.replace(tmp, path)


atomic_write(
    OUT / "configuration.json",
    json.dumps(configuration, indent=2)
)

print("\nOutput:", OUT)

# ============================================================
# 6. CLEAN ESMFOLD PDB FILES
# ============================================================

def clean_pdb(source, destination):

    original = source.read_text(
        errors="replace"
    ).splitlines()

    lines = [
        "HEADER    PROTEIN STRUCTURE"
    ]

    atom_count = 0

    for line in original:

        record = line[:6].strip()

        # Remove PARENT, unsupported metadata and
        # duplicate END records.

        if record == "ATOM":

            lines.append(line.ljust(80))
            atom_count += 1

        elif record == "TER":

            lines.append(line)

    assert atom_count > 0, (
        f"No protein atoms found: {source}"
    )

    lines.append("END")

    destination.write_text(
        "\n".join(lines) + "\n"
    )

    return atom_count

# ============================================================
# 7. DSSP EXECUTION WITH VERSION COMPATIBILITY
# ============================================================

def run_dssp(pdb_path, destination):

    errors = []

    with tempfile.TemporaryDirectory() as td:

        td = Path(td)

        inp = td / "input.pdb"
        target = td / "output.dssp"

        clean_pdb(pdb_path, inp)

        commands = [

            [
                EXE,
                "--output-format=dssp",
                str(inp),
                str(target)
            ],

            [
                EXE,
                "-i", str(inp),
                "-o", str(target)
            ],

            [
                EXE,
                str(inp),
                str(target)
            ],

            [
                EXE,
                "--output-format=dssp",
                str(inp)
            ],

            [
                EXE,
                str(inp)
            ]
        ]

        for command in commands:

            target.unlink(missing_ok=True)

            try:

                proc = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=180
                )

                errors.append({
                    "command": command,
                    "returncode": proc.returncode,
                    "stderr": proc.stderr[-3000:],
                    "stdout_tail": proc.stdout[-1000:]
                })

                if proc.returncode != 0:

                    continue

                # Some DSSP versions write to stdout.

                if not target.exists():

                    if proc.stdout.strip():

                        target.write_text(
                            proc.stdout
                        )

                if not target.exists():

                    continue

                dssp, keys = make_dssp_dict(
                    str(target)
                )

                if not dssp:

                    continue

                atomic_write(
                    destination,
                    target.read_text()
                )

                return dssp

            except Exception as exc:

                errors.append({
                    "command": command,
                    "error": str(exc)
                })

    raise RuntimeError(
        json.dumps(errors, indent=2)
    )

# ============================================================
# 8. VERIFY PDB SEQUENCE AND BACKBONE
# ============================================================

def inspect_structure(pdb_path, sequence):

    parser = PDBParser(QUIET=True)

    structure = parser.get_structure(
        "protein",
        str(pdb_path)
    )

    models = list(structure.get_models())

    assert len(models) == 1, (
        "Expected a single structural model"
    )

    residues = [

        (chain.id, residue)

        for chain in models[0]

        for residue in chain

        if residue.id[0] == " "
        and "CA" in residue

    ]

    assert residues, "No protein residues found"

    observed_sequence = "".join(

        seq1(residue.resname)

        for chain, residue in residues

    )

    assert observed_sequence == sequence, (
        f"PDB sequence mismatch: "
        f"expected {len(sequence)}, "
        f"observed {len(observed_sequence)}"
    )

    expected = {}

    complete_backbone = 0

    for chain, residue in residues:

        expected[(chain, residue.id)] = seq1(
            residue.resname
        )

        if all(
            atom in residue
            for atom in ("N", "CA", "C", "O")
        ):

            complete_backbone += 1

    return expected, complete_backbone

# ============================================================
# 9. SECONDARY STRUCTURE METRICS
# ============================================================

HELIX = {"H", "G", "I"}
SHEET = {"E", "B"}
COIL = {"T", "S", "P", "-", " "}

VALID_CODES = HELIX | SHEET | COIL


def calculate_metrics(
    dssp,
    expected,
    sequence_length
):

    assert dssp, "Empty DSSP assignments"

    unexpected = set(dssp) - set(expected)

    assert not unexpected, (
        f"Unexpected DSSP residue identifiers: "
        f"{list(unexpected)[:10]}"
    )

    for key, value in dssp.items():

        observed_aa = value[0]
        expected_aa = expected[key]

        # DSSP represents disulfide-bonded
        # cysteines using lowercase letters.

        if observed_aa.islower():

            observed_aa = "C"

        assert observed_aa == expected_aa, (
            f"DSSP sequence mismatch at {key}: "
            f"{observed_aa} != {expected_aa}"
        )

    codes = [
        value[1]
        for value in dssp.values()
    ]

    assert set(codes) <= VALID_CODES, (
        f"Unexpected DSSP codes: "
        f"{set(codes) - VALID_CODES}"
    )

    n = len(codes)

    h = sum(code in HELIX for code in codes)
    e = sum(code in SHEET for code in codes)
    c = sum(code in COIL for code in codes)

    assert h + e + c == n
    assert 0 < n <= sequence_length

    metrics = {
        "assigned": n,
        "unassigned": sequence_length - n,
        "coverage": n / sequence_length,

        "helix": h,
        "sheet": e,
        "coil": c,

        "helix_percent": 100 * h / n,
        "sheet_percent": 100 * e / n,
        "coil_percent": 100 * c / n
    }

    assert np.isclose(
        metrics["helix_percent"]
        + metrics["sheet_percent"]
        + metrics["coil_percent"],
        100.0
    )

    # Preserve detailed eight-state assignments.

    for code in ["H", "G", "I", "E", "B", "T", "S", "P"]:

        metrics["DSSP_" + code] = codes.count(code)

    metrics["DSSP_unstructured"] = (
        codes.count("-") + codes.count(" ")
    )

    return metrics

# ============================================================
# 10. REAL-PROTEIN SMOKE TEST
# ============================================================

print("\nRunning DSSP smoke test...")

smoke = manifest.loc[
    manifest.Group == "natural"
].iloc[0]

smoke_pdb = SRC / (str(smoke.ID) + ".pdb")

expected, complete = inspect_structure(
    smoke_pdb,
    str(smoke.Sequence)
)

smoke_dssp = run_dssp(
    smoke_pdb,
    OUT / "smoke_test.dssp"
)

smoke_metrics = calculate_metrics(
    smoke_dssp,
    expected,
    len(smoke.Sequence)
)

print("DSSP smoke test PASSED")
print("Protein:", smoke.ID)
print("Assigned residues:", smoke_metrics["assigned"])
print("Coverage:", smoke_metrics["coverage"])

print(
    "Helix:",
    round(smoke_metrics["helix_percent"], 3)
)

print(
    "Sheet:",
    round(smoke_metrics["sheet_percent"], 3)
)

print(
    "Coil:",
    round(smoke_metrics["coil_percent"], 3)
)

# ============================================================
# 11. INDIVIDUAL PROTEIN PROCESSING
# ============================================================

def process_protein(row):

    protein_id = str(row["ID"])
    group = str(row["Group"])
    sequence = str(row["Sequence"])

    tag = hashlib.sha256(
        protein_id.encode()
    ).hexdigest()[:20]

    checkpoint = CHECKPOINTS / (tag + ".json")
    report = REPORTS / (protein_id + ".dssp")

    # Recover completed proteins.

    if checkpoint.exists():

        try:

            previous = json.loads(
                checkpoint.read_text()
            )

            if previous.get("success") and report.exists():

                return previous

        except Exception:

            pass

    result = {
        "ID": protein_id,
        "Group": group,
        "Length": len(sequence)
    }

    try:

        pdb = SRC / (protein_id + ".pdb")

        expected, complete = inspect_structure(
            pdb,
            sequence
        )

        result["complete_backbone_residues"] = complete

        result["backbone_coverage"] = (
            complete / len(sequence)
        )

        dssp = None

        if report.exists():

            try:

                cached, _ = make_dssp_dict(
                    str(report)
                )

                if cached:

                    dssp = cached

            except Exception:

                pass

        if dssp is None:

            dssp = run_dssp(
                pdb,
                report
            )

        metrics = calculate_metrics(
            dssp,
            expected,
            len(sequence)
        )

        result.update(metrics)

        result["success"] = True

    except Exception as exc:

        result["success"] = False
        result["error"] = str(exc)

        atomic_write(
            ERRORS / (tag + ".txt"),
            str(exc)
        )

    atomic_write(
        checkpoint,
        json.dumps(result, indent=2)
    )

    return result

# ============================================================
# 12. PARALLEL DSSP PROCESSING
# ============================================================

results = []

records = manifest.to_dict("records")

print("\nProcessing all 200 structures...")

with ThreadPoolExecutor(
    max_workers=WORKERS
) as executor:

    futures = {

        executor.submit(
            process_protein,
            row
        ): row["ID"]

        for row in records
    }

    for future in tqdm(

        as_completed(futures),

        total=len(futures),

        desc="Independent DSSP assignments"

    ):

        result = future.result()

        results.append(result)

        if len(results) % 10 == 0:

            partial = pd.DataFrame(results)

            atomic_write(
                OUT / "per_protein.csv",
                partial.to_csv(index=False)
            )

# ============================================================
# 13. FINAL PER-PROTEIN RESULTS
# ============================================================

df = pd.DataFrame(results)

df = df.sort_values(
    ["Group", "ID"]
).reset_index(drop=True)

assert len(df) == len(manifest)
assert df.ID.is_unique

atomic_write(
    OUT / "per_protein.csv",
    df.to_csv(index=False)
)

failed = df[df.success == False]

atomic_write(
    OUT / "failed_structures.csv",
    failed.to_csv(index=False)
)

# ============================================================
# 14. GROUP-LEVEL STATISTICAL ANALYSIS
# ============================================================

summary = []

for group, g in df.groupby("Group"):

    ok = g[g.success == True]

    total_residues = int(
        g.Length.sum()
    )

    row = {

        "Group": group,

        "expected": len(g),

        "success": len(ok),

        "failed": len(g) - len(ok),

        "success_percent": 100 * len(ok) / len(g),

        "total_residues": total_residues,

        "assigned": 0,

        "coverage_all": 0.0
    }

    if len(ok):

        n = int(ok.assigned.sum())

        row["assigned"] = n

        row["coverage_all"] = (
            n / total_residues
        )

        row["coverage_successful"] = (
            n / ok.Length.sum()
        )

        row["mean_protein_coverage"] = (
            ok.coverage.mean()
        )

        for category in [
            "helix",
            "sheet",
            "coil"
        ]:

            values = ok[
                category + "_percent"
            ]

            row[
                category + "_pooled_percent"
            ] = (
                100 * ok[category].sum() / n
            )

            row[
                category + "_protein_mean_percent"
            ] = values.mean()

            row[
                category + "_protein_sd_percent"
            ] = values.std()

            row[
                category + "_protein_median_percent"
            ] = values.median()

        row["pooled_sum_percent"] = (

            row["helix_pooled_percent"]

            + row["sheet_pooled_percent"]

            + row["coil_pooled_percent"]

        )

        assert np.isclose(
            row["pooled_sum_percent"],
            100.0
        )

    summary.append(row)

s = pd.DataFrame(summary)

atomic_write(
    OUT / "summary.csv",
    s.to_csv(index=False)
)

# ============================================================
# 15. PUBLICATION SUMMARY
# ============================================================

publication_rows = []

for group, g in df.groupby("Group"):

    ok = g[g.success == True]

    if not len(ok):

        continue

    row = {
        "Group": group,
        "Proteins": len(ok),
        "Expected_proteins": len(g),
        "Assigned_residues": int(ok.assigned.sum()),
        "Coverage_percent": 100 * (
            ok.assigned.sum() / g.Length.sum()
        )
    }

    for category in [
        "helix",
        "sheet",
        "coil"
    ]:

        values = ok[
            category + "_percent"
        ]

        row[
            category.capitalize() + "_mean_SD"
        ] = (
            f"{values.mean():.2f} "
            f"+/- {values.std():.2f}"
        )

    publication_rows.append(row)

publication = pd.DataFrame(
    publication_rows
)

atomic_write(
    OUT / "publication_table.csv",
    publication.to_csv(index=False)
)

# ============================================================
# 16. FINAL STATUS
# ============================================================

status = {

    "completed": bool(df.success.all()),

    "processing_finished": True,

    "expected": len(df),

    "success": int(df.success.sum()),

    "failed": int((~df.success).sum()),

    "dssp_version": VERSION,

    "source": str(SRC),

    "output": str(OUT),

    "raw_generated_evaluated": False,

    "refined_generated_evaluated": False,

    "esmfold_generated_evaluated": True,

    "esmfold_natural_evaluated": True,

    "independent_secondary_structure_tool": True,

    "experimental_structure_validation": False
}

atomic_write(
    OUT / "status.json",
    json.dumps(status, indent=2)
)

# ============================================================
# 17. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("BIOGEODIFF V6 — DSSP FINAL RESULTS")
print("=" * 70)

print(
    s.to_string(index=False)
)

print("\nPUBLICATION TABLE")

print(
    publication.to_string(index=False)
)

print("\nFINAL STATUS")

print(
    json.dumps(status, indent=2)
)

print("\nSaved:", OUT)

if len(failed):

    print(
        "\nWARNING:",
        len(failed),
        "structures failed DSSP validation."
    )

    print(
        "Inspect:",
        OUT / "failed_structures.csv"
    )

else:

    print(
        "\nAll 200 structures successfully validated."
    )

print("\nSTEP 32C PROCESSING FINISHED")