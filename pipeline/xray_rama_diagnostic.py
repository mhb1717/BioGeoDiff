# ============================================================
# BIOGEODIFF — STEP 32E.3 CCTBX COUNT DIAGNOSTIC
# ============================================================

from pathlib import Path
import subprocess
import json
import pandas as pd

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

BASE = ROOT / "results/step32e_xray_reference"
OUT = BASE / "ramachandran"

OUT.mkdir(parents=True, exist_ok=True)

PYTHON = Path(
    "/content/biogeodiff_validation_tools/"
    "cctbx_env/bin/python"
)

assert PYTHON.exists()

refs = pd.read_csv(
    BASE / "verified_xray_references.csv"
)

assert len(refs) == 12

worker = OUT / "cctbx_count_diagnostic.py"

worker.write_text(r'''
import sys
import json
import inspect

from collections import Counter
from iotbx import pdb
from mmtbx.validation.ramalyze import ramalyze

path = sys.argv[1]

hierarchy = pdb.input(
    file_name=path
).construct_hierarchy()

validator = ramalyze(
    pdb_hierarchy=hierarchy,
    outliers_only=False
)

def get_count(*names):

    for name in names:

        if hasattr(validator, name):

            value = getattr(validator, name)

            return int(
                value() if callable(value)
                else value
            )

    raise AttributeError(str(names))

favored = get_count(
    "get_n_favored",
    "n_favored",
    "n_fav"
)

allowed = get_count(
    "get_n_allowed",
    "n_allowed",
    "n_allow"
)

outliers = get_count(
    "get_n_outliers",
    "n_outliers",
    "n_outlier"
)

records = []

for r in validator.results:

    records.append({

        "chain": str(r.chain_id).strip(),

        "resseq": str(r.resseq).strip(),

        "icode": str(r.icode).strip(),

        "altloc": str(r.altloc).strip(),

        "rama_type": str(r.rama_type),

        "outlier": bool(r.outlier),

        "phi": float(r.phi),

        "psi": float(r.psi)
    })

keys = [

    (
        r["chain"],
        r["resseq"],
        r["icode"]
    )

    for r in records
]

counts = Counter(keys)

duplicates = [

    {
        "chain": key[0],
        "resseq": key[1],
        "icode": key[2],
        "records": count
    }

    for key, count in counts.items()

    if count > 1
]

altloc_counts = Counter(
    r["altloc"] or "blank"
    for r in records
)

rama_type_counts = Counter(
    r["rama_type"]
    for r in records
)

aggregate_total = (
    favored + allowed + outliers
)

result = {

    "PDB_path": path,

    "CCTBX_source":
        inspect.getfile(ramalyze),

    "Aggregate_favored": favored,

    "Aggregate_allowed": allowed,

    "Aggregate_outliers": outliers,

    "Aggregate_total": aggregate_total,

    "Individual_records": len(records),

    "Unique_residue_positions":
        len(counts),

    "Duplicate_residue_positions":
        len(duplicates),

    "Records_with_outlier_flag":
        sum(r["outlier"] for r in records),

    "Count_difference":
        len(records) - aggregate_total,

    "Altloc_counts":
        dict(altloc_counts),

    "Rama_type_counts":
        dict(rama_type_counts),

    "Duplicate_examples":
        duplicates[:20],

    "First_records":
        records[:5]
}

if validator.results:

    first = validator.results[0]

    result["Result_attributes"] = [

        name for name in dir(first)

        if not name.startswith("_")
    ]

    result["Classification_attributes"] = {}

    for name in [

        "rama_type",
        "res_type",
        "outlier",
        "score",
        "evaluation",
        "region"
    ]:

        if hasattr(first, name):

            result[
                "Classification_attributes"
            ][name] = str(
                getattr(first, name)
            )

    result["Result_class_source"] = (
        inspect.getsource(type(first))
    )

print(json.dumps(result))
''')

compile(
    worker.read_text(),
    str(worker),
    "exec"
)

print("=" * 70)
print("BIOGEODIFF — CCTBX COUNT DIAGNOSTIC")
print("=" * 70)

results = []
errors = []

for row in refs.itertuples(index=False):

    path = Path(row.Verified_PDB_path)

    assert path.exists(), f"Missing: {path}"

    try:

        process = subprocess.run(

            [
                str(PYTHON),
                str(worker),
                str(path)
            ],

            capture_output=True,
            text=True,
            timeout=180
        )

        if process.returncode != 0:

            raise RuntimeError(
                process.stderr[-5000:]
            )

        data = json.loads(
            process.stdout.strip()
            .splitlines()[-1]
        )

        data["Accession"] = str(
            row.Accession
        )

        data["PDB_ID"] = str(
            row.PDB_ID
        )

        results.append(data)

        print(
            row.Accession,
            row.PDB_ID,
            "| Aggregate:",
            data["Aggregate_total"],
            "| Records:",
            data["Individual_records"],
            "| Unique:",
            data["Unique_residue_positions"],
            "| Duplicate positions:",
            data["Duplicate_residue_positions"]
        )

    except Exception as error:

        errors.append({

            "Accession": str(row.Accession),

            "Error": str(error)
        })

        print(
            "FAILED:",
            row.Accession,
            str(error)
        )

# ============================================================
# SAVE COMPLETE DIAGNOSTICS
# ============================================================

(OUT / "cctbx_count_diagnostics.json").write_text(
    json.dumps(results, indent=2)
)

(OUT / "cctbx_diagnostic_errors.json").write_text(
    json.dumps(errors, indent=2)
)

columns = [

    "Accession",
    "PDB_ID",
    "Aggregate_total",
    "Individual_records",
    "Unique_residue_positions",
    "Duplicate_residue_positions",
    "Aggregate_outliers",
    "Records_with_outlier_flag",
    "Count_difference"
]

if results:

    df = pd.DataFrame(results)

    df[columns].to_csv(
        OUT / "cctbx_count_diagnostics.csv",
        index=False
    )

    print("\nCOUNT DIAGNOSTIC SUMMARY")

    print(
        df[columns].to_string(index=False)
    )

    mismatches = [

        r for r in results

        if r["Count_difference"] != 0

        or r["Aggregate_outliers"]
        != r["Records_with_outlier_flag"]
    ]

    example = (
        mismatches[0]
        if mismatches
        else results[0]
    )

    print("\nDETAILED DIAGNOSTIC")

    print(
        json.dumps(
            example,
            indent=2
        )
    )

else:

    mismatches = []

status = {

    "step": "32E.3-DIAGNOSTIC",

    "expected_structures": len(refs),

    "inspected_structures": len(results),

    "failed_structures": len(errors),

    "structures_with_count_discrepancy":
        len(mismatches),

    "original_structures_modified": False,

    "synthetic_data_used": False,

    "ramachandran_validation_completed": False
}

(OUT / "DIAGNOSTIC_STATUS.json").write_text(
    json.dumps(status, indent=2)
)

print("\n" + "=" * 70)
print("FINAL DIAGNOSTIC STATUS")
print("=" * 70)

print(json.dumps(status, indent=2))

print("\nSaved:", OUT)