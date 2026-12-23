# ============================================================
# BIOGEODIFF V6
# STEP 32E.1 — EXPERIMENTAL X-RAY REFERENCE INVENTORY
# ============================================================

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm.auto import tqdm

import requests
import pandas as pd
import numpy as np
import json
import time
import re

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

OUT = ROOT / "results/step32e_xray_reference"
OUT.mkdir(parents=True, exist_ok=True)

CACHE = OUT / "uniprot_cache"
CACHE.mkdir(exist_ok=True)

MANIFEST = (
    ROOT / "results/step32a_esmfold/"
    "9f6e98bd8671ac19d658/manifest.csv"
)

MAX_RESOLUTION = 2.5
MIN_COVERAGE = 0.80
MAX_WORKERS = 4

print("=" * 70)
print("BIOGEODIFF — EXPERIMENTAL X-RAY REFERENCE INVENTORY")
print("=" * 70)

assert MANIFEST.exists()

manifest = pd.read_csv(MANIFEST)

natural = manifest[
    manifest.Group == "natural"
].copy()

assert len(natural) == 100

natural["Accession"] = (
    natural.ID.astype(str)
    .str.replace(r"^natural_", "", regex=True)
)

natural["Length"] = (
    natural.Sequence.astype(str).str.len()
)

print("Natural reference proteins:", len(natural))
print("Maximum resolution:", MAX_RESOLUTION, "Å")
print("Minimum reported coverage:", MIN_COVERAGE)

# ============================================================
# 1. RETRIEVE UNIPROT CROSS-REFERENCES
# ============================================================

def fetch_uniprot(accession):

    path = CACHE / f"{accession}.json"

    if path.exists():

        try:
            data = json.loads(path.read_text())

            if data.get("primaryAccession"):
                return data

        except Exception:
            pass

    url = (
        "https://rest.uniprot.org/uniprotkb/"
        f"{accession}.json"
    )

    last_error = None

    for attempt in range(3):

        try:

            response = requests.get(
                url,
                timeout=45
            )

            response.raise_for_status()

            data = response.json()

            assert data.get("primaryAccession")

            temporary = path.with_suffix(".tmp")

            temporary.write_text(
                json.dumps(data)
            )

            temporary.replace(path)

            return data

        except Exception as error:

            last_error = error
            time.sleep(2 ** attempt)

    raise RuntimeError(str(last_error))

# ============================================================
# 2. PARSE REPORTED CHAIN COVERAGE
# ============================================================

def parse_chains(value, length):

    chains = []

    pattern = (
        r"([A-Za-z0-9/]+)\s*=\s*"
        r"(\d+)\s*-\s*(\d+)"
    )

    for match in re.finditer(
        pattern, str(value)
    ):

        chain_names = match.group(1).split("/")

        start = int(match.group(2))
        end = int(match.group(3))

        covered = max(
            0,
            min(end, length)
            - max(start, 1) + 1
        )

        for chain in chain_names:

            chains.append({
                "Chain": chain,
                "Start": start,
                "End": end,
                "Reported_coverage":
                    covered / length
            })

    return chains

# ============================================================
# 3. IDENTIFY X-RAY CANDIDATES
# ============================================================

def inspect_protein(row):

    accession = row.Accession
    length = int(row.Length)

    data = fetch_uniprot(accession)

    current_sequence = (
        data.get("sequence", {})
        .get("value", "")
    )

    sequence_matches = (
        current_sequence == str(row.Sequence)
    )

    candidates = []

    for reference in data.get(
        "uniProtKBCrossReferences", []
    ):

        if reference.get("database") != "PDB":
            continue

        properties = {
            item["key"]: item.get("value", "")
            for item in reference.get(
                "properties", []
            )
        }

        method = properties.get("Method", "")

        if method.lower() != "x-ray":
            continue

        resolution_text = properties.get(
            "Resolution", ""
        )

        match = re.search(
            r"\d+(?:\.\d+)?",
            resolution_text
        )

        if match is None:
            continue

        resolution = float(match.group())

        if not 0 < resolution <= MAX_RESOLUTION:
            continue

        chain_text = properties.get("Chains", "")

        for chain in parse_chains(
            chain_text, length
        ):

            candidates.append({

                "ID": row.ID,

                "Accession": accession,

                "PDB_ID": reference["id"],

                "Method": method,

                "Resolution_A": resolution,

                "Length": length,

                "UniProt_sequence_matches":
                    sequence_matches,

                "Reported_chain_mapping":
                    chain_text,

                **chain,

                "Coverage_passed":
                    chain["Reported_coverage"]
                    >= MIN_COVERAGE
            })

    return candidates, {
        "ID": row.ID,
        "Accession": accession,
        "Length": length,
        "UniProt_sequence_matches":
            sequence_matches,
        "Xray_candidate_chains":
            len(candidates),
        "Eligible_candidate_chains":
            sum(
                c["Coverage_passed"]
                and c["UniProt_sequence_matches"]
                for c in candidates
            )
    }

# ============================================================
# 4. PARALLEL INVENTORY
# ============================================================

all_candidates = []
protein_audit = []
errors = []

records = list(
    natural.itertuples(index=False)
)

def safe_inspect(row):

    try:

        candidates, audit = inspect_protein(row)

        return candidates, audit, None

    except Exception as error:

        return [], None, {
            "ID": row.ID,
            "Accession": row.Accession,
            "Error": str(error)
        }

with ThreadPoolExecutor(
    max_workers=MAX_WORKERS
) as executor:

    iterator = executor.map(
        safe_inspect,
        records
    )

    for candidates, audit, error in tqdm(
        iterator,
        total=len(records),
        desc="Retrieving X-ray references"
    ):

        all_candidates.extend(candidates)

        if audit is not None:
            protein_audit.append(audit)

        if error is not None:
            errors.append(error)

columns = [
    "ID", "Accession", "PDB_ID",
    "Method", "Resolution_A", "Length",
    "UniProt_sequence_matches",
    "Reported_chain_mapping",
    "Chain", "Start", "End",
    "Reported_coverage", "Coverage_passed"
]

df = pd.DataFrame(
    all_candidates,
    columns=columns
)

audit = pd.DataFrame(protein_audit)

df.to_csv(
    OUT / "all_xray_candidates.csv",
    index=False
)

audit.to_csv(
    OUT / "protein_reference_coverage.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["ID", "Accession", "Error"]
).to_csv(
    OUT / "retrieval_errors.csv",
    index=False
)

# ============================================================
# 5. SELECT PROVISIONAL REFERENCE CHAINS
# ============================================================

if not df.empty:

    eligible = df[
        df.Coverage_passed
        & df.UniProt_sequence_matches
    ].copy()

    eligible = eligible.sort_values(
        [
            "Accession",
            "Reported_coverage",
            "Resolution_A",
            "PDB_ID",
            "Chain"
        ],
        ascending=[
            True, False, True, True, True
        ]
    )

    selected = eligible.drop_duplicates(
        "Accession",
        keep="first"
    ).copy()

else:

    eligible = df.copy()
    selected = df.copy()

eligible.to_csv(
    OUT / "eligible_xray_candidates.csv",
    index=False
)

selected.to_csv(
    OUT / "selected_xray_references.csv",
    index=False
)

# ============================================================
# 6. REPORT EXPERIMENTAL REFERENCE AVAILABILITY
# ============================================================

status = {

    "step": "32E.1",

    "inventory_completed":
        len(protein_audit) == len(natural),

    "natural_controls": len(natural),

    "successful_uniprot_queries":
        len(protein_audit),

    "failed_queries": len(errors),

    "xray_candidate_chains": len(df),

    "eligible_candidate_chains":
        len(eligible),

    "selected_reference_proteins":
        len(selected),

    "selected_unique_pdb_entries":
        int(selected.PDB_ID.nunique()),

    "maximum_resolution_A":
        MAX_RESOLUTION,

    "minimum_reported_coverage":
        MIN_COVERAGE,

    "experimental_coordinates_downloaded":
        False,

    "experimental_chain_sequence_verified":
        False,

    "experimental_ramachandran_completed":
        False,

    "experimental_rmsd_completed":
        False,

    "publication_ready": False
}

(OUT / "STEP32E1_STATUS.json").write_text(
    json.dumps(status, indent=2)
)

print("\n" + "=" * 70)
print("SELECTED EXPERIMENTAL X-RAY REFERENCES")
print("=" * 70)

if not selected.empty:

    print(
        selected[[
            "Accession",
            "PDB_ID",
            "Chain",
            "Resolution_A",
            "Reported_coverage"
        ]].round(4).to_string(index=False)
    )

    print(
        "\nMean resolution:",
        selected.Resolution_A.mean(),
        "Å"
    )

    print(
        "Mean reported coverage:",
        100 * selected.Reported_coverage.mean(),
        "%"
    )

else:

    print("No eligible experimental references found.")

print("\n" + "=" * 70)
print("STEP 32E.1 — FINAL STATUS")
print("=" * 70)

print(json.dumps(status, indent=2))

print("\nSaved:", OUT)