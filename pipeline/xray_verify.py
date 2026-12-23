# ============================================================
# BIOGEODIFF V6
# STEP 32E.2 — EXPERIMENTAL STRUCTURE VERIFICATION
# ============================================================

from pathlib import Path
import json
import time
import hashlib
import requests
import numpy as np
import pandas as pd

from tqdm.auto import tqdm
from Bio.PDB import MMCIFParser, PDBIO, Select
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1
from Bio.Align import PairwiseAligner

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

OUT = ROOT / "results/step32e_xray_reference"

CIF_DIR = OUT / "mmcif"
PDB_DIR = OUT / "verified_chains"
MAP_DIR = OUT / "residue_mapping"
CACHE = OUT / "verification_checkpoints"

for directory in [
    CIF_DIR, PDB_DIR, MAP_DIR, CACHE
]:
    directory.mkdir(parents=True, exist_ok=True)

MAX_RESOLUTION = 2.5
MIN_COVERAGE = 0.80
MIN_IDENTITY = 0.98

print("=" * 70)
print("BIOGEODIFF — EXPERIMENTAL STRUCTURE VERIFICATION")
print("=" * 70)

# ============================================================
# 1. LOAD REFERENCE INVENTORY
# ============================================================

selected = pd.read_csv(
    OUT / "selected_xray_references.csv"
)

eligible = pd.read_csv(
    OUT / "eligible_xray_candidates.csv"
)

manifest = pd.read_csv(
    ROOT / "results/step32a_esmfold/"
    "9f6e98bd8671ac19d658/manifest.csv"
)

natural = manifest[
    manifest.Group == "natural"
].copy()

natural["Accession"] = (
    natural.ID.astype(str)
    .str.replace(r"^natural_", "", regex=True)
)

sequences = dict(zip(
    natural.Accession,
    natural.Sequence
))

assert selected.Accession.is_unique
assert len(selected) > 0

print("Selected reference proteins:", len(selected))
print("Available candidate chains:", len(eligible))

# ============================================================
# 2. DOWNLOAD EXPERIMENTAL MMCIF FILES
# ============================================================

def download_cif(pdb_id):

    path = CIF_DIR / f"{pdb_id.upper()}.cif"

    if path.exists():

        try:
            MMCIF2Dict(str(path))
            return path
        except Exception:
            path.unlink()

    url = (
        "https://files.rcsb.org/download/"
        f"{pdb_id.upper()}.cif"
    )

    last_error = None

    for attempt in range(3):

        try:

            response = requests.get(
                url,
                timeout=60
            )

            response.raise_for_status()

            temporary = path.with_suffix(".tmp")

            temporary.write_bytes(
                response.content
            )

            MMCIF2Dict(str(temporary))

            temporary.replace(path)

            return path

        except Exception as error:

            last_error = error
            time.sleep(2 ** attempt)

    raise RuntimeError(str(last_error))

# ============================================================
# 3. ALIGNMENT CONFIGURATION
# ============================================================

aligner = PairwiseAligner()

aligner.mode = "global"
aligner.match_score = 3
aligner.mismatch_score = -4
aligner.open_gap_score = -10
aligner.extend_gap_score = -0.5

parser = MMCIFParser(
    QUIET=True,
    auth_chains=True,
    auth_residues=True
)

def cif_values(data, key):

    values = data.get(key, [])

    if isinstance(values, str):
        return [values]

    return values

# ============================================================
# 4. CHAIN EXPORT SELECTOR
# ============================================================

class ChainSelector(Select):

    def __init__(self, chain_id, residue_ids):

        self.chain_id = chain_id
        self.residue_ids = set(residue_ids)

    def accept_model(self, model):

        return model.id == 0

    def accept_chain(self, chain):

        return chain.id == self.chain_id

    def accept_residue(self, residue):

        return residue.id in self.residue_ids

    def accept_atom(self, atom):

        return (
            atom.element not in {"H", "D"}
        )

# ============================================================
# 5. VERIFY INDIVIDUAL EXPERIMENTAL CHAIN
# ============================================================

def verify_candidate(row, reference_sequence):

    accession = str(row.Accession)
    pdb_id = str(row.PDB_ID).upper()
    chain_id = str(row.Chain)

    cif_path = download_cif(pdb_id)

    metadata = MMCIF2Dict(str(cif_path))

    methods = cif_values(
        metadata,
        "_exptl.method"
    )

    if "X-RAY DIFFRACTION" not in [
        str(x).upper() for x in methods
    ]:

        raise ValueError(
            f"Not an X-ray structure: {methods}"
        )

    resolutions = []

    for value in cif_values(
        metadata,
        "_refine.ls_d_res_high"
    ):

        try:
            resolutions.append(float(value))
        except ValueError:
            pass

    if not resolutions:

        raise ValueError(
            "Experimental resolution unavailable"
        )

    resolution = min(resolutions)

    if not 0 < resolution <= MAX_RESOLUTION:

        raise ValueError(
            f"Resolution rejected: {resolution}"
        )

    structure = parser.get_structure(
        pdb_id,
        str(cif_path)
    )

    model = structure[0]

    if chain_id not in model:

        raise ValueError(
            f"Chain {chain_id} unavailable"
        )

    chain = model[chain_id]

    # Standard resolved amino acids with CA atoms.
    residues = [
        residue for residue in chain
        if residue.id[0] == " "
        and "CA" in residue
        and seq1(residue.resname) != "X"
    ]

    if not residues:

        raise ValueError(
            "No resolved amino-acid coordinates"
        )

    resolved_sequence = "".join(
        seq1(residue.resname)
        for residue in residues
    )

    alignment = aligner.align(
        reference_sequence,
        resolved_sequence
    )[0]

    mapping = []

    for ref_block, exp_block in zip(
        alignment.aligned[0],
        alignment.aligned[1]
    ):

        ref_start, ref_end = map(
            int, ref_block
        )

        exp_start, exp_end = map(
            int, exp_block
        )

        assert (
            ref_end - ref_start
            == exp_end - exp_start
        )

        for ref_i, exp_i in zip(
            range(ref_start, ref_end),
            range(exp_start, exp_end)
        ):

            residue = residues[exp_i]

            identical = (
                reference_sequence[ref_i]
                == resolved_sequence[exp_i]
            )

            complete_backbone = all(
                atom in residue
                for atom in ["N", "CA", "C", "O"]
            )

            mapping.append({

                "Reference_index": ref_i,

                "Reference_position": ref_i + 1,

                "Experimental_index": exp_i,

                "Experimental_resseq":
                    int(residue.id[1]),

                "Insertion_code":
                    str(residue.id[2]).strip(),

                "Reference_AA":
                    reference_sequence[ref_i],

                "Experimental_AA":
                    resolved_sequence[exp_i],

                "Identical": identical,

                "Backbone_complete":
                    complete_backbone,

                "CA_x": float(
                    residue["CA"].coord[0]
                ),

                "CA_y": float(
                    residue["CA"].coord[1]
                ),

                "CA_z": float(
                    residue["CA"].coord[2]
                )
            })

    mapped = pd.DataFrame(mapping)

    if mapped.empty:

        raise ValueError(
            "No aligned residue positions"
        )

    identity = float(
        mapped.Identical.mean()
    )

    exact = mapped[
        mapped.Identical
    ].copy()

    coverage = (
        len(exact) / len(reference_sequence)
    )

    if identity < MIN_IDENTITY:

        raise ValueError(
            f"Sequence identity too low: {identity:.4f}"
        )

    if coverage < MIN_COVERAGE:

        raise ValueError(
            f"Resolved coverage too low: {coverage:.4f}"
        )

    coords = exact[
        ["CA_x", "CA_y", "CA_z"]
    ].to_numpy()

    assert np.isfinite(coords).all()

    assert exact.Reference_index.is_unique
    assert exact.Experimental_index.is_unique

    # Preserve the experimental protein chain.
    # Do not alter its atomic coordinates.

    pdb_path = PDB_DIR / f"{accession}.pdb"

    io = PDBIO()
    io.set_structure(structure)

    io.save(
        str(pdb_path),
        ChainSelector(
            chain_id,
            [r.id for r in residues]
        )
    )

    mapping_path = (
        MAP_DIR / f"{accession}.csv"
    )

    mapped.to_csv(
        mapping_path,
        index=False
    )

    return {

        "Accession": accession,

        "PDB_ID": pdb_id,

        "Chain": chain_id,

        "Experimental_method":
            "X-RAY DIFFRACTION",

        "Resolution_A": resolution,

        "Reference_length":
            len(reference_sequence),

        "Resolved_CA_residues":
            len(residues),

        "Aligned_residues":
            len(mapped),

        "Identical_aligned_residues":
            len(exact),

        "Sequence_identity":
            identity,

        "Resolved_reference_coverage":
            coverage,

        "Complete_backbone_fraction":
            float(
                exact.Backbone_complete.mean()
            ),

        "Reported_coverage":
            float(row.Reported_coverage),

        "CIF_path": str(cif_path),

        "Verified_PDB_path":
            str(pdb_path),

        "Residue_mapping_path":
            str(mapping_path),

        "CIF_sha256":
            hashlib.sha256(
                cif_path.read_bytes()
            ).hexdigest(),

        "success": True
    }

# ============================================================
# 6. VERIFY REFERENCES WITH FALLBACK CANDIDATES
# ============================================================

results = []
attempts = []
failures = []

for selected_row in tqdm(
    selected.itertuples(index=False),
    total=len(selected),
    desc="Verifying experimental structures"
):

    accession = str(selected_row.Accession)

    sequence = str(sequences[accession])

    candidates = eligible[
        eligible.Accession == accession
    ].copy()

    candidates = candidates.sort_values(
        [
            "Reported_coverage",
            "Resolution_A",
            "PDB_ID",
            "Chain"
        ],
        ascending=[
            False, True, True, True
        ]
    )

    # Limit fallback attempts to avoid unnecessary downloads.
    candidates = candidates.head(10)

    checkpoint = CACHE / f"{accession}.json"

    if checkpoint.exists():

        cached = json.loads(
            checkpoint.read_text()
        )

        if (
            cached.get("success")
            and Path(
                cached["Verified_PDB_path"]
            ).exists()
            and Path(
                cached["Residue_mapping_path"]
            ).exists()
            and Path(
                cached["CIF_path"]
            ).exists()
            and cached["Sequence_identity"]
                >= MIN_IDENTITY
            and cached["Resolved_reference_coverage"]
                >= MIN_COVERAGE
        ):

            results.append(cached)
            continue

    verified = False

    for candidate in candidates.itertuples(
        index=False
    ):

        try:

            result = verify_candidate(
                candidate,
                sequence
            )

            results.append(result)

            temporary = checkpoint.with_suffix(
                ".tmp"
            )

            temporary.write_text(
                json.dumps(result, indent=2)
            )

            temporary.replace(checkpoint)

            attempts.append({
                "Accession": accession,
                "PDB_ID": candidate.PDB_ID,
                "Chain": candidate.Chain,
                "success": True,
                "Error": ""
            })

            verified = True
            break

        except Exception as error:

            attempts.append({
                "Accession": accession,
                "PDB_ID": candidate.PDB_ID,
                "Chain": candidate.Chain,
                "success": False,
                "Error": str(error)
            })

    if not verified:

        failures.append({
            "Accession": accession,
            "Error":
                "No tested candidate passed verification"
        })

# ============================================================
# 7. SAVE VERIFIED EXPERIMENTAL REFERENCES
# ============================================================

df = pd.DataFrame(results)

df.to_csv(
    OUT / "verified_xray_references.csv",
    index=False
)

pd.DataFrame(
    attempts,
    columns=[
        "Accession", "PDB_ID", "Chain",
        "success", "Error"
    ]
).to_csv(
    OUT / "verification_attempts.csv",
    index=False
)

pd.DataFrame(
    failures,
    columns=["Accession", "Error"]
).to_csv(
    OUT / "failed_reference_proteins.csv",
    index=False
)

# ============================================================
# 8. QUALITY CONTROL AND SUMMARY
# ============================================================

if not df.empty:

    assert df.Accession.is_unique

    assert (
        df.Sequence_identity >= MIN_IDENTITY
    ).all()

    assert (
        df.Resolved_reference_coverage
        >= MIN_COVERAGE
    ).all()

    assert (
        df.Resolution_A <= MAX_RESOLUTION
    ).all()

    summary = {

        "Verified_proteins": len(df),

        "Mean_resolution_A":
            float(df.Resolution_A.mean()),

        "Mean_sequence_identity_pct":
            float(
                100 * df.Sequence_identity.mean()
            ),

        "Mean_resolved_coverage_pct":
            float(
                100 *
                df.Resolved_reference_coverage.mean()
            ),

        "Mean_complete_backbone_pct":
            float(
                100 *
                df.Complete_backbone_fraction.mean()
            ),

        "Total_identical_mapped_residues":
            int(
                df.Identical_aligned_residues.sum()
            )
    }

else:

    summary = {
        "Verified_proteins": 0
    }

(OUT / "verification_summary.json").write_text(
    json.dumps(summary, indent=2)
)

status = {

    "step": "32E.2",

    "processing_completed": True,

    "expected_reference_proteins":
        len(selected),

    "verified_reference_proteins":
        len(df),

    "failed_reference_proteins":
        len(failures),

    "minimum_sequence_identity":
        MIN_IDENTITY,

    "minimum_resolved_coverage":
        MIN_COVERAGE,

    "maximum_resolution_A":
        MAX_RESOLUTION,

    "experimental_coordinates_downloaded":
        bool(len(df)),

    "experimental_chain_sequence_verified":
        bool(len(df)),

    "residue_mapping_completed":
        bool(len(df)),

    "experimental_ramachandran_completed":
        False,

    "experimental_rmsd_completed":
        False,

    "original_coordinates_modified":
        False,

    "publication_ready": False
}

(OUT / "STEP32E2_STATUS.json").write_text(
    json.dumps(status, indent=2)
)

print("\n" + "=" * 70)
print("VERIFIED EXPERIMENTAL X-RAY STRUCTURES")
print("=" * 70)

if not df.empty:

    print(df[[
        "Accession",
        "PDB_ID",
        "Chain",
        "Resolution_A",
        "Sequence_identity",
        "Resolved_reference_coverage",
        "Complete_backbone_fraction"
    ]].round(6).to_string(index=False))

else:

    print("No experimental structures passed verification.")

print("\nVERIFICATION SUMMARY")

print(json.dumps(summary, indent=2))

print("\n" + "=" * 70)
print("STEP 32E.2 — FINAL STATUS")
print("=" * 70)

print(json.dumps(status, indent=2))

print("\nSaved:", OUT)