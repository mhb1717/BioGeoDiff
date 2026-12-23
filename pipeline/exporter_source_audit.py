from google.colab import drive, files
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
import requests
import hashlib
import json
import re
import zipfile
import importlib.metadata

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

OUT = ROOT / "results/FINAL_CONFIDENCE_VERIFICATION"
OUT.mkdir(parents=True, exist_ok=True)

MODEL = "facebook/esmfold_v1"

api = HfApi()
info = api.model_info(MODEL)

sources = {}

# Original model configuration
config_path = hf_hub_download(
    repo_id=MODEL,
    filename="config.json",
    revision=info.sha
)

sources["model_config.json"] = Path(
    config_path
).read_text()

# Installed Transformers version
try:
    version = importlib.metadata.version("transformers")
except importlib.metadata.PackageNotFoundError:
    version = None

# Official source repositories
urls = {
    "original_esmfold.py":
        "https://raw.githubusercontent.com/"
        "facebookresearch/esm/main/esm/esmfold/v1/esmfold.py",

    "original_misc.py":
        "https://raw.githubusercontent.com/"
        "facebookresearch/esm/main/esm/esmfold/v1/misc.py",

    "original_categorical_mixture.py":
        "https://raw.githubusercontent.com/"
        "facebookresearch/esm/main/esm/esmfold/v1/"
        "categorical_mixture.py"
}

if version:
    urls["transformers_esmfold.py"] = (
        "https://raw.githubusercontent.com/"
        f"huggingface/transformers/v{version}/"
        "src/transformers/models/esm/modeling_esmfold.py"
    )

errors = {}

for name, url in urls.items():
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        sources[name] = response.text
        print("Retrieved:", name)
    except Exception as exc:
        errors[name] = str(exc)

# Save complete source and extract confidence-related evidence
evidence = []

pattern = re.compile(
    r"plddt|b_factors|categorical_lddt|"
    r"categorical_mixture|output_to_pdb|"
    r"compute_plddt",
    re.IGNORECASE
)

for name, source in sources.items():

    (OUT / name).write_text(source)

    lines = source.splitlines()
    selected = set()

    for i, line in enumerate(lines):
        if pattern.search(line):
            selected.update(
                range(max(0, i-4), min(len(lines), i+5))
            )

    if selected:
        evidence.append("\n" + "="*75)
        evidence.append(name)
        evidence.append("="*75)

        for i in sorted(selected):
            evidence.append(f"{i+1:5d}: {lines[i]}")

report = "\n".join(evidence)

(OUT / "confidence_source_evidence.txt").write_text(report)

status = {
    "model": MODEL,
    "retrieved_model_revision": info.sha,
    "installed_transformers_version": version,
    "source_files_retrieved": list(sources),
    "source_sha256": {
        name: hashlib.sha256(
            source.encode()
        ).hexdigest()
        for name, source in sources.items()
    },
    "retrieval_errors": errors,
    "historical_export_version_verified": False,
    "plddt_scale_conclusively_verified": False,
    "manual_source_interpretation_required": True,
    "existing_structures_modified": False,
    "new_proteins_generated": False,
    "fabricated_results": False
}

(OUT / "STATUS.json").write_text(
    json.dumps(status, indent=2)
)

ZIP = ROOT / "results/Confidence_Verification.zip"

with zipfile.ZipFile(
    ZIP, "w", zipfile.ZIP_DEFLATED
) as archive:

    for f in OUT.rglob("*"):
        if f.is_file():
            archive.write(f, f.relative_to(OUT))

print(report)
print(json.dumps(status, indent=2))
print("Saved:", OUT)

files.download(str(ZIP))