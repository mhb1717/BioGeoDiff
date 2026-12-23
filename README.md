# BioGeoDiff Integrated

**Geometry-aware protein sequence and backbone modeling**

BioGeoDiff integrates an EGNN–Transformer–EGNN geometry branch, learnable backbone reconstruction and a pretrained ESM-IF1 inverse-folding decoder through residual logit fusion.

![BioGeoDiff integrated architecture](assets/architecture.png)

The architecture figure is the manuscript schematic; the implementation predicts coordinate velocity and is authoritative.

## Repository contents

```text
models/             Integrated model architecture and geometry operators
pipeline/
  data/             Data preparation and homology-aware splitting
  training/         Integrated model training
  generation/       Sequence and backbone generation, refinement
  validation/       Held-out evaluation and structural validation
  properties/       Biophysical and predicted biological properties
  analysis/         Figures and statistics
  benchmarks/       Contextual ProteinMPNN baseline
checkpoints/        Checkpoint collection instructions and manifest
notebooks/          Google Colab workflow
reported_results/   Recorded manuscript results and provenance
assets/             Architecture figure
docs/               Reproducibility and manual GitHub upload
tests/              Source integrity tests
run.py             Experiment launcher
```

This repository focuses on the final integrated model. Its geometry equations, loss, reconstruction module, fusion network and sampling protocol are preserved from the original experiment. The geometry initializer and fine-tuned inverse-folding decoder are required trained dependencies, not separate models proposed in this release.

## Installation

Open the repository in Google Colab with a GPU runtime. Mount Google Drive and set the experiment root to the existing folder containing the dataset and original checkpoints. The root is **separate** from this GitHub repository.

```bash
python -m pip install -r requirements.txt
python run.py list
python -m unittest discover -s tests -v
```

Use the GPU-compatible PyTorch already installed in the runtime. The dependency file is not a verified historical lockfile. Additional tools, such as MMseqs2, DSSP, CCTBX and TM-align, are stage-specific. See [reproducibility](docs/REPRODUCIBILITY.md).

## Checkpoints

The [checkpoints folder](checkpoints/README.md) explains the three required trained files and provides a collection command that verifies the original checksums.

```bash
export BIOGEODIFF_ROOT="/actual/experiment/root"
python run.py collect-checkpoints
python run.py check --deep
```

If restoring weights from the checkpoints folder into a separate data root, run `python run.py restore-checkpoints` before `check`. Actual weights and large datasets are not included in this source-only archive.

## Training, evaluation and generation

Train on a separate copy of the experiment, preserving the original reported checkpoint.

```bash
python run.py train --confirm-training
```

The original training protocol uses five epochs and selects a checkpoint by reconstructed-backbone validation perplexity. The commands below intentionally use the original selected checkpoint, rather than silently evaluating a newly trained one:

```bash
python run.py test
python run.py ablation
python run.py generate
python run.py refine
python run.py fold
```

See the [Colab notebook](notebooks/BioGeoDiff_Integrated_Colab.ipynb) and `python run.py list` for data, structure and property analysis commands. Some analyses require intermediate outputs; two exact Ramachandran scripts must also be recovered from the original experiment directory.

## Reported performance

The generative dataset comprises 7,468 training, 1,242 validation and 1,252 held-out proteins. Recorded sequence recovery and perplexity under matched inverse-folding protocols are:

| Protocol | Recovery (%) | Perplexity |
|---|---:|---:|
| ESM-IF1, native | 46.5690 | 5.4900 |
| Geometry only, native | 14.7546 | 15.6453 |
| Integrated, native | 46.5141 | 5.5195 |
| ESM-IF1, reconstructed | 32.5403 | 9.0489 |
| Integrated, reconstructed | 33.5329 | 8.5690 |

The pretrained decoder protocols use teacher forcing. The reconstructed-backbone gain is 0.993 percentage points, while native-backbone fusion does not improve recovery. Full [recorded results](reported_results/README.md) include the noisy protocols and paired inference contrasts.

The unconditional experiment generated 100 unique sequences. Local geometry improved with refinement, but global agreement, stereochemistry and confidence remain limitations. Property predictions are computational assessments, not validated biological activity or safety. The repository does not represent unfinished comparable database benchmarks, retraining ablations, validated docking or experimental assays as completed.

## Citation, data and license

Cite the BioGeoDiff manuscript when final bibliographic details are available. The original source data and pretrained weights retain their own terms. A license for this repository should be selected by the authors before public release. See [manual upload instructions](docs/GITHUB_UPLOAD.md).

This release was statically verified; it has not been retrained or reevaluated on a GPU in this packaging environment.
