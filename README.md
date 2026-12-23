# BioGeoDiff: Integrated Geometric Diffusion for Protein Design

BioGeoDiff is a geometry-aware deep learning framework for joint protein sequence and backbone modeling. The framework integrates equivariant graph neural networks, Transformer-based global feature learning, learnable backbone reconstruction, and a pretrained ESM-IF1 inverse-folding decoder through residual logit fusion.

The framework supports protein backbone generation, sequence prediction, geometric refinement, structural assessment, and computational characterization of biophysical properties.

## Model Architecture

![BioGeoDiff Architecture](assets/architecture.png)

BioGeoDiff consists of five principal components:

- **Embedding and condition encoder:** Encodes amino acid tokens, diffusion timesteps, and available biological property information.
- **Geometric diffusion network:** Combines EGNN layers and Transformer attention for local and global structural representation learning.
- **Backbone reconstruction:** Reconstructs backbone nitrogen and carbon atoms from Cα coordinates using learnable local geometric representations.
- **Inverse-folding decoder:** Incorporates pretrained ESM-IF1 representations for structure-informed sequence prediction.
- **Residual logit fusion:** Integrates geometric and inverse-folding predictions into final amino acid logits.

The geometric diffusion network uses velocity parameterization for coordinate denoising.

## Repository Structure

```text
BioGeoDiff/
├── models/
│   ├── integrated.py
│   └── geometry_core.py
├── pipeline/
│   ├── data/
│   ├── training/
│   ├── generation/
│   ├── validation/
│   ├── properties/
│   ├── analysis/
│   └── benchmarks/
├── checkpoints/
├── notebooks/
├── reported_results/
├── assets/
├── docs/
├── tests/
├── checkpoint_manager.py
├── requirements.txt
├── run.py
└── README.md
```

| Directory | Description |
|---|---|
| `models/` | Integrated architecture and geometric operators |
| `pipeline/data/` | Dataset preprocessing and homology-aware partitioning |
| `pipeline/training/` | Integrated model training |
| `pipeline/generation/` | Protein sequence and backbone generation |
| `pipeline/validation/` | Model evaluation and structural validation |
| `pipeline/properties/` | Biophysical and biological property assessment |
| `pipeline/analysis/` | Statistical analysis and figure generation |
| `pipeline/benchmarks/` | Comparative benchmark utilities |
| `checkpoints/` | Trained checkpoint organization and verification |
| `notebooks/` | Google Colab workflow |
| `reported_results/` | Recorded experimental results |
| `assets/` | Model architecture figure |
| `docs/` | Reproducibility documentation |
| `tests/` | Source integrity and consistency checks |

## Dataset

The BioGeoDiff generative dataset was constructed using protein sequence, structural, and available biological annotations. Homology-aware partitioning was employed to reduce sequence redundancy between training, validation, and testing subsets.

| Dataset | Number of proteins |
|---|---:|
| Training | 7,468 |
| Validation | 1,242 |
| Testing | 1,252 |
| **Total** | **9,962** |

The original dataset files and associated structural annotations are required to reproduce the reported experiments.

## Installation

BioGeoDiff was developed using Python and PyTorch with GPU acceleration. Google Colab or a CUDA-compatible computing environment is recommended.

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

Principal dependencies include:

- PyTorch
- fair-esm
- PyTorch Geometric
- Transformers
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Biopython
- Matplotlib
- Seaborn
- UMAP

Additional structural analysis requires the appropriate installation of MMseqs2, DSSP, CCTBX, and TM-align.

## Configuration

Set the experiment root to the directory containing the original datasets, checkpoints, and experimental outputs.

```bash
export BIOGEODIFF_ROOT="/path/to/BioGeoDiff_Revision"
```

Inspect the available experiment commands:

```bash
python run.py list
```

Verify the required files and dataset partitions:

```bash
python run.py check --deep
```

## Model Checkpoints

The `checkpoints/` directory is reserved for the trained integrated model and its required initialization weights.

| Checkpoint | Description |
|---|---|
| `integrated_model.pt` | Selected trained BioGeoDiff model |
| `geometry_initializer.pt` | Geometry branch initialization |
| `inverse_folding_decoder.pt` | Fine-tuned inverse-folding decoder |

The original trained weights can be collected using:

```bash
python run.py collect-checkpoints
```

To restore the checkpoints into the experiment directory:

```bash
python run.py restore-checkpoints
```

The checkpoint management utility verifies file integrity using SHA-256 checksums.

Model weights are distributed separately from the source code when available.

## Model Training

Train the integrated BioGeoDiff framework using:

```bash
python run.py train --confirm-training
```

The original integrated training protocol consists of five epochs with validation-based checkpoint selection. Training combines sequence prediction, coordinate velocity estimation, local geometric constraints, backbone reconstruction, and residual logit fusion.

A separate experiment directory is recommended when retraining to preserve the original reported checkpoint.

## Model Evaluation

Evaluate the selected trained checkpoint:

```bash
python run.py test
```

Perform paired inference-based component analysis:

```bash
python run.py ablation
```

The evaluation framework includes:

- Amino acid sequence recovery
- Perplexity
- Coordinate reconstruction error
- Velocity mean squared error
- Native and reconstructed backbone comparisons
- Diffusion timestep sensitivity
- Paired confidence interval estimation

## Protein Generation

Generate protein sequences and backbone structures:

```bash
python run.py generate
```

Perform geometric refinement:

```bash
python run.py refine
```

Predict structures from the generated sequences using ESMFold:

```bash
python run.py fold
```

The generated structures can subsequently be assessed using backbone geometry, secondary structure composition, structural similarity, and sequence-derived biophysical descriptors.

## Experimental Results

The following results were obtained using the original selected integrated model checkpoint.

| Model | Backbone input | Sequence recovery (%) | Perplexity |
|---|---|---:|---:|
| ESM-IF1 | Native | 46.569 | 5.490 |
| Geometry branch | Native | 14.755 | 15.645 |
| BioGeoDiff | Native | 46.514 | 5.519 |
| ESM-IF1 | Reconstructed | 32.540 | 9.049 |
| BioGeoDiff | Reconstructed | **33.533** | **8.569** |

BioGeoDiff improves sequence recovery and reduces perplexity relative to ESM-IF1 under the reconstructed-backbone protocol. Native-backbone performance remains comparable to the pretrained inverse-folding reference.

The decoder-based evaluation uses teacher forcing. These results represent inverse-folding performance rather than unconditional generation accuracy.

Additional numerical results are available in the [`reported_results/`](reported_results/) directory.

## Structural and Biophysical Assessment

BioGeoDiff includes computational analysis utilities for:

- Amino acid composition
- Sequence complexity and entropy
- Molecular weight
- Isoelectric point
- Hydropathicity and aromaticity
- Instability index
- Secondary structure composition
- Consecutive Cα distances
- Radius of gyration
- Structural compactness
- Contact maps and residue distance distributions
- Ramachandran analysis
- Structural agreement
- Predicted solubility and toxicity
- PCA, t-SNE, and UMAP visualization

The unconditional generation experiment produced 100 unique protein sequences. These analyses characterize the generated proteins and identify remaining limitations in structural quality.

## Google Colab

A Google Colab workflow is provided in:

[`notebooks/BioGeoDiff_Integrated_Colab.ipynb`](notebooks/BioGeoDiff_Integrated_Colab.ipynb)

The notebook provides configuration, dependency installation, checkpoint verification, model evaluation, and generation commands.

## Reproducibility

Detailed instructions are available in:

[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)

Reproduction requires the authentic dataset, trained checkpoints, and stage-specific experimental inputs. The final Ramachandran validation scripts must also be retrieved from the original experiment directory.

The provided source code has passed seven static integrity tests covering Python syntax, model component consistency, source checksums, checkpoint metadata, and reported results. Complete GPU execution has not been independently repeated for this repository release.

## Limitations

BioGeoDiff is a computational research framework. Improvements in local backbone geometry do not necessarily establish global folding accuracy or biological function.

Predicted biophysical and biological properties should not be interpreted as experimental validation. Additional structural optimization, standardized comparative benchmarking, and experimental characterization remain important directions for future investigation.

## Citation

If you use BioGeoDiff in your research, please cite the associated manuscript.

Final bibliographic information will be provided upon publication.

## License

The repository license will be specified following author approval. Third-party datasets, pretrained models, and software remain subject to their respective licenses.

## Acknowledgments

BioGeoDiff incorporates computational methods and publicly available resources developed by the protein modeling and structural bioinformatics research communities, including ESM, UniProt, AlphaFold, MMseqs2, and associated structural analysis tools.
