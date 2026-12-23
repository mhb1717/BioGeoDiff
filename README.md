# BioGeoDiff: Integrated Geometric Diffusion for Protein Design

BioGeoDiff is a geometry-aware deep learning framework for joint protein sequence and backbone modeling. The framework integrates equivariant graph neural networks, Transformer-based global representation learning, learnable backbone reconstruction, and a pretrained ESM-IF1 inverse-folding decoder through residual logit fusion.

BioGeoDiff supports protein sequence prediction, backbone generation, geometric refinement, structural validation, and computational characterization of biophysical properties.

## Model Architecture

![BioGeoDiff Architecture](assets/architecture.png)

The BioGeoDiff framework comprises five principal components:

- **Embedding and condition encoder:** Encodes amino acid tokens, diffusion timesteps, and available biological property annotations.
- **Geometric diffusion network:** Integrates EGNN layers with Transformer-based attention to capture local and global structural relationships.
- **Learnable backbone reconstruction:** Reconstructs backbone nitrogen and carbon atoms from Cα coordinates using local geometric representations.
- **Inverse-folding decoder:** Incorporates pretrained ESM-IF1 representations for structure-informed protein sequence prediction.
- **Residual logit fusion:** Combines geometric and inverse-folding predictions to generate final amino acid logits.

The coordinate diffusion network employs velocity parameterization for structural denoising.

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
| `models/` | Integrated model architecture and geometric operators |
| `pipeline/data/` | Dataset preparation and homology-aware partitioning |
| `pipeline/training/` | Integrated model training |
| `pipeline/generation/` | Protein sequence and backbone generation |
| `pipeline/validation/` | Model evaluation and structural validation |
| `pipeline/properties/` | Biophysical and biological property assessment |
| `pipeline/analysis/` | Statistical analysis and visualization |
| `pipeline/benchmarks/` | Comparative benchmark utilities |
| `checkpoints/` | Model checkpoints and integrity verification |
| `notebooks/` | Google Colab workflow |
| `reported_results/` | Recorded experimental results |
| `assets/` | Architecture figure |
| `docs/` | Reproducibility documentation |
| `tests/` | Source integrity and consistency tests |

## Dataset

The BioGeoDiff dataset integrates protein sequences, structural information, and available biological annotations. Homology-aware partitioning was employed to reduce sequence redundancy and prevent cluster overlap between training, validation, and testing subsets.

| Dataset | Number of proteins |
|---|---:|
| Training | 7,468 |
| Validation | 1,242 |
| Testing | 1,252 |
| **Total** | **9,962** |

The original dataset files and associated structural annotations are required to reproduce the reported experiments.

## Installation

BioGeoDiff was developed using Python and PyTorch with GPU acceleration. Google Colab or a CUDA-compatible computing environment is recommended.

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

### Principal Dependencies

- PyTorch
- PyTorch Geometric
- fair-esm
- Transformers
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Biopython
- Matplotlib
- Seaborn
- UMAP

Additional structural analysis tools include MMseqs2, DSSP, CCTBX, and TM-align.

## Configuration

Configure the experiment root to point to the directory containing the original datasets, checkpoints, and experimental outputs.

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

The `checkpoints/` directory contains instructions for organizing the trained BioGeoDiff model and its required initialization weights.

| Checkpoint | Description |
|---|---|
| `integrated_model.pt` | Selected trained BioGeoDiff model |
| `geometry_initializer.pt` | Geometry branch initialization weights |
| `inverse_folding_decoder.pt` | Fine-tuned inverse-folding decoder weights |

Collect the original trained weights:

```bash
python run.py collect-checkpoints
```

Restore checkpoints into the experiment directory:

```bash
python run.py restore-checkpoints
```

Checkpoint integrity is verified using SHA-256 checksums.

The actual trained weights must be obtained separately from the source code.

## Model Training

Train the integrated BioGeoDiff framework:

```bash
python run.py train --confirm-training
```

The original integrated training protocol consists of five epochs with validation-based checkpoint selection.

The training objective combines:

- Amino acid sequence prediction
- Coordinate velocity estimation
- Local geometric constraints
- Backbone reconstruction
- Residual logit fusion

A separate experiment directory is recommended for retraining to preserve the original reported checkpoint.

## Model Evaluation

Evaluate the selected trained BioGeoDiff checkpoint:

```bash
python run.py test
```

Perform inference-based component analysis:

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

Predict structures from generated sequences using ESMFold:

```bash
python run.py fold
```

Generated proteins can subsequently be evaluated using structural, geometric, sequence-derived, and biophysical descriptors.

## Experimental Results

The following results were obtained using the original selected integrated BioGeoDiff model checkpoint.

| Model | Backbone Input | Sequence Recovery (%) | Perplexity |
|---|---|---:|---:|
| Geometry branch | Native | 14.755 | 15.645 |
| BioGeoDiff | Native | 46.514 | 5.519 |
| ESM-IF1 | Reconstructed | 32.540 | 9.049 |
| BioGeoDiff | Reconstructed | **33.533** | **8.569** |

BioGeoDiff demonstrates improved sequence recovery and reduced perplexity under the reconstructed-backbone protocol through the integration of geometric representations and pretrained inverse-folding information.

The decoder-based evaluation employs teacher forcing. These results therefore represent inverse-folding performance rather than unconditional generation accuracy.

Additional experimental results and complete protocol-level comparisons are available in the [`reported_results/`](reported_results/) directory.

## Structural Validation

BioGeoDiff incorporates multiple structural assessment approaches to characterize generated protein backbones.

These include:

- Consecutive Cα distances
- Peptide bond geometry
- Radius of gyration
- Structural compactness
- Nonlocal residue contacts
- Secondary structure composition
- Ramachandran analysis
- Root mean square deviation
- TM-score
- Global distance test
- Residue-level structural deviation
- Contact map agreement
- Pairwise distance distributions
- Independent ESMFold structure prediction

Raw generated, geometrically refined, and independently refolded structures are evaluated separately.

## Biophysical and Biological Property Analysis

BioGeoDiff includes computational utilities for characterizing protein sequence properties and predicted biological characteristics.

### Sequence and Physicochemical Properties

- Amino acid composition
- Dipeptide composition
- Molecular weight
- Isoelectric point
- Hydropathicity
- Aromaticity
- Instability index
- Sequence entropy
- Hydrophobic fraction
- Charge at physiological pH

### Biological Property Prediction

- Predicted solubility
- Predicted toxicity
- Subcellular localization
- Membrane association

These outputs represent computational property estimates rather than experimentally confirmed biological characteristics.

## Sequence and Structural Diversity

The unconditional generation experiment produced 100 unique protein sequences.

The diversity analysis includes:

- Amino acid composition comparison
- Sequence complexity
- Exact sequence novelty
- Physicochemical feature distributions
- Structural descriptor distributions
- Principal component analysis
- t-distributed stochastic neighbor embedding
- Uniform manifold approximation and projection

## Google Colab

A Google Colab workflow is available in:

[`notebooks/BioGeoDiff_Integrated_Colab.ipynb`](notebooks/BioGeoDiff_Integrated_Colab.ipynb)

The notebook includes:

- Environment configuration
- Dependency installation
- Dataset verification
- Checkpoint collection and validation
- Model evaluation
- Protein generation
- Structural refinement
- Independent structure prediction

## Reproducibility

Detailed reproducibility instructions are available in:

[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)

The repository preserves the original integrated architecture, training objective, evaluation protocols, and recorded experimental results.

Reproduction requires the authentic dataset, trained checkpoints, and associated experimental inputs. The final Ramachandran validation scripts must also be retrieved from the original experiment directory.

Run the source integrity tests:

```bash
python -m unittest discover -s tests -v
```

The distributed source code has passed seven static integrity tests. Full GPU execution has not been independently repeated for this repository release.

## Limitations and Future Directions

BioGeoDiff provides a computational framework for geometry-aware protein sequence and backbone modeling.

Although geometric refinement improves local backbone quality, further optimization of global folding consistency and stereochemical accuracy remains necessary.

Future research directions include:

- Larger and more diverse structural training datasets
- Improved geometric constraints during diffusion
- Enhanced sequence–structure consistency
- Improved biological conditioning
- Independent comparative benchmarking
- Experimental validation of generated proteins

## Citation

If you use BioGeoDiff in your research, please cite the associated manuscript and acknowledge this repository.

## License

Third-party datasets, pretrained models, and software remain subject to their respective licenses. The BioGeoDiff repository license is subject to author approval.

## Acknowledgments

BioGeoDiff builds upon computational methods and publicly available resources developed by the protein modeling and structural bioinformatics research communities, including ESM, UniProt, AlphaFold, MMseqs2, and associated structural analysis tools.
