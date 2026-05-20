# Topology-Aware Neural Collapse for Generalized Category Discovery on Graphs (KDD 2026)

<p align="center">
  Official implementation of the KDD 2026 paper<br>
  <strong>Topology-Aware Neural Collapse for Generalized Category Discovery on Graphs</strong>
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.20309418">
    <img src="https://zenodo.org/badge/DOI/10.5281/zenodo.20309418.svg" alt="DOI">
  </a>
</p>

## Abstract

![TopoNC framework](./assets/framework.png)

Learning a stable yet highly discriminative representation space that can simultaneously recognize known categories and discover novel ones from limited labeled data is fundamental to Generalized Category Discovery (GCD) on graphs. Recently, Neural Collapse (NC) theory has emerged as a powerful geometric principle for GCD, yielding maximally separated and well-structured class representations by encouraging feature embeddings to converge toward Simplex Equiangular Tight Frame (Simplex ETF) prototypes.

However, when extending this paradigm to graph-structured data, a critical challenge arises. Graph representations are inherently shaped by topological dependencies, where neighborhood-based message passing enforces local smoothness among connected nodes. This topology-induced smoothing conflicts with the strict geometric convergence required by Simplex ETF, making neural collapse difficult to realize on graphs.

To address this issue, we propose TopoNC, a topology-aware neural collapse framework for Graph GCD. Specifically, it fixes Simplex ETF prototypes as global geometric targets and introduces a Dual-Stream Encoder that decouples topology smoothing from feature-discriminative learning, adaptively balancing the two streams via a gating mechanism. In addition, we design a Topology-Conditioned Pseudo-Labeling strategy that integrates Sinkhorn-based global balancing, Old-Class Top-K Admission Masking, and Neighborhood-Consensus Screening, to reliably guide feature collapse. Extensive experiments on several benchmark datasets demonstrate that TopoNC consistently outperforms existing methods, highlighting the importance of topology-aware neural collapse for Graph GCD.

## Contents

This repository contains:

- TopoNC training code and checkpoint-only evaluation code.
- Pretrained checkpoints for the released datasets.
- Baseline implementations used for comparison.
- Environment and reproducibility snapshots.

## Repository Structure

```text
.
|-- Model/
|   |-- train.py              # Train TopoNC
|   |-- checkpoints.py        # Evaluate a saved TopoNC checkpoint
|   |-- model.py              # TopoNC model, encoder, prototypes, and losses
|   |-- data_loader.py        # Graph GCD data loading and mask construction
|   |-- utils.py              # Training and evaluation utilities
|   |-- configs.json          # Dataset-specific TopoNC hyperparameters
|   `-- checkpoints/          # Provided checkpoints
|-- Compare/                  # Baseline implementations
|   |-- GCD/
|   |-- GCN/
|   |-- GGCD/
|   |-- NCGCD/
|   |-- ProtoGCD/
|   |-- SimGCD/
|   `-- SSKM/
|-- assets/
|   `-- framework.png
`-- reproducibility/          # Environment files and system/package snapshots
```

## Quick Start

Create the environment:

```bash
conda env create -f reproducibility/environment.yml
conda activate toponc
```

Train TopoNC:

```bash
cd Model
python train.py --dataset Cora --root ./dataset
```

Evaluate a provided checkpoint without retraining:

```bash
cd Model
python checkpoints.py --dataset Cora --root ./dataset
```

## Supported Datasets

The released TopoNC scripts support:

- `Cora`
- `Computers`
- `Photo`
- `Wiki`
- `CS`
- `Physics`

Datasets are loaded through PyTorch Geometric. If a dataset is not already present, it will be downloaded under the directory passed to `--root`.

## Environment

The experiment environment is summarized in `reproducibility/README_env.md`. Raw system, GPU, and package snapshots are also provided:

- `reproducibility/system_info.txt`
- `reproducibility/gpu_info.txt`
- `reproducibility/torch_info.txt`

### Conda

Create the conda environment from the exported environment file:

```bash
conda env create -f reproducibility/environment.yml
conda activate toponc
```

The environment name is recorded in the `name:` field of `reproducibility/environment.yml`. You may edit that field before creation if you prefer another name.

### pip

For a pip-based setup with CUDA 12.8, install PyTorch first:

```bash
pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
```

Then install the remaining dependencies:

```bash
pip install -r reproducibility/requirements.txt
```

If your CUDA driver does not support this wheel, install a PyTorch build compatible with your system and keep the remaining package versions as close as possible.

## Train TopoNC

Run training from `Model/` so the local `configs.json` file is resolved correctly:

```bash
cd Model
python train.py --dataset Cora --root ./dataset
```

Dataset-specific hyperparameters are loaded from `Model/configs.json`. Training logs are mirrored to `Model/train.log`.

## Evaluate Checkpoints

Provided checkpoints are stored in `Model/checkpoints/`:

```text
Cora_epoch106_seed42.pt
Computers_epoch049_seed42.pt
Photo_epoch055_seed42.pt
Wiki_epoch017_seed42.pt
CS_epoch031_seed42.pt
Physics_epoch030_seed42.pt
```

Evaluate one checkpoint by dataset name:

```bash
cd Model
python checkpoints.py --dataset Cora --root ./dataset
```

`checkpoints.py` selects the checkpoint matching the dataset name, rebuilds the dataset split and model shape, and loads the saved weights. Evaluation logs are mirrored to `Model/eval.log`.

To ignore arguments stored in the checkpoint and use the current CLI/config values:

```bash
python checkpoints.py --dataset Cora --root ./dataset --ignore_checkpoint_args
```

## Run Baselines

Each baseline has its own entry point and local `configs.json`. Run a baseline from its own directory:

```bash
cd Compare/GCD
python train.py --dataset Cora --root ./data
```

Available baselines:

- `Compare/GCD/train.py`
- `Compare/GCN/train.py`
- `Compare/GGCD/train.py`
- `Compare/NCGCD/train.py`
- `Compare/ProtoGCD/train.py`
- `Compare/SimGCD/train.py`
- `Compare/SSKM/SSKM.py`

All released baseline entry points use `--root` for the dataset directory.

## Protocol

TopoNC follows a transductive full-graph Graph GCD protocol:

- Classes are split into old and new subsets using `--class_split_seed`.
- Labeled nodes are sampled only from old training classes.
- The labeled-node ratio is controlled by `--prop_train_labels`.
- Node sampling is controlled by `--sampling_seed`.

The reported metrics are:

- `Old`: accuracy on old-class nodes.
- `New`: accuracy on novel-class nodes.
- `All`: accuracy over old and novel classes together.

Training scripts keep the top three test records ranked by `All` accuracy.

## Citation

Please cite our paper if you find this repository useful:

The archived code release is available at https://doi.org/10.5281/zenodo.20309418.

```bibtex
@inproceedings{toponc2026,
  title     = {Topology-Aware Neural Collapse for Generalized Category Discovery on Graphs},
  author    = {Xi, Xuanzhi and Zhang, Zhong and Wang, Hongliang and Zhang, Tongze and hu, hongchao and Yang, Qinli and Shao, Junming},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](./LICENSE) for details.
