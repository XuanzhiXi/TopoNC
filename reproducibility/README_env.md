# Environment

Experiments were conducted on:

- OS: Ubuntu 22.04.5 LTS
- Kernel: Linux 5.15.0-117-generic
- CPU: Intel Xeon Platinum 8352V @ 2.10GHz
- Logical CPUs: 128
- Memory: 1.0 TiB
- GPU: NVIDIA vGPU (4080) -32GB
- NVIDIA Driver: 580.76.05
- CUDA version shown by `nvidia-smi`: 13.0

Python/deep learning stack:

- Python: 3.12.3
- PyTorch: 2.8.0+cu128
- PyTorch CUDA: 12.8
- cuDNN: 91002
- PyG: 2.7.0
- OGB: 1.3.6
- NumPy: 2.3.2
- SciPy: 1.17.0
- scikit-learn: 1.8.0
- pandas: 3.0.0

Note: the CUDA version shown by `nvidia-smi` reflects the driver-supported CUDA version, while `torch.version.cuda` reflects the CUDA version used by PyTorch.

See `system_info.txt`, `gpu_info.txt`, and `torch_info.txt` for raw environment snapshots.

## Environment Setup

We provide two files for environment setup:

- `reproducibility/environment.yml`: recommended for users who prefer Conda.
- `reproducibility/requirements.txt`: recommended for users who prefer pip or already have a Python environment.

Run the commands below from the repository root.

### Option 1: Create the environment with Conda

To create a new Conda environment, run:

```bash
conda env create -f reproducibility/environment.yml
conda activate toponc
```

If the environment name in `reproducibility/environment.yml` is different, replace `toponc` with the corresponding name.

### Option 2: Install dependencies with pip

If you already have a Python environment, we recommend installing PyTorch with the CUDA 12.8 wheel first:

```bash
pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
```

Then install the remaining dependencies:

```bash
pip install -r reproducibility/requirements.txt
```

### Notes

The PyTorch CUDA version used in our experiments is 12.8, while `nvidia-smi` reports CUDA 13.0 because it reflects the driver-supported CUDA version. These two values do not need to be identical.

If your local CUDA driver does not support the provided PyTorch CUDA wheel, please install a PyTorch version compatible with your driver and keep the other package versions as close as possible.
