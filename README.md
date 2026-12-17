# MetroSSD and DsgSSD

MetroSSD and DsgSSD are trainable symmetric stochastic denoisers for plug-and-play (PnP) image reconstruction. Both use a DRUNet-based feature extractor and a multi-head attention predictor to learn aggregation weights. MetroSSD uses Metropolis normalization; DsgSSD uses Sreehari normalization. Each model is trained with the normalization used during reconstruction.

For a fixed reference image, each model defines a linear denoiser. The PnP solver caches the corresponding weights after warm-up and reuses them in subsequent iterations.

This repository provides the models, pretrained-weight loader, PnP-HQS and PnP-DRS solvers, and demos for deblurring, super-resolution, and MRI.

## Setup

Create an environment with Python 3.10–3.12 and install the dependencies. For example:

```bash
conda create -n ssd python=3.12.12 -y
conda activate ssd
pip install -r requirements.txt
```

The requirements pin PyTorch 2.5.1 and torchvision 0.20.1. Select a PyTorch build compatible with your hardware if the default installation is unsuitable.

Download the four pretrained checkpoints from [Hugging Face](https://huggingface.co/metrossd/MetroSSD):

```bash
bash download_weights.sh
```

This places the colour and grayscale checkpoints in `pretrained/`. Keep them alongside their corresponding configuration files, which are included in the repository. The script skips files that already exist and are nonempty.

## Run the demos

Run the commands from the repository root. Each demo accepts `--denoiser MetroSSD` (default) or `--denoiser DsgSSD`, and `--device` (default `cuda:0`; use `cpu` for CPU execution).

```bash
python demo1.py --denoiser DsgSSD     # deblurring
python demo2.py --denoiser MetroSSD   # super-resolution
python demo3.py --denoiser MetroSSD   # MRI
```

| Demo | Task and input | Solver | Warm-up |
|---|---|---|---|
| `demo1.py` | Colour deblurring, noise standard deviation 0.05 | HQS | 30 iterations |
| `demo2.py` | Colour 2× super-resolution, noise standard deviation 0.03 | HQS | 30 iterations |
| `demo3.py` | Grayscale, 4× multi-coil MRI, noise standard deviation 0.002 | DRS | 200 iterations |

Each demo runs 1,000 iterations in total, including warm-up. The deblurring and MRI demos use the denoiser input as the warm-up reference; the super-resolution demo uses the outer iterate. To use the denoiser input as in the paper, set `warmup_style='inner'` in `demo2.py`. The examples are demonstrations; their iteration counts need not match the paper's experimental protocol. Hyperparameters are set in each demo's `PARAMS` dictionary.

Results are saved under `Experiments/Exp1t/`, including reconstructions, metrics plots, and PSNR, SSIM, and normalized-update histories. Average warm-up and cached iteration times are printed at the end.

## Use a denoiser in your code

```python
import torch
from deep_denoiser_torch import get_denoiser_torch

device = "cuda:0"  # or "cpu"
run_denoiser, model = get_denoiser_torch("DsgSSD", device=device, n_channels=3)
noisy = torch.rand(1, 3, 256, 256, device=device)  # [B, C, H, W]

# Self-guided denoising; pass guide=reference for a separate reference.
denoised = run_denoiser(noisy, model, sigma=25 / 255, device=device)

# Reuse a fixed reference for repeated denoising.
with torch.no_grad():
    cache = model.build_cache(noisy, 25 / 255)
    denoised = model.forward_cached(noisy, cache)
```

Use `"MetroSSD"` to load MetroSSD and `n_channels=1` for grayscale images. The loader selects the corresponding checkpoint automatically. Images and noise standard deviations use the [0, 1] scale.
