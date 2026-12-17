# MetroSSD and DsgSSD

MetroSSD and DsgSSD are learned, guide-dependent kernel denoisers for plug-and-play (PnP) image reconstruction. For a guide image, a DRUNet-style feature extractor and windowed multi-head attention predict non-negative affinities that form a symmetric kernel $K$. The two models differ only in how $K$ is normalised into the denoising operator $W$:

- **MetroSSD**: Metropolis normalisation, $\hat K_{ij} = K_{ij} / \max(d_i, d_j)$ with $d = K\mathbf{1}$, and $W = \mathrm{Diag}(\mathbf{1} - \hat K\mathbf{1}) + \hat K$.
- **DsgSSD**: doubly stochastic Gaussian (DSG) normalisation, $S = D^{-1/2} K D^{-1/2}$ with $D = \mathrm{Diag}(K\mathbf{1})$, and $W = (S + \mathrm{Diag}(\alpha\mathbf{1} - S\mathbf{1})) / \alpha$ with $\alpha = \max_i (S\mathbf{1})_i$.

In both cases $W$ is symmetric, non-negative and stochastic ($W\mathbf{1} = \mathbf{1}$), so $\|W\|_2 = 1$.

This repository contains the models, the pretrained-weight loader, the PnP solver (HQS and DRS) and three demos: deblurring, 2× super-resolution and multi-coil MRI. Once the guide is fixed, the PnP solver evaluates the network once and stores the kernel, so the remaining iterations only apply the stored kernel.

## Repository layout

```
.
├── MetroSSD.py              # MetroSSD model
├── DsgSSD.py                # DsgSSD model
├── deep_denoiser_torch.py   # loads MetroSSD or DsgSSD and returns (run_nlm_torch, model)
├── torch_PnP_class.py       # PnP solver: deblurring, super-resolution, MRI
├── blur_utils.py            # blur / downsampling operators and their proximal maps
├── mri_forward_utils.py     # single- and multi-coil MRI operators
├── utils_image.py
├── utils_restoration.py
├── demo1.py                 # deblurring
├── demo2.py                 # super-resolution (x2)
├── demo3.py                 # multi-coil MRI
├── images/                  # test images, blur kernels, MRI sample
├── pretrained/              # model configs (+ weights after download)
├── download_weights.sh
└── requirements.txt
```

## 1. Download the pretrained weights

The four checkpoints (about 52 MB each) are hosted at https://huggingface.co/metrossd/MetroSSD. From the repository root, run:

```bash
bash download_weights.sh
```

The script contains:

```bash
#!/usr/bin/env bash
set -euo pipefail

BASE_URL="https://huggingface.co/metrossd/MetroSSD/resolve/main"
mkdir -p pretrained

for model in metrossd dsgssd; do
    for mode in color gray; do
        file="${model}_${mode}.pth"
        if [ -s "pretrained/${file}" ]; then
            echo "pretrained/${file} already exists, skipping."
            continue
        fi
        echo "Downloading ${file} ..."
        curl -fL --retry 3 -o "pretrained/${file}" "${BASE_URL}/${file}"
    done
done

ls -lh pretrained
```

Afterwards `pretrained/` should contain:

```
pretrained/
├── metrossd_color.pth
├── metrossd_gray.pth
├── metrossd_config_color.yml
├── metrossd_config_gray.yml
├── dsgssd_color.pth
├── dsgssd_gray.pth
├── dsgssd_config_color.yml
└── dsgssd_config_gray.yml
```

Each checkpoint is read together with the config file next to it (`<model>_<mode>.pth` → `<model>_config_<mode>.yml`), so keep the files together.

## 2. Create the environment

Python 3.12.12 with conda, then all packages with pip:

```bash
conda create -n metrossd python=3.12.12 -y
conda activate metrossd
pip install -r requirements.txt
```

`requirements.txt` pins `torch==2.5.1` and `torchvision==0.20.1`. On Linux, pip installs the CUDA 12.4 build by default. For a different CUDA version, or for a CPU-only install, point pip to the matching PyTorch index, for example:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121   # CUDA 12.1
```

Check the install:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 3. Run the demos

Each demo takes `--denoiser MetroSSD` (default) or `--denoiser DsgSSD`, and `--device` (default `cuda:0`):

```bash
python demo1.py --denoiser MetroSSD   # deblurring
python demo2.py --denoiser DsgSSD     # super-resolution
python demo3.py --denoiser MetroSSD --device cpu   # MRI
```

| Demo | Task | Image | Weights | Solver |
|------|------|-------|---------|--------|
| `demo1.py` | Deblurring (Levin kernel, noise σ = 0.05) | `images/CBSD68/101087.png`, colour | `<model>_color.pth` | HQS |
| `demo2.py` | 2× super-resolution (noise σ = 0.03) | `images/General100/im_024.png`, colour | `<model>_color.pth` | HQS |
| `demo3.py` | PD multi-coil MRI, 4× acceleration (noise σ = 0.002) | `images/mri/.../file1000182/x.pt`, grayscale | `<model>_gray.pth` | DRS |

The PnP hyperparameters of each denoiser are set in the `PARAMS` dictionary at the top of each demo.

Each demo runs 1000 PnP iterations, starting with a short guide warmup. After the warmup the kernel is cached, and the average iteration time before and after caching is printed at the end. Every 250 iterations, the terminal shows plots of the PSNR and of the normalised update norm $\|x_{k+1} - x_k\| / \sqrt{CHW}$, followed by a one-line summary:

```
Iter 250 | PSNR: xx.xx dB | Norm: x.xxxe-xx
```

Results are written under `Experiments/Exp1t/<image>/...`:

- `original_image.png`, `observed_image.png` (not for MRI), `start_image.png`
- `reconstructed_image.png`, `best_psnr_reconstruction.png`, `best_ssim_reconstruction.png`
- `metrics.png`: side-by-side panels with PSNR / SSIM
- `psnrs.csv`, `ssims.csv`, `norms.csv`: per-iteration histories

## 4. Using the denoisers in your own code

```python
import torch
from deep_denoiser_torch import get_denoiser_torch

run_denoiser, model = get_denoiser_torch("DsgSSD", device="cuda:0", n_channels=3)   # or "MetroSSD"

noisy = torch.rand(1, 3, 256, 256, device="cuda:0")       # [B, C, H, W], values in [0, 1]
denoised = run_denoiser(noisy, model, sigma=25 / 255, device="cuda:0")                 # self-guided
denoised = run_denoiser(noisy, model, sigma=25 / 255, device="cuda:0", guide=noisy)    # explicit guide

# Fixed guide: evaluate the network once, then apply the stored kernel.
with torch.no_grad():
    cache = model.build_cache(noisy, 25 / 255)
    denoised = model.forward_cached(noisy, cache)
```

`sigma` is the noise standard deviation on the [0, 1] scale. Use `n_channels=1` for grayscale images; the matching checkpoint (`pretrained/<model>_<color|gray>.pth`) is picked automatically.
