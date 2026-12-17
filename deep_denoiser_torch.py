import os
import re
from typing import Any, Callable, Optional, Tuple

import torch
import yaml

from DsgSSD import DsgSSD
from MetroSSD import MetroSSD

MODELS = {'MetroSSD': MetroSSD, 'DsgSSD': DsgSSD}


def _resolve_device(device) -> torch.device:
    """Accept either the logical or the physical CUDA index when
    CUDA_VISIBLE_DEVICES is set, and make that GPU current."""
    requested = torch.device(device)
    if requested.type != "cuda":
        return requested
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {device!r} was requested, but CUDA is unavailable.")

    index = 0 if requested.index is None else int(requested.index)
    visible_count = torch.cuda.device_count()
    if not 0 <= index < visible_count:
        visible = [t.strip() for t in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if t.strip()]
        if str(index) not in visible:
            raise ValueError(
                f"Requested {requested}, but valid logical indices are 0..{max(visible_count - 1, 0)} "
                f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}).")
        index = visible.index(str(index))

    torch.cuda.set_device(index)
    return torch.device("cuda", index)


_initialized_denoisers = {}


def get_denoiser_torch(
    denoiser_name: str = 'MetroSSD',
    device: str = 'cuda',
    n_channels: int = 3,
    path: Optional[str] = None,
    **kwargs
) -> Tuple[Callable, Any]:
    """Load MetroSSD or DsgSSD and return (run_nlm_torch, model).

    The default checkpoint is 'pretrained/<name>_<color|gray>.pth' with name the
    lower-cased model name. The model config is read from
    '<prefix>_config_<color|gray>.yml' next to the checkpoint, where '<prefix>' is
    the checkpoint name without its last '_<suffix>.pth'
    (e.g. dsgssd_color.pth -> dsgssd_config_color.yml).
    Extra keyword arguments are accepted and ignored.
    """
    if denoiser_name not in MODELS:
        raise ValueError(f"Denoiser '{denoiser_name}' not recognized. Supported: {', '.join(MODELS)}.")

    device = _resolve_device(device)
    cache_key = (denoiser_name, str(device), n_channels, path)
    if cache_key in _initialized_denoisers:
        return _initialized_denoisers[cache_key]

    mode = "color" if n_channels == 3 else "gray"
    if path is None:
        path = f'pretrained/{denoiser_name.lower()}_{mode}.pth'
    prefix = re.sub(r'_[^_]*\.pth$', '', os.path.basename(path))
    with open(os.path.join(os.path.dirname(path), f'{prefix}_config_{mode}.yml'), 'r') as f:
        config = yaml.safe_load(f)

    denoiser = MODELS[denoiser_name](**config['model']).to(device)
    state_dict = torch.load(path, map_location=device, weights_only=True)['model_state_dict']
    denoiser.load_state_dict(state_dict, strict=True)
    denoiser.eval()

    _initialized_denoisers[cache_key] = (run_nlm_torch, denoiser)
    return run_nlm_torch, denoiser


def run_nlm_torch(
    y: torch.Tensor,
    denoiser,
    sigma: float = 0.05,
    device: str = 'cuda',
    t: float = 1.0,
    guide: Optional[torch.Tensor] = None,
    **kwargs
) -> torch.Tensor:
    """[B,C,H,W] -> [B,C,H,W]: (1 - t) * y + t * W(guide) y; self-guided if guide is None."""
    device = _resolve_device(device)
    y = y.to(device=device, dtype=torch.float32)
    with torch.no_grad():
        return (1 - t) * y + t * denoiser(y, guide, sigma)[0]
