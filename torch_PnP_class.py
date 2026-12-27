import math
import os
import time

import cv2
import hdf5storage
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotext as plt_term
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from blur_utils import G, Gt, get_op_norm, pre_calculate_prox, prox_solution_L2
from mri_forward_utils import load_pt_image
from mri_forward_utils import get_operators as get_operators_mri
from mri_forward_utils import get_op_norm as get_op_norm_mri
from utils_restoration import (complex_gaussian_noise_like, crop_center,
                                       imread_uint, matlab_style_gauss2D)


FORWARD_MODELS = ("deblurring", "superresolution", "mri")
SPLITTING_ALGOS = {'DRS'}


class img_PnP:

    def __init__(self, image_path, forward_model_name, forward_model_args=None,
                 noise_level=0.00, color_mode='RGB', crop=False, crop_size=(256, 256),
                 seed_val=7, save_path="./results/", batch_index=0, batch_size=1):
        '''
        image_path: path to the image (.pt tensor for MRI)
        forward_model_name: 'deblurring', 'superresolution' or 'mri'
        forward_model_args:
            deblurring / superresolution: device, kernel_id, scale_factor, init
            mri: device, init, and optionally mask / smap (loaded from the sample
                 directory when image_path points into a '/data_sets/' folder)
        noise_level: standard deviation of the additive Gaussian noise
        color_mode: 'RGB' or 'L'
        crop: centre-crop the image to crop_size
        seed_val: seed for reproducibility
        save_path: output folder for images and CSV histories
        batch_index, batch_size: deblurring / superresolution only. Position of this image in the
            (alphabetically sorted) batch run to reproduce, and the number of images in that run.
            The batch class draws one noise tensor for all images, so the noise depends on both.
        '''
        if color_mode not in ('RGB', 'L'):
            raise ValueError(f"Invalid color_mode: {color_mode}. Must be 'RGB' or 'L'.")
        if forward_model_name not in FORWARD_MODELS:
            raise ValueError(
                f"Invalid forward_model: {forward_model_name}. Must be one of {FORWARD_MODELS}")

        if not 0 <= batch_index < batch_size:
            raise ValueError(f"batch_index must be in [0, {batch_size - 1}], got {batch_index}")
        self.batch_index = batch_index
        self.batch_size = batch_size

        self.recons_status = "Not Reconstructed"
        self.image_path = image_path
        self.color_mode = color_mode
        self.n_channels = 3 if color_mode == 'RGB' else 1

        if image_path.endswith(".pt"):
            self.image = load_pt_image(image_path)
        else:
            self.image = imread_uint(image_path, n_channels=self.n_channels).astype(np.float32) / 255.0

        if crop:
            if not isinstance(crop_size, (list, tuple)):
                crop_size = (crop_size, crop_size)
            if forward_model_name == "mri":
                self.image = crop_center(self.image, crop_size[0], crop_size[1])
            else:
                # Same offset as the batch loader: (H - h) // 2, not H//2 - h//2
                # (one pixel apart for an even side and an odd crop, e.g. SR x3).
                crop_w, crop_h = crop_size
                top = (self.image.shape[0] - crop_h) // 2
                left = (self.image.shape[1] - crop_w) // 2
                self.image = self.image[top:top + crop_h, left:left + crop_w]

        self.forward_model = forward_model_name
        self.forward_model_args = {} if forward_model_args is None else forward_model_args
        self.noise_level = noise_level
        self.seed_val = seed_val
        self.save_path = save_path
        os.makedirs(self.save_path, exist_ok=True)
        self.init_image()

    def _set_seeds(self):
        np.random.seed(self.seed_val)
        torch.manual_seed(self.seed_val)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed_val)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def init_image(self):
        # Deblurring / SR are seeded before the operator set-up, as in the batch
        # class: get_op_norm consumes the CPU generator, so on CPU the noise only
        # matches with this order. MRI keeps seeding after the set-up.
        if self.forward_model != "mri":
            self._set_seeds()
        self.set_forward_model()
        if self.forward_model == "mri":
            self._set_seeds()

        self.apply_forward_model()
        self.set_start_image()
        self.reconstruction = None

    def set_forward_model(self):
        args = self.forward_model_args
        self.device = args.get('device', 'cuda')

        if self.forward_model == "mri":
            if 'coil' in self.image_path and 'file' in self.image_path:
                base_dir = os.path.dirname(self.image_path)
                self.mask = torch.load(os.path.join(base_dir, 'mask.pt')).to(self.device)
                self.smap = (torch.load(os.path.join(base_dir, 'smaps.pt')).to(self.device)
                             if 'multicoil' in self.image_path else None)
            else:
                self.mask = args.get('mask')
                self.smap = args.get('smap')
            if self.mask is None:
                raise ValueError("Sampling mask required for MRI forward model")

            self.fwd_op_mri, self.adjoint_op_mri = get_operators_mri(
                self.mask, self.smap, device=self.device)
            self.A_function = self.fwd_op_mri
            self.A_function_adjoint = self.adjoint_op_mri
            self.A_kwargs = {}
            self.A_adjoint_kwargs = {}
            self.sf = 1
            self.op_norm = get_op_norm_mri(
                self.fwd_op_mri, self.adjoint_op_mri, self.device, tuple(self.mask.shape[-2:]))
            print(f"MRI operator norm: {self.op_norm}")
            return

        self.kernel_id = args['kernel_id']
        if self.forward_model == "deblurring":
            if 0 <= self.kernel_id < 8:
                self.kernel = hdf5storage.loadmat('images/kernels/Levin09.mat')['kernels'][0, self.kernel_id]
            elif self.kernel_id == 8:
                self.kernel = matlab_style_gauss2D(shape=(25, 25), sigma=1.6)
            elif self.kernel_id == 9:
                self.kernel = np.ones((9, 9)) / 81
            else:
                raise ValueError("Invalid kernel_id for deblurring. Must be in [0, 9].")
        else:
            if not 0 <= self.kernel_id < 8:
                raise ValueError("Invalid kernel_id for superresolution. Must be in [0, 7].")
            self.kernel = hdf5storage.loadmat('images/kernels/kernels_12.mat')['kernels'][0, self.kernel_id]

        self.sf = args.get('scale_factor', 1)
        self.kernel_tensor = torch.from_numpy(self.kernel).float().to(self.device)
        self.A_function = G
        self.A_function_adjoint = Gt
        self.A_kwargs = {'k': self.kernel_tensor, 'sf': self.sf}
        self.A_adjoint_kwargs = {'k': self.kernel_tensor, 'sf': self.sf}
        self.op_norm = get_op_norm(self.A_kwargs, self.A_adjoint_kwargs, self.n_channels,
                                   self.device, img_size=(self.image.shape[0], self.image.shape[1]))
        print(f"Operator norm: {self.op_norm}, i.e step size should be <= {2/self.op_norm**2:.4f}.")

    def apply_forward_model(self):
        if self.forward_model == "mri":
            img = torch.from_numpy(self.image).permute(2, 0, 1).unsqueeze(0).to(self.device)
            observed = self.fwd_op_mri(img)
            self.observed_tensor = observed + complex_gaussian_noise_like(observed, self.noise_level)
            self.observed = self.observed_tensor.cpu().squeeze(0).permute(1, 2, 0).numpy()
        else:
            # Same draw as the batch class: randn_like on the whole observed batch,
            # then keep this image's row. The batch is built the same way because the
            # values randn_like returns depend on the memory layout (channels_last
            # here), so a plain torch.randn(B, C, H, W) differs for RGB.
            batch = torch.from_numpy(np.repeat(self.image[np.newaxis], self.batch_size, axis=0))
            batch = self.A_function(batch.permute(0, 3, 1, 2).float().to(self.device), **self.A_kwargs)
            if self.noise_level > 0:
                batch = batch + torch.randn_like(batch) * self.noise_level
            self.observed = self._t2np(batch[self.batch_index:self.batch_index + 1])
            self.observed_tensor = self._np2t(self.observed)

    def set_start_image(self):
        '''
        init: 'observed' (y, bicubic-upsampled for SR, A^H y for MRI), 'transpose' /
        'adjoint' (A^T y), 'zeros', 'ones', 'uniform_random', 'normal_random', 'clean'.
        Unknown values fall back to 'observed'.
        '''
        init = self.forward_model_args.get('init', 'observed')

        if init == 'zeros':
            self.start_image = np.zeros_like(self.image)
        elif init == 'ones':
            self.start_image = np.ones_like(self.image)
        elif init == 'uniform_random':
            self.start_image = np.random.uniform(low=0, high=1, size=self.image.shape).astype(np.float32)
        elif init == 'normal_random':
            self.start_image = np.random.normal(loc=0, scale=1, size=self.image.shape).astype(np.float32)
        elif init == 'clean':
            self.start_image = self.image.copy()
        elif init in ('transpose', 'adjoint') or self.forward_model == "mri":
            self.start_image = self.A_function_adjoint(
                self.observed_tensor, **self.A_adjoint_kwargs).cpu().squeeze(0).permute(1, 2, 0).numpy()
        elif self.sf == 1:
            self.start_image = self.observed.copy()
        else:
            # Must stay the same call as the batch class, so both start identically.
            self.start_image = self._t2np(F.interpolate(
                self.observed_tensor, scale_factor=self.sf, mode='bicubic', align_corners=False))

        if self.forward_model != "mri":
            self.FB, self.FBC, self.F2B, self.FBFy = pre_calculate_prox(
                self.observed_tensor, self.kernel_tensor, self.sf)

        self.start_tensor = self._np2t(self.start_image)

    def mri_data_fidelity_prox_step(self, x, step_size, cg_max_iter=100, cg_tol=1e-6):
        '''
        argmin_z 0.5 ||z - x||^2 + 0.5 * step_size * ||A z - y||^2, solved with CG on
        (I + step_size A^H A) z = x + step_size A^H y. x: [1,1,H,W] tensor.
        '''
        rhs = x + step_size * self.adjoint_op_mri(self.observed_tensor)

        def normal_system(v):
            return v + step_size * self.adjoint_op_mri(self.fwd_op_mri(v))

        z = x.clone()
        r = rhs - normal_system(z)
        p = r.clone()
        rr = torch.sum(r * r)
        rr0 = torch.sqrt(rr)
        if rr0.item() == 0.0:
            return z

        for _ in range(cg_max_iter):
            Ap = normal_system(p)
            alpha = rr / torch.sum(p * Ap)
            z = z + alpha * p
            r = r - alpha * Ap
            rr_new = torch.sum(r * r)
            if torch.sqrt(rr_new).item() <= cg_tol * rr0.item():
                break
            p = r + (rr_new / rr) * p
            rr = rr_new
        return z

    def data_fidelity_prox_step(self, x, step_size):
        '''Proximal step on the data-fidelity term; x: [1,C,H,W] tensor.'''
        if self.forward_model == "mri":
            return self.mri_data_fidelity_prox_step(x, step_size)
        return prox_solution_L2(x, self.FB, self.FBC, self.F2B, self.FBFy, step_size, self.sf)

    def _np2t(self, x):
        '''[H,W,C] numpy -> [1,C,H,W] float32 tensor on self.device.'''
        x = np.ascontiguousarray(x, dtype=np.float32)
        return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _t2np(self, x):
        '''[1,C,H,W] tensor -> independent [H,W,C] float32 numpy copy.'''
        return x.detach().cpu().squeeze(0).permute(1, 2, 0).numpy().astype(np.float32, copy=True)

    def _metrics_from_tensor(self, x):
        x_np = self._t2np(x)
        return self.get_metrics(x_np), x_np

    def get_metrics(self, my_image):
        if torch.is_tensor(my_image):
            my_image = self._t2np(my_image)
        try:
            my_psnr = psnr(self.image, my_image, data_range=1.0)
            my_ssim = np.mean([ssim(self.image[:, :, c], my_image[:, :, c], data_range=1.0)
                               for c in range(self.n_channels)])
        except ValueError:
            my_psnr, my_ssim = None, None
        return my_psnr, my_ssim

    def get_images(self, plot=False, save=False):
        if plot:
            panels = [("Original Image", self.image, False)]
            if self.forward_model != "mri":
                panels.append(("Observed Image", self.observed, True))
            panels.append(("Start Image", self.start_image, True))
            if self.reconstruction is not None:
                panels.append(("Reconstructed Image", self.reconstruction, True))

            plt.figure(figsize=(10, 10))
            for i, (title, img, with_metrics) in enumerate(panels):
                plt.subplot(1, len(panels), i + 1)
                plt.imshow(img, cmap='gray', vmin=0, vmax=1)
                if with_metrics:
                    p, s = self.get_metrics(img)
                    title += ("\nPSNR: N/A, \nSSIM: N/A" if p is None
                              else f"\nPSNR: {p:.2f}, \nSSIM: {s:.4f}")
                plt.title(title)
                plt.axis('off')
            plt.savefig(os.path.join(self.save_path, "metrics.png"), bbox_inches='tight')
            plt.show()
            plt.close()

        if save:
            self.save_any_image(self.image, "original_image.png")
            if self.forward_model != "mri":
                self.save_any_image(self.observed, "observed_image.png")
            self.save_any_image(self.start_image, "start_image.png")
            for name, img in (("reconstructed_image.png", self.reconstruction),
                              ("best_psnr_reconstruction.png", getattr(self, 'best_psnr_recons', None)),
                              ("best_ssim_reconstruction.png", getattr(self, 'best_ssim_recons', None))):
                if img is not None:
                    self.save_any_image(img, name)

        return self.image, self.observed, self.start_image, self.reconstruction

    def save_any_image(self, image, name):
        if self.color_mode == 'RGB':
            image = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2RGB)
        cv2.imwrite(os.path.join(self.save_path, name), image * 255)

    def get_Gradient(self, y):
        '''A^T (A y - y_obs); y: [1,C,H,W] tensor.'''
        return self.A_function_adjoint(
            self.A_function(y, **self.A_kwargs) - self.observed_tensor, **self.A_adjoint_kwargs)

    def grad_desc_step(self, y, step_size):
        return y - (step_size / self.op_norm ** 2) * self.get_Gradient(y)

    def _D(self, x, denoiser, denoiser_args, denoiser_object):
        '''Apply the torch denoiser runner ([1,C,H,W] in/out).'''
        return denoiser(x, denoiser_object, **denoiser_args)

    def _cached_denoiser(self, denoiser, denoiser_object, denoise_args):
        '''Runner for a fixed guide: the network runs once here (build_cache) and
        every later call is shift-and-add only (forward_cached). Same output as
        `denoiser` with denoise_args['guide'] and denoise_args['sigma'].'''
        with torch.no_grad():
            cache = denoiser_object.build_cache(denoise_args['guide'], denoise_args['sigma'])

        def cached(y, model, t=1.0, **kwargs):
            with torch.no_grad():
                return (1 - t) * y + t * model.forward_cached(y, cache)

        cached.__name__ = denoiser.__name__
        return cached

    def run_warmup(self, denoiser, denoiser_args, denoiser_object,
                   num_warmup_iters=50, warmup_style='inner', algo_params=None,
                   verbose=True):
        """
        Run only the guide warmup and return the last guide ([1,C,H,W] tensor).

        'inner': guide-free iterations; the guide is the last denoiser input.
        'outer': the incoming iterate is used as the guide at every iteration.
        The guide is also written into denoiser_args['guide'].
        """
        if warmup_style not in ('inner', 'outer'):
            raise ValueError(f"warmup_style must be 'inner' or 'outer', got {warmup_style!r}")
        if algo_params is None:
            algo_params = self.algo_params
        self.algo_params = algo_params
        self.algo_name = algo_params.get('name', 'HQS')

        step_size = algo_params.get('warm_up_step_size', algo_params.get('step_size', 5.0))

        wargs = dict(denoiser_args)
        wargs.pop('guide', None)
        wargs['device'] = self.device
        wargs['t'] = algo_params.get('t', 1.0)

        try:
            method = getattr(self, self.algo_name)
        except AttributeError:
            raise ValueError(f"Unknown algorithm: {self.algo_name}")

        x = (self.start_tensor, self.start_tensor, 0)
        guide = self.start_tensor
        if warmup_style == 'outer' or num_warmup_iters == 0:
            wargs['guide'] = guide
        if verbose:
            init_psnr, init_ssim = self.get_metrics(self.start_tensor)
            print(f"Kernel denoiser warmup: {num_warmup_iters} iterations")
            print(f"Initial PSNR: {init_psnr:.2f}dB, SSIM: {init_ssim:.4f}")

        for i in range(num_warmup_iters):
            with torch.no_grad():
                x = method(x, step_size, denoiser, wargs, denoiser_object)

            if self.algo_name in SPLITTING_ALGOS:
                inner_guide = x[3]
                x = x[:3]
            else:
                inner_guide = x[1]

            if warmup_style == 'outer':
                wargs['guide'] = x[0]
                guide = x[0]
            else:
                guide = inner_guide

            if verbose and (i + 1) % max(1, num_warmup_iters // 5) == 0:
                cur_psnr, cur_ssim = self.get_metrics(guide)
                print(f"Warmup iter: {i+1}/{num_warmup_iters}, PSNR={cur_psnr:.2f}dB, SSIM={cur_ssim:.4f}")

        if verbose:
            guide_psnr, guide_ssim = self.get_metrics(guide)
            print(f"Warmup complete. Guide PSNR={guide_psnr:.2f}dB, SSIM={guide_ssim:.4f}")

        denoiser_args['guide'] = guide
        return guide

    def PnP(self, denoiser, denoiser_args, denoiser_object,
            num_iterations=10, warmup_iters=0, warmup_denoiser_args=None,
            warmup_style='inner', plot_graphs=False, plot_interval=100,
            save_all_iters=False, best_psnr_recons=False, best_ssim_recons=False,
            algo_params={'name': 'HQS', 'step_size': 5.0, 'clip': False, 't': 1.0}):
        '''
        denoiser: torch denoiser runner (deep_denoiser_torch.run_nlm_torch)
        denoiser_args: arguments of the runner (sigma, and optionally guide)
        denoiser_object: the denoiser model
        num_iterations: number of PnP iterations
        warmup_iters / warmup_denoiser_args / warmup_style: optional in-loop guide
            warmup; after warmup_iters iterations the guide is frozen and the main
            sigma and step size are used
        Once the guide is fixed (from the first iteration if warmup_iters == 0,
        otherwise after the warmup) the denoiser runs from a cache: the network
        is evaluated once on the guide and every later iteration only applies
        the stored kernel. A guide already in denoiser_args (e.g. from
        run_warmup) is kept when warmup_iters == 0.
        plot_graphs, plot_interval: terminal plots of the PSNR and of the normalised
            residual ||x_{k+1} - x_k|| / sqrt(C*H*W) (also saved to norms.csv)
        save_all_iters: keep all iterates (required for best_psnr_recons / best_ssim_recons)
        algo_params: name, step_size, clip, t (denoiser relaxation), and
            beta (DRS/ADMM), warm_up_step_size

        The iterate stays on the device; numpy copies are made only for metrics
        and outputs. self.reconstruction is [H,W,C] numpy, and the final tensor
        is kept in self.reconstruction_tensor.
        '''
        if "name" not in algo_params:
            raise ValueError("name not provided in algo_params")
        if warmup_iters > 0 and warmup_denoiser_args is None:
            raise ValueError("warmup_denoiser_args must be provided when warmup_iters > 0")
        if warmup_style not in ('inner', 'outer'):
            raise ValueError(f"warmup_style must be 'inner' or 'outer', got {warmup_style!r}")

        self.algo_params = algo_params
        algo_name = algo_params["name"]

        step_size = (algo_params.get('step_size', 5.0) if warmup_iters == 0
                     else algo_params.get('warm_up_step_size', 5.0))

        denoiser_args['device'] = self.device
        denoiser_args['t'] = algo_params.get('t', 1.0)
        denoise_args = denoiser_args if warmup_iters == 0 else warmup_denoiser_args
        denoise_args['device'] = self.device
        denoise_args['t'] = algo_params.get('t', 1.0)

        y_old = self.start_tensor
        y = self.start_tensor
        x = (y, y, 0)

        error_norms = []
        (psnr_value, ssim_value), y_np = self._metrics_from_tensor(y_old)
        print(f"Start PSNR: {psnr_value:.2f} dB")
        all_iters = [y_np]
        psnrs = [psnr_value]
        ssims = [ssim_value]
        norm_scale = math.prod(self.image.shape) ** 0.5

        guide = y_old
        if warmup_iters == 0:
            denoise_args.setdefault('guide', guide)
            den = self._cached_denoiser(denoiser, denoiser_object, denoise_args)
        else:
            if warmup_style == 'outer':
                denoise_args['guide'] = guide
            den = denoiser

        try:
            method = getattr(self, algo_name)
        except AttributeError as e:
            raise ValueError(f"Invalid algorithm name: {algo_name}") from e

        iter_times = []
        on_cuda = torch.device(self.device).type == 'cuda'
        for i in range(num_iterations):
            with torch.no_grad():
                t0 = time.perf_counter()
                try:
                    x = method(x, step_size, den, denoise_args, denoiser_object)
                except Exception as e:
                    raise RuntimeError(f"Algorithm failed at iteration {i + 1}") from e
                if on_cuda:
                    torch.cuda.synchronize()
                iter_times.append(time.perf_counter() - t0)

                if algo_name in SPLITTING_ALGOS:
                    inner_guide = x[3]
                    x = x[:3]
                else:
                    inner_guide = x[1]

                y = x[0]
                error_norm = torch.norm(y - y_old).item() / norm_scale

            (psnr_value, ssim_value), y_np = self._metrics_from_tensor(y)
            error_norms.append(error_norm)
            psnrs.append(psnr_value)
            ssims.append(ssim_value)

            if i < warmup_iters:
                if warmup_style == 'outer':
                    denoise_args['guide'] = y
                    guide = y
                else:
                    guide = inner_guide
            if i == warmup_iters - 1:
                denoise_args['guide'] = guide
                denoise_args['sigma'] = denoiser_args.get('sigma')
                step_size = algo_params.get('step_size', 5.0)
                den = self._cached_denoiser(denoiser, denoiser_object, denoise_args)
                guide_psnr, guide_ssim = self.get_metrics(guide)
                print(f"Warmup complete. Using guide with PSNR={guide_psnr:.2f}dB, "
                      f"SSIM={guide_ssim:.4f}. Step size set to {step_size}. Kernel cache active.")

            if plot_graphs and (i+1) % plot_interval == 0:
                self._plot_progress(psnrs, error_norms)
                print(f"Iter {i+1} | PSNR: {psnr_value:.2f} dB | Norm: {error_norm:.3e}")

            y_old = y
            if save_all_iters:
                all_iters.append(y_np)

        self.iter_times = iter_times
        n_w = min(warmup_iters, num_iterations)
        if n_w < num_iterations:
            warm = f"{np.mean(iter_times[:n_w]) * 1e3:.1f} ms" if n_w else "n/a"
            print(f"Avg iter time: warm-up {warm}, cached {np.mean(iter_times[n_w:]) * 1e3:.1f} ms")

        self.recons_status = "Reconstructed using PnP_{} and prior {}".format(
            algo_name, denoiser.__name__)
        self.reconstruction_tensor = y
        self.reconstruction = y_np.copy()
        self._finalize(error_norms, psnrs, ssims, all_iters,
                       save_all_iters, best_psnr_recons, best_ssim_recons)

    def _plot_progress(self, psnrs, error_norms):
        plt_term.clear_terminal()
        plt_term.clear_figure()
        plt_term.subplots(2, 1)

        plt_term.subplot(1, 1)
        plt_term.plot(psnrs)
        plt_term.title("PSNR")
        plt_term.xlabel("Iteration")
        plt_term.ylabel("PSNR (dB)")
        plt_term.theme("clear")
        plt_term.xscale("log")

        plt_term.subplot(2, 1)
        plt_term.plot(error_norms)
        plt_term.title("||x_{k+1} - x_k|| / sqrt(CHW)")
        plt_term.xlabel("Iteration")
        plt_term.ylabel("Norm")
        plt_term.theme("clear")
        plt_term.xscale("log")
        plt_term.yscale("log")

        plt_term.show()

    def _finalize(self, error_norms, psnrs, ssims, all_iters,
                  save_all_iters, best_psnr_recons, best_ssim_recons):
        if not hasattr(self, "psnrs"):
            self.error_norms = error_norms
            self.psnrs = psnrs
            self.ssims = ssims
        else:
            self.error_norms += error_norms
            self.psnrs += psnrs
            self.ssims += ssims
        self.best_psnr = np.max(psnrs)
        self.best_ssim = np.max(ssims)
        self.all_iters = all_iters if save_all_iters else None

        for name, values in (("norms.csv", self.error_norms), ("psnrs.csv", self.psnrs),
                             ("ssims.csv", self.ssims)):
            pd.DataFrame(values).to_csv(os.path.join(self.save_path, name), index=False, header=False)

        if best_psnr_recons or best_ssim_recons:
            if not save_all_iters:
                raise ValueError("save_all_iters must be True to find best psnr or ssim reconstructions")
            if best_ssim_recons:
                self.best_ssim_recons = all_iters[int(np.argmax(ssims))]
                self.reconstruction = self.best_ssim_recons
            if best_psnr_recons:
                self.best_psnr_recons = all_iters[int(np.argmax(psnrs))]
                self.reconstruction = self.best_psnr_recons

    # ------------------------------------------------------------------
    # Algorithm steps. The state is (u, v, b); splitting schemes (DRS, ADMM)
    # additionally return the denoiser input as a 4th element (warmup guide).
    # ------------------------------------------------------------------

    def HQS(self, y, step_size, denoiser, denoiser_args, denoiser_object):
        y_temp = self.data_fidelity_prox_step(y[0], step_size)
        x = self._D(y_temp, denoiser, denoiser_args, denoiser_object)
        if self.algo_params.get('clip', False):
            x = torch.clamp(x, 0, 1)
        return (x, y_temp, 0)

    def DRS(self, y, step_size, denoiser, denoiser_args, denoiser_object):
        beta = self.algo_params.get('beta', 0.5)
        u, v, b = y
        guide = v - b
        u = self._D(guide, denoiser, denoiser_args, denoiser_object)
        z = 2 * beta * u + (1 - 2 * beta) * v
        v = self.data_fidelity_prox_step(z + b, step_size)
        b = b + (z - v)
        if self.algo_params.get('clip', False):
            u, v, b = torch.clamp(u, 0, 1), torch.clamp(v, 0, 1), torch.clamp(b, 0, 1)
        return (u, v, b, guide)