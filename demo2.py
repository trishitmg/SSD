import argparse

from deep_denoiser_torch import get_denoiser_torch
from torch_PnP_class import img_PnP

parser = argparse.ArgumentParser(description="2x super-resolution demo with MetroSSD or DsgSSD.")
parser.add_argument('--denoiser', choices=['MetroSSD', 'DsgSSD'], default='MetroSSD')
parser.add_argument('--device', default='cuda:0', help="e.g. cuda:0 or cpu")
args = parser.parse_args()

# PnP hyperparameters for each denoiser
PARAMS = {
    'MetroSSD': dict(sigma=0.06, warmup_sigma=0.06, warmup_iters=30, step_size=100),
    'DsgSSD':   dict(sigma=0.06, warmup_sigma=0.06, warmup_iters=30, step_size=100),
}
p = PARAMS[args.denoiser]

image_id = 'General100/im_024'
color_mode = 'RGB'
algo = 'HQS'
application_type = 'superresolution'
kernel_id = 3
image_path = "images/{}.png".format(image_id)
denoiser_name = args.denoiser
device = args.device
denoiser_path = f"pretrained/{denoiser_name.lower()}_color.pth"
save_path = "Experiments/Exp1t/{}/{}/{}/{}/".format(
    image_id, application_type, denoiser_name, algo)
my_image = img_PnP(image_path, forward_model_name=application_type,
                   forward_model_args={'scale_factor': 2,
                                       'kernel_id': kernel_id-1, 'device': device},
                   noise_level=0.03, color_mode=color_mode, save_path=save_path, crop=True, crop_size=(256, 256))

run_func, denoiser_obj = get_denoiser_torch(
    denoiser_name, device=device, path=denoiser_path, n_channels=3)

_ = my_image.get_images(plot=True, save=True)

my_image.PnP(run_func,
             {'sigma': p['sigma']},
             denoiser_obj,
             num_iterations=1000,
             warmup_iters=p['warmup_iters'],
             warmup_denoiser_args={'sigma': p['warmup_sigma']},
             warmup_style='outer',
             plot_graphs=True,
             plot_interval=250,
             best_psnr_recons=False,
             best_ssim_recons=False,
             save_all_iters=False,
             algo_params={'name': algo, 'warm_up_step_size': p['step_size'],
                          'step_size': p['step_size'], 'clip': False}
             )

_ = my_image.get_images(plot=True, save=True)
