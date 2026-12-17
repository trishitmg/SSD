import argparse

from deep_denoiser_torch import get_denoiser_torch
from torch_PnP_class import img_PnP

parser = argparse.ArgumentParser(description="Multi-coil MRI demo with MetroSSD or DsgSSD.")
parser.add_argument('--denoiser', choices=['MetroSSD', 'DsgSSD'], default='MetroSSD')
parser.add_argument('--device', default='cuda:0', help="e.g. cuda:0 or cpu")
args = parser.parse_args()

# PnP hyperparameters for each denoiser
PARAMS = {
    'MetroSSD': dict(sigma=0.01, warmup_sigma=0.015, warmup_iters=150, step_size=25),
    'DsgSSD':   dict(sigma=0.01, warmup_sigma=0.015, warmup_iters=150, step_size=25),
}
p = PARAMS[args.denoiser]

image_id = 'mri/multicoil_acc_4_cf_0.08_noisesd_0.002/pd/file1000182/x.pt'
color_mode = 'L'
algo = 'DRS'
application_type = 'mri'
image_path = "images/{}".format(image_id)
denoiser_name = args.denoiser
device = args.device
denoiser_path = f"pretrained/{denoiser_name.lower()}_gray.pth"
save_path = "Experiments/Exp1t/{}/{}/{}/".format(
    image_id, denoiser_name, algo)
my_image = img_PnP(image_path, forward_model_name=application_type,
                   forward_model_args={'device': device},
                   noise_level=0.002, color_mode=color_mode,
                   save_path=save_path, crop=False)

run_func, denoiser_obj = get_denoiser_torch(
    denoiser_name, device=device, path=denoiser_path, n_channels=1)

_ = my_image.get_images(plot=True, save=True)

my_image.PnP(run_func,
             {'sigma': p['sigma']},
             denoiser_obj,
             num_iterations=1000,
             warmup_iters=p['warmup_iters'],
             warmup_denoiser_args={'sigma': p['warmup_sigma']},
             warmup_style='inner',
             plot_graphs=True,
             plot_interval=250,
             best_psnr_recons=False,
             best_ssim_recons=False,
             save_all_iters=False,
             algo_params={'name': algo, 'beta': 0.5, 't': 0.5,
                          'warm_up_step_size': p['step_size'],
                          'step_size': p['step_size'], 'clip': False}
             )

_ = my_image.get_images(plot=True, save=True)
