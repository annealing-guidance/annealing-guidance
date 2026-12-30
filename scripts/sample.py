import os
import torch
import src.utils.model_utils as model_utils

device = model_utils.default_device()
# =====================
#      CFG SECTION
# =====================

cfg_scale = 10  # used for vanilla CFG sampling

# =====================
#      OURS SECTION
# =====================

model_path = 'src/model/checkpoints/checkpoint.pt'
# guidance_lambda ∈ [0, 1]
# Controls the trade-off between image quality and prompt alignment:
# - Higher values → stronger prompt alignment
# - Lower values → better sample quality
guidance_lambda = 0.4

config, pipeline, guidance_scale_network = model_utils.load_models(
    checkpoint_path=model_path,
    device=device,
)

# =====================
#      SAMPLING
# =====================
seed = 32426
prompt = 'A mid-air dog practicing karate in a Japanese dojo, wearing a white gi with a black belt, mid-pose on wooden floors with soft lighting and a focused expression.'



out_dir = 'samples'
os.makedirs(out_dir, exist_ok=True)


num_steps = config['diffusion']['num_timesteps']
renoise_with_null = config['diffusion']['scheduler_kwargs']['pred_sample_direction_with_null']

# CFG (Vanilla)
# Disable null-direction renoising
pipeline.scheduler.register_to_config(pred_sample_direction_with_null=False)
img_base = pipeline(
    prompt=prompt,
    num_inference_steps=num_steps,
    guidance_scale=cfg_scale,
    generator=torch.Generator(pipeline.unet.device).manual_seed(seed)
).images[0]
img_base.save(f'{out_dir}/vanilla.jpg')

# Ours
# pred_sample_direction_with_null=True means we re-noise the latent
# using the unconditional prediction in each step. (See Alg.4 in README.md)
# Models trained with training.objective: traj sample with plain CFG (false).
pipeline.scheduler.register_to_config(pred_sample_direction_with_null=renoise_with_null)
img_ours = pipeline(
    prompt=prompt,
    num_inference_steps=num_steps,
    guidance_scale_model=guidance_scale_network,
    guidance_lambda=guidance_lambda,
    generator=torch.Generator(pipeline.unet.device).manual_seed(seed)
).images[0]
img_ours.save(f'{out_dir}/ours.jpg')
