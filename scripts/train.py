import math
import random
import sys
import torch
import datetime
import tqdm
import src.utils.model_utils as model_utils
import src.utils.train_utils as train_utils
from src.utils.traj import conditional_delta_sq, traj_loss


def train(config, pipeline, model, optimizer, dataloader):
    train_config = config['training']
    max_steps = train_config['max_steps']
    max_epochs = math.ceil(max_steps / len(dataloader))
    accumulation_steps = max(train_config.get('accumulation_steps', 1), 1)
    
    train_end = False
    global_step = 0
    
    datetime_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    for epoch in range(max_epochs):
        for batch in tqdm.tqdm(dataloader):
            model.train()
            prompts, images = batch

            images = images.to(pipeline.device)
            
            loss = forward_pass(config, pipeline, model, images, prompts)


            loss = loss / accumulation_steps  # Normalize loss by accumulation steps
            loss.backward()

            if (global_step + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            global_step += 1
            if global_step % config['training']['save_interval'] == 0 or global_step == max_steps:
                print(f"Saving model at step {global_step}...")
                train_utils.save_model(config, model, global_step, datetime_timestamp)

            if global_step == max_steps:
                train_end = True
                break

        if train_end:
            break


def train_traj(config, pipeline, model, optimizer):
    train_config = config['training']
    max_steps, batch_size = train_config['max_steps'], train_config['batch_size']
    accumulation_steps = max(train_config.get('accumulation_steps', 1), 1)
    num_updates = max_steps // accumulation_steps
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda u: 0.5 * (1 + math.cos(math.pi * u / num_updates)))
    if pipeline.scheduler.config.pred_sample_direction_with_null:
        raise ValueError("training.objective traj samples with plain CFG (pred_sample_direction_with_null: false)")

    with open(train_config['captions']) as f:
        captions = [line.strip() for line in f if line.strip()]
    caption_rng = random.Random(config['seed'])
    sample_prompts = lambda n: [caption_rng.choice(captions) for _ in range(n)]

    n = train_config['pilot_trajectories']
    m = torch.stack([conditional_delta_sq(pipeline, sample_prompts(min(batch_size, n - k))) for k in range(0, n, batch_size)]).mean(0)
    if model.delta_feature == 'log_rms_m':
        model.delta_rms_ref.copy_(m[:-1].sqrt())

    datetime_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    progress = tqdm.trange(max_steps)
    for step in progress:
        model.train()
        loss, metrics = traj_loss(pipeline, model, sample_prompts(batch_size), torch.rand(batch_size), m)
        (loss / accumulation_steps).backward()
        progress.set_postfix(metrics)

        if (step + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config['grad_clip'])
            optimizer.step()
            optimizer.zero_grad()
            lr_scheduler.step()

        if (step + 1) % train_config['save_interval'] == 0 or step + 1 == max_steps:
            train_utils.save_model(config, model, step + 1, datetime_timestamp)


def forward_pass(
    config,
    pipeline,
    model,
    images,
    prompts,
):
    batch_size = images.size(0)
    
    # Select lambda values
    l = torch.rand(batch_size).to(pipeline.unet.device)

    # Select timestep values
    timestep = train_utils.get_timestep(pipeline, batch_size=batch_size)

    # Get noisy latents and ground truth noise
    # x_0 -> z_t
    noisy_latents, noise_gt = train_utils.to_noisy_latents(pipeline, images, timestep) # (z_t, eps)

    # Get prompt embeddings
    with torch.no_grad():
        prompt_embeds, added_cond_kwargs = train_utils.encode_prompt(pipeline, prompts)

    # Use CADS to add noise to conditioning signal (if enabled)
    prompt_embeds, added_cond_kwargs = train_utils.prompt_add_noise(
        prompt_embeds,
        added_cond_kwargs,
        timestep,
        pipeline.scheduler.config['num_train_timesteps'],
        **config['training']['prompt_noise']
    )

    # Predict epsilon_null + epsilon_cond
    noise_pred = train_utils.denoise_single_step(
        pipeline,
        noisy_latents,
        prompt_embeds,
        timestep,
        added_cond_kwargs,
    )[0]
    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
    
    # Predict guidance scale
    # noise_pred, guidance_scale, _ = pipeline.perform_guidance(noise_pred_uncond, noise_pred_text, model.cfg, timestep, model, l=l)
    guidance_scale_pred = model(timestep, l, noise_pred_uncond, noise_pred_text)
    
    # Apply classifier free guidance
    noise_pred = noise_pred_uncond + guidance_scale_pred.view(-1, 1, 1, 1) * (noise_pred_text - noise_pred_uncond)
    
    # Renoise to next latent
    # z_t -> z_{t+1}
    results =  pipeline.scheduler.step(noise_pred, timestep, noisy_latents, return_dict=True, noise_pred_uncond=noise_pred_uncond)
    pred_latents_prev = results['prev_sample']


    # Calculate delta_t_minus_one
    timestep_prev = timestep - pipeline.scheduler.config.num_train_timesteps // pipeline.scheduler.num_inference_steps
    noise_pred_prev = train_utils.denoise_single_step(
        pipeline,
        pred_latents_prev,
        prompt_embeds,
        timestep_prev,
        added_cond_kwargs,
    )[0]
    noise_pred_uncond_prev, noise_pred_text_prev = noise_pred_prev.chunk(2, dim=0)
    delta_t_minus_one = noise_pred_uncond_prev - noise_pred_text_prev

    # calc loss
    loss = train_utils.calc_loss(noise_pred, noise_gt, delta_t_minus_one, l)

    return loss


if __name__ == '__main__':
    config_path = sys.argv[1] if len(sys.argv) > 1 else 'scripts/config.yaml'
    config, pipeline, guidance_scale_network = model_utils.load_models(
        config_path=config_path,
        device=model_utils.default_device(),
    )

    optimizer = torch.optim.AdamW(guidance_scale_network.parameters(), **config['training']['optimizer_kwargs'])
    objective = config['training'].get('objective', 'one_step')
    if objective == 'traj':
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        train_traj(config, pipeline, guidance_scale_network, optimizer)
    elif objective == 'one_step':
        dataloader = train_utils.get_data_loader(config)
        train(config, pipeline, guidance_scale_network, optimizer, dataloader)
    else:
        raise ValueError(f"Unknown training.objective: {objective}")
