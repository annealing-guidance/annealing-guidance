# Whole-trajectory objective: sample from noise at the predicted scale and backpropagate through every step.
# L = mean_i [(1 - lambda) ||x0(v_i) - x0^c||^2 + lambda ||delta_{i+1}||^2 / m_{i+1}]
import torch
from torch.utils.checkpoint import checkpoint

import src.utils.train_utils as train_utils


def _noise(pipeline, n):
    c = pipeline.unet.config
    return torch.randn(n, c.in_channels, c.sample_size, c.sample_size, device=pipeline.device, dtype=pipeline.unet.dtype)


def _unet(pipeline, z, t, embeds, added):
    fn = lambda z: train_utils.denoise_single_step(pipeline, z, embeds, t.expand(len(z)), added)[0]
    return checkpoint(fn, z, use_reentrant=False).chunk(2)


def _next_timestep(timesteps, i):
    return timesteps[min(i + 1, len(timesteps) - 1)]


@torch.no_grad()
def conditional_delta_sq(pipeline, prompts):
    embeds, added = train_utils.encode_prompt(pipeline, prompts)
    ts = pipeline.scheduler.timesteps.to(pipeline.device)
    z = _noise(pipeline, len(prompts))
    eu, ec = _unet(pipeline, z, ts[0], embeds, added)
    m = [(ec - eu).float().pow(2).mean()]
    for i, t in enumerate(ts):
        z = pipeline.scheduler.step(ec, t.expand(len(z)), z, return_dict=False)[0]
        eu, ec = _unet(pipeline, z, _next_timestep(ts, i), embeds, added)
        m.append((ec - eu).float().pow(2).mean())
    return torch.stack(m)


def traj_loss(pipeline, model, prompts, lam, m):
    abars = pipeline.scheduler.alphas_cumprod.to(pipeline.device)
    embeds, added = train_utils.encode_prompt(pipeline, prompts)
    ts = pipeline.scheduler.timesteps.to(pipeline.device)
    m, lam = m.to(pipeline.device), lam.to(pipeline.device)
    z = _noise(pipeline, len(prompts))
    eu, ec = _unet(pipeline, z, ts[0], embeds, added)
    eps_terms, delta_terms, ws = [], [], []
    for i, t in enumerate(ts):
        v = model(t, lam, eu, ec, step_index=i).view(-1, 1, 1, 1)
        abar = abars[t.long()]
        eu_, ec_ = eu.detach(), ec.detach()
        gap = eu_ + v * (ec_ - eu_) - ec_  # ||x0(v) - x0^c||^2 = (1 - abar) / abar * ||gap||^2
        eps_terms.append((1 - lam) * ((1 - abar) / abar) * gap.float().pow(2).mean(dim=[1, 2, 3]))
        z = pipeline.scheduler.step(eu + v * (ec - eu), t.expand(len(z)), z, return_dict=False)[0]
        eu, ec = _unet(pipeline, z, _next_timestep(ts, i), embeds, added)
        delta_terms.append(lam * (ec - eu).float().pow(2).mean(dim=[1, 2, 3]) / m[i + 1])
        ws.append(v.detach())
    eps_loss, delta_loss = torch.stack(eps_terms).mean(), torch.stack(delta_terms).mean()
    metrics = dict(eps_loss=eps_loss.item(), delta_loss=delta_loss.item(), w=torch.stack(ws).mean().item())
    return eps_loss + delta_loss, metrics
