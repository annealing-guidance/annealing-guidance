# This file includes and modifies code derived from:
#   - "pipeline_stable_diffusion" from Hugging Face Diffusers
#     Copyright 2024 The HuggingFace Team
#     Licensed under the Apache License, Version 2.0 (the "License");
#     you may not use this file except in compliance with the License.
#     You may obtain a copy of the License at
#         http://www.apache.org/licenses/LICENSE-2.0
#
import torch
from diffusers import StableDiffusionPipeline
from diffusers.pipelines.stable_diffusion.pipeline_output import StableDiffusionPipelineOutput
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import rescale_noise_cfg, retrieve_timesteps

from src.model.guidance_scale_model import ScalarMLP
from src.pipelines.apg import APG


class MyStableDiffusionPipeline(StableDiffusionPipeline):

    @property
    def do_classifier_free_guidance(self):
        renoise_with_null = self.scheduler.config.pred_sample_direction_with_null
        return (self._guidance_scale > 1 or renoise_with_null) and self.unet.config.time_cond_proj_dim is None

    @torch.no_grad()
    def __call__(
        self,
        prompt: str | list[str] | None = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int = 50,
        *,
        guidance_scale: float = 7.5,
        guidance_scale_model: ScalarMLP | None = None,
        guidance_lambda: float | torch.Tensor | None = None,
        negative_prompt: str | list[str] | None = None,
        num_images_per_prompt: int = 1,
        eta: float = 0.0,
        generator: torch.Generator | list[torch.Generator] | None = None,
        latents: torch.Tensor | None = None,
        prompt_embeds: torch.Tensor | None = None,
        negative_prompt_embeds: torch.Tensor | None = None,
        output_type: str = 'pil',
        return_dict: bool = True,
        guidance_rescale: float = 0.0,
        apg: dict | None = None,
    ):
        if guidance_scale_model is not None and guidance_lambda is None:
            raise ValueError("guidance_scale_model requires guidance_lambda")
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor
        self.check_inputs(prompt, height, width, None, negative_prompt, prompt_embeds, negative_prompt_embeds)
        self._guidance_scale = guidance_scale
        cfg = self.do_classifier_free_guidance
        device = self._execution_device

        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt, device, num_images_per_prompt, cfg, negative_prompt=negative_prompt, prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds)
        batch_size = prompt_embeds.shape[0]
        if cfg:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])

        timesteps, _ = retrieve_timesteps(self.scheduler, num_inference_steps, device)
        if guidance_scale_model is not None:
            guidance_scale_model.check_num_steps(len(timesteps))
        latents = self.prepare_latents(batch_size, self.unet.config.in_channels, height, width, prompt_embeds.dtype,
                                       device, generator, latents)
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)
        if apg is not None:
            apg_step, alphas_cumprod = APG(**apg), self.scheduler.alphas_cumprod.to(device)

        for i, t in enumerate(self.progress_bar(timesteps)):
            latent_model_input = self.scheduler.scale_model_input(torch.cat([latents] * 2) if cfg else latents, t)
            noise_pred = self.unet(latent_model_input, t, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
            if cfg:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                if guidance_scale_model is None:
                    w = self.guidance_scale
                else:
                    w = guidance_scale_model(t, guidance_lambda, noise_pred_uncond, noise_pred_text,
                                             step_index=i).view(-1, 1, 1, 1)
                if apg is None:
                    noise_pred = noise_pred_uncond + w * (noise_pred_text - noise_pred_uncond)
                else:
                    a = alphas_cumprod[t]
                    to_x0 = lambda eps: (latents - (1 - a).sqrt() * eps) / a.sqrt()
                    x0 = apg_step(to_x0(noise_pred_text), to_x0(noise_pred_uncond), w)
                    noise_pred = (latents - a.sqrt() * x0) / (1 - a).sqrt()
                extra_step_kwargs['noise_pred_uncond'] = noise_pred_uncond
                if guidance_rescale > 0:
                    noise_pred = rescale_noise_cfg(noise_pred, noise_pred_text, guidance_rescale=guidance_rescale)
            latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]

        if output_type == 'latent':
            image = latents
        else:
            image = self.vae.decode(latents.to(self.vae.dtype) / self.vae.config.scaling_factor, return_dict=False)[0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        self.maybe_free_model_hooks()
        return StableDiffusionPipelineOutput(images=image, nsfw_content_detected=None) if return_dict else (image,)
