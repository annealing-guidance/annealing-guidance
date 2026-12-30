# This file includes and modifies code derived from:
#   - "DDIMScheduler" from Hugging Face Diffusers and Stanford University Team
#     Copyright 2025 Stanford University Team and The HuggingFace Team
#     Licensed under the Apache License, Version 2.0 (the "License");
#     you may not use this file except in compliance with the License.
#     You may obtain a copy of the License at
#         http://www.apache.org/licenses/LICENSE-2.0
#
import torch
from diffusers import DDIMScheduler
from diffusers.configuration_utils import register_to_config
from diffusers.schedulers.scheduling_ddim import DDIMSchedulerOutput
from diffusers.utils.torch_utils import randn_tensor


class MyDDIMScheduler(DDIMScheduler):
    """DDIM with per-example timesteps and, with `pred_sample_direction_with_null`, CFG++ renoising."""

    @register_to_config
    def __init__(self, pred_sample_direction_with_null: bool = False, **kwargs):
        super().__init__(**kwargs)
        if pred_sample_direction_with_null and self.config.prediction_type != 'epsilon':
            raise ValueError("pred_sample_direction_with_null=True requires prediction_type='epsilon'")

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
        eta: float = 0.0,
        use_clipped_model_output: bool = False,
        generator: torch.Generator | None = None,
        variance_noise: torch.Tensor | None = None,
        return_dict: bool = True,
        noise_pred_uncond: torch.Tensor | None = None,
    ) -> DDIMSchedulerOutput | tuple:
        if self.num_inference_steps is None:
            raise ValueError("Number of inference steps is 'None', run 'set_timesteps' after creating the scheduler")
        if self.config.pred_sample_direction_with_null and noise_pred_uncond is None:
            raise ValueError("pred_sample_direction_with_null=True requires `noise_pred_uncond`")

        self.alphas_cumprod = self.alphas_cumprod.to(sample.device)
        timestep = torch.as_tensor(timestep, device=sample.device)
        prev_timestep = timestep - self.config.num_train_timesteps // self.num_inference_steps
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = torch.where(prev_timestep >= 0, self.alphas_cumprod[prev_timestep], self.final_alpha_cumprod)
        variance = (1 - alpha_prod_t_prev) / (1 - alpha_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)

        shape = (-1,) + (1,) * (sample.ndim - 1)
        alpha_prod_t = alpha_prod_t.reshape(shape).to(sample.dtype)
        alpha_prod_t_prev = alpha_prod_t_prev.reshape(shape).to(sample.dtype)
        std_dev_t = (eta * variance ** 0.5).reshape(shape).to(sample.dtype)
        beta_prod_t = 1 - alpha_prod_t

        if self.config.prediction_type == 'epsilon':
            pred_original_sample = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
            pred_epsilon = model_output
        elif self.config.prediction_type == 'sample':
            pred_original_sample = model_output
            pred_epsilon = (sample - alpha_prod_t ** 0.5 * pred_original_sample) / beta_prod_t ** 0.5
        elif self.config.prediction_type == 'v_prediction':
            pred_original_sample = alpha_prod_t ** 0.5 * sample - beta_prod_t ** 0.5 * model_output
            pred_epsilon = alpha_prod_t ** 0.5 * model_output + beta_prod_t ** 0.5 * sample
        else:
            raise ValueError(f"Unknown prediction_type {self.config.prediction_type!r}")

        if self.config.thresholding:
            pred_original_sample = self._threshold_sample(pred_original_sample)
        elif self.config.clip_sample:
            pred_original_sample = pred_original_sample.clamp(-self.config.clip_sample_range, self.config.clip_sample_range)

        if use_clipped_model_output:
            pred_epsilon = (sample - alpha_prod_t ** 0.5 * pred_original_sample) / beta_prod_t ** 0.5
        if self.config.pred_sample_direction_with_null:
            pred_epsilon = noise_pred_uncond

        pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t ** 2) ** 0.5 * pred_epsilon
        prev_sample = alpha_prod_t_prev ** 0.5 * pred_original_sample + pred_sample_direction

        if eta > 0:
            if variance_noise is not None and generator is not None:
                raise ValueError("Pass either `generator` or `variance_noise`, not both")
            if variance_noise is None:
                variance_noise = randn_tensor(model_output.shape, generator=generator, device=model_output.device,
                                              dtype=model_output.dtype)
            prev_sample = prev_sample + std_dev_t * variance_noise

        if not return_dict:
            return prev_sample, pred_original_sample
        return DDIMSchedulerOutput(prev_sample=prev_sample, pred_original_sample=pred_original_sample)
