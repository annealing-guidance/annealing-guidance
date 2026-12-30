import types
from pathlib import Path

import pytest
import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection

from src.pipelines.my_pipeline_stable_diffusion_xl import MyStableDiffusionXLPipeline
from src.schedulers.my_scheduling_ddim import MyDDIMScheduler

SCHEDULER_KWARGS = dict(beta_start=0.00085, beta_end=0.012, beta_schedule='scaled_linear', clip_sample=False,
                        set_alpha_to_one=True)
STEP_MODES = {'scalar': torch.float32, 'batched': torch.float32, 'eta': torch.float32, 'fp16': torch.float16}


@pytest.mark.parametrize('cfgpp', [False, True])
@pytest.mark.parametrize('mode', list(STEP_MODES))
def test_step_matches_reference(cfgpp, mode):
    s = MyDDIMScheduler(**SCHEDULER_KWARGS, pred_sample_direction_with_null=cfgpp)
    s.set_timesteps(50)
    eps_hat, x, eps_u, z = torch.randn(4, 50, 2, 4, 2, 2, generator=torch.Generator().manual_seed(0)).to(STEP_MODES[mode])
    out = []
    for i, t in enumerate(s.timesteps):
        t_in = torch.stack([t, s.timesteps[-1 - i]]) if mode == 'batched' else t
        eta = 0.5 if mode == 'eta' else 0.0
        out.append(torch.stack(s.step(eps_hat[i], t_in, x[i], eta=eta, variance_noise=z[i] if eta else None,
                                      noise_pred_uncond=eps_u[i], return_dict=False)))
    ref = torch.load(Path(__file__).parent / 'data' / 'ddim_step_reference.pt')
    torch.testing.assert_close(torch.stack(out), ref[f'{cfgpp}-{mode}'])


def test_step_without_cfgpp_is_ddim():
    ours, official = MyDDIMScheduler(**SCHEDULER_KWARGS), DDIMScheduler(**SCHEDULER_KWARGS)
    for s in (ours, official):
        s.set_timesteps(50)
    eps, x = torch.randn(2, 1, 4, 8, 8, generator=torch.Generator().manual_seed(1))
    for t in ours.timesteps:
        torch.testing.assert_close(ours.step(eps, t, x).prev_sample, official.step(eps, t, x).prev_sample)


class CharTokenizer:
    model_max_length = 8
    added_tokens_encoder = {}

    def tokenize(self, text):
        return list(text)

    def __call__(self, prompts, padding='max_length', max_length=None, truncation=False, return_tensors='pt'):
        prompts = [prompts] if isinstance(prompts, str) else prompts
        ids = [[ord(c) % 997 + 3 for c in p][:self.model_max_length] for p in prompts]
        return types.SimpleNamespace(input_ids=torch.tensor([i + [1] * (self.model_max_length - len(i)) for i in ids]))


def tiny_sdxl_pipeline():
    torch.manual_seed(0)
    text = dict(bos_token_id=0, eos_token_id=2, pad_token_id=1, hidden_size=32, intermediate_size=37,
                num_attention_heads=4, num_hidden_layers=2, vocab_size=1000, projection_dim=32)
    unet = UNet2DConditionModel(
        sample_size=8, block_out_channels=(32, 64), layers_per_block=1, attention_head_dim=(2, 4),
        down_block_types=('DownBlock2D', 'CrossAttnDownBlock2D'), up_block_types=('CrossAttnUpBlock2D', 'UpBlock2D'),
        cross_attention_dim=64, norm_num_groups=8, transformer_layers_per_block=(1, 1), use_linear_projection=True,
        addition_embed_type='text_time', addition_time_embed_dim=8, projection_class_embeddings_input_dim=6 * 8 + 32)
    vae = AutoencoderKL(block_out_channels=(32, 64), down_block_types=('DownEncoderBlock2D',) * 2,
                        up_block_types=('UpDecoderBlock2D',) * 2, latent_channels=4, norm_num_groups=8)
    return MyStableDiffusionXLPipeline(
        vae=vae, unet=unet, scheduler=MyDDIMScheduler(**SCHEDULER_KWARGS), tokenizer=CharTokenizer(),
        tokenizer_2=CharTokenizer(), text_encoder=CLIPTextModel(CLIPTextConfig(**text)),
        text_encoder_2=CLIPTextModelWithProjection(CLIPTextConfig(**text)))


def test_apg_without_projection_threshold_or_momentum_is_cfg():
    pipe = tiny_sdxl_pipeline()
    sample = lambda **kw: pipe('a fox', height=16, width=16, num_inference_steps=5, guidance_scale=4.0,
                               output_type='latent', generator=torch.Generator().manual_seed(0), **kw).images
    cfg = sample()
    torch.testing.assert_close(sample(apg=dict(eta=1.0, norm_threshold=0.0, momentum=0.0)), cfg, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(sample(apg=dict(eta=0.0, norm_threshold=15.0, momentum=-0.5)), cfg, atol=1e-4)
