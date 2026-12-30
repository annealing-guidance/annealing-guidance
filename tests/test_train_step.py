import types

import pytest
import torch
import torch.nn as nn

import src.utils.model_utils as model_utils
import src.utils.train_utils as train_utils
from scripts.train import forward_pass
from src.model.guidance_scale_model import ScalarMLP
from src.pipelines.my_pipeline_stable_diffusion_xl import MyStableDiffusionXLPipeline
from src.schedulers.my_scheduling_ddim import MyDDIMScheduler

LATENT = 16
CONFIG = {'training': {'prompt_noise': dict(add_noise=True, noise_scale=0.025, rescale=True, psi=1, t1=0, t2=1)}}


class MockUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, 3, padding=1)
        self.proj = nn.Linear(8, 4)
        self.pool = nn.Linear(6, 4)
        self.dtype = torch.float32
        self.device = torch.device('cpu')
        self.config = types.SimpleNamespace(in_channels=4, sample_size=LATENT)
        self.calls = []

    def forward(self, x, t, encoder_hidden_states, added_cond_kwargs, return_dict=False):
        self.calls.append(dict(t=t.clone(), embeds=encoder_hidden_states.detach().clone()))
        c = self.proj(encoder_hidden_states.mean(1)) + self.pool(added_cond_kwargs['text_embeds'])
        return (torch.tanh(self.conv(x)) * (1 + c[:, :, None, None]) + 1e-3 * t.float()[:, None, None, None] * x,)


def mock_encode_prompt(prompt, device, num_images_per_prompt=1):
    embeds, pooled = [], []
    for p in prompt:
        g = torch.Generator().manual_seed(sum(map(ord, p)))
        embeds.append(torch.randn(1, 5, 8, generator=g))
        pooled.append(torch.randn(1, 6, generator=g))
    embeds, pooled = torch.cat(embeds), torch.cat(pooled)
    return embeds, torch.zeros_like(embeds), pooled, torch.zeros_like(pooled)


class MockVAE:
    config = types.SimpleNamespace(scaling_factor=0.13025)
    device = 'cpu'
    dtype = torch.float32

    def to(self, *args, **kwargs):
        return self

    def encode(self, image):
        z = nn.functional.avg_pool2d(image, image.shape[-1] // LATENT)[:, :3]
        z = torch.cat([z, z[:, :1]], dim=1)
        return types.SimpleNamespace(latent_dist=types.SimpleNamespace(sample=lambda generator=None: z))


def make_pipeline(cfgpp=True, steps=50):
    scheduler = MyDDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule='scaled_linear', clip_sample=False,
                                set_alpha_to_one=True, pred_sample_direction_with_null=cfgpp)
    scheduler.set_timesteps(steps)
    return types.SimpleNamespace(unet=MockUNet().requires_grad_(False), scheduler=scheduler, vae=MockVAE(),
                                 device=torch.device('cpu'), encode_prompt=mock_encode_prompt,
                                 _get_add_time_ids=lambda *a, dtype=None: torch.zeros(1, 6))


def fix_inputs(monkeypatch, timesteps, lams, noise):
    """Pins timestep, lambda and noise of forward_pass to the given rows."""
    rows = []
    monkeypatch.setattr(train_utils, 'get_timestep', lambda p, batch_size: timesteps[rows[-1]])
    monkeypatch.setattr(torch, 'rand', lambda n: lams[rows[-1]])
    monkeypatch.setattr(torch, 'randn_like', lambda x: noise[rows[-1]])
    monkeypatch.setattr(train_utils, 'prompt_add_noise', lambda e, k, *a, **kw: (e, k))
    return rows


def test_default_step_is_unchanged():
    torch.manual_seed(123)
    pipeline = make_pipeline()
    model = ScalarMLP(hidden_size=128, output_size=1, n_layers=3)
    loss = forward_pass(CONFIG, pipeline, model, torch.rand(1, 3, 128, 128) * 2 - 1, ['p0'])
    loss.backward()
    torch.testing.assert_close(loss.item(), 0.36593180894851685, rtol=1e-6, atol=0)
    grads = [p.grad.double().sum().item() for p in model.parameters()]
    expected = [0.000483998908, 9.111482e-05, 0.008227140356, 0.000428173573, -0.002370043185,
                -0.00030284518, 0.011832582405, 0.002589600926, -0.02633104744, -0.007075771689]
    torch.testing.assert_close(grads, expected, rtol=1e-5, atol=1e-12)
    assert all(p.grad is None for p in pipeline.unet.parameters())
    first, second = pipeline.unet.calls
    assert (first['t'] - second['t'] == 20).all() and torch.equal(first['embeds'], second['embeds'])


def test_released_checkpoint_is_unchanged():
    state = torch.load('src/model/checkpoints/checkpoint.pt', weights_only=True, map_location='cpu')
    model = model_utils.load_guidance_scale_model(state['config'], None, state_dict=state, device=torch.device('cpu'))
    torch.manual_seed(0)
    eu, ec = torch.randn(6, 4, 128, 128), torch.randn(6, 4, 128, 128)
    ec = eu + ec * torch.tensor([0.002, 0.005, 0.01, 0.02, 0.04, 0.08]).view(-1, 1, 1, 1)
    means = [model(t, lam, eu, ec).mean().item() for t in (0, 20, 500, 980) for lam in (0.05, 0.4, 0.8)]
    expected = [1.0636672, 1.0828117, 1.1748864, 1.0626768, 1.0819618, 1.1747198,
                0.8735999, 0.918156, 1.1082237, 0.7144788, 0.7599793, 0.9985848]
    torch.testing.assert_close(means, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize('lam', [0.0, 1.0])
def test_both_loss_terms_reach_the_model(lam, monkeypatch):
    torch.manual_seed(0)
    model, images = ScalarMLP(hidden_size=16, output_size=1, n_layers=1), torch.rand(1, 3, 128, 128)
    fix_inputs(monkeypatch, [torch.tensor([500])], [torch.tensor([lam])], [torch.randn(1, 4, LATENT, LATENT)]).append(0)
    forward_pass(CONFIG, make_pipeline(), model, images, ['a cat']).backward()
    assert all(p.grad.abs().sum() > 0 for p in model.parameters())


def test_batch_gradient_equals_accumulated_single_samples(monkeypatch):
    torch.manual_seed(0)
    model = ScalarMLP(hidden_size=16, output_size=1, n_layers=1)
    pipeline = make_pipeline()
    images, prompts = torch.rand(4, 3, 128, 128), ['a cat', 'a dog', 'a car', 'a tree']
    t, lam, noise = torch.tensor([700, 500, 300, 100]), torch.tensor([0.1, 0.4, 0.7, 0.9]), torch.randn(4, 4, LATENT, LATENT)
    idx = [[0, 1, 2, 3]] + [[i] for i in range(4)]
    rows = fix_inputs(monkeypatch, [t[i] for i in idx], [lam[i] for i in idx], [noise[i] for i in idx])

    def grads(chunks):
        model.zero_grad()
        for i in chunks:
            rows.append(i)
            (forward_pass(CONFIG, pipeline, model, images[idx[i]], [prompts[j] for j in idx[i]]) / len(chunks)).backward()
        return [p.grad.clone() for p in model.parameters()]

    for a, b in zip(grads([0]), grads([1, 2, 3, 4])):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize('scale, renoise_with_null, expected', [(0.8, True, True), (0.8, False, False), (7.5, False, True)])
def test_cfgpp_runs_the_unconditional_branch_at_any_scale(scale, renoise_with_null, expected):
    fake = types.SimpleNamespace(
        _guidance_scale=scale,
        scheduler=types.SimpleNamespace(config=types.SimpleNamespace(pred_sample_direction_with_null=renoise_with_null)),
        unet=types.SimpleNamespace(config=types.SimpleNamespace(time_cond_proj_dim=None)))
    assert MyStableDiffusionXLPipeline.do_classifier_free_guidance.fget(fake) == expected
