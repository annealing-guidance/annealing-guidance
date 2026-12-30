import torch
import torch.nn as nn

import src.utils.model_utils as model_utils
import src.utils.train_utils as train_utils
from scripts.train import train_traj
from src.utils.traj import traj_loss
from tests.test_train_step import LATENT, make_pipeline

STEPS = 6


class StepScale(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.a = nn.Parameter(torch.as_tensor(a, dtype=torch.float32))

    def forward(self, t, l, eu, ec, step_index):
        return self.a[step_index].expand(len(eu))


def test_every_step_gets_gradient_from_later_deltas():
    pipeline = make_pipeline(cfgpp=False, steps=STEPS)
    model = StepScale(torch.full((STEPS,), 1.5))
    loss, _ = traj_loss(pipeline, model, ['a cat', 'a dog'], torch.ones(2), torch.ones(STEPS + 1))
    loss.backward()
    assert (model.a.grad != 0).all()


def test_eps_term_is_the_x0_gap_of_its_own_step():
    pipeline = make_pipeline(cfgpp=False, steps=STEPS)
    model = StepScale(torch.linspace(1.5, 4.0, STEPS))
    prompts, a = ['a cat', 'a dog'], model.a.detach()
    torch.manual_seed(0)
    loss, metrics = traj_loss(pipeline, model, prompts, torch.zeros(2), torch.ones(STEPS + 1))
    loss.backward()

    embeds, added = train_utils.encode_prompt(pipeline, prompts)
    torch.manual_seed(0)
    z, c = torch.randn(2, 4, LATENT, LATENT), []
    with torch.no_grad():
        for i, t in enumerate(pipeline.scheduler.timesteps):
            eu, ec = train_utils.denoise_single_step(pipeline, z, embeds, t.expand(2), added)[0].chunk(2)
            abar = pipeline.scheduler.alphas_cumprod[t]
            c.append((1 - abar) / abar * (ec - eu).pow(2).mean())  # eps term of step i: c_i (a_i - 1)^2
            z = pipeline.scheduler.step(eu + a[i] * (ec - eu), t.expand(2), z, return_dict=False)[0]
    c = torch.stack(c)
    torch.testing.assert_close(torch.tensor(metrics['eps_loss']), (c * (a - 1) ** 2).mean(), rtol=1e-5, atol=0)
    torch.testing.assert_close(model.a.grad, 2 * (a - 1) * c / STEPS, rtol=1e-4, atol=1e-12)


def test_train_traj_sets_the_delta_reference_and_saves_it(tmp_path):
    (tmp_path / 'captions.txt').write_text('a cat\na dog\n\na red car\n')
    config = {'seed': 0, 'guidance_scale_model': dict(
        hidden_size=16, output_size=1, n_layers=2, activation='silu', delta_feature='log_rms_m',
        output_activation='exp', w_bias=2), 'training': dict(
        objective='traj', max_steps=4, batch_size=2, accumulation_steps=2, save_interval=2, out_dir=str(tmp_path / 'out'),
        captions=str(tmp_path / 'captions.txt'), pilot_trajectories=3, grad_clip=1.0, optimizer_kwargs=dict(lr=1e-2))}
    pipeline = make_pipeline(cfgpp=False, steps=STEPS)
    torch.manual_seed(0)
    model = model_utils.load_guidance_scale_model(config, pipeline.scheduler, device=torch.device('cpu'))
    init = [p.clone() for p in model.parameters()]
    train_traj(config, pipeline, model, torch.optim.AdamW(model.parameters(), **config['training']['optimizer_kwargs']))
    model.check_num_steps(STEPS)
    assert all(not torch.equal(a, b) for a, b in zip(init, model.parameters()))
    (ckpt,) = (tmp_path / 'out').glob('checkpoints_*/checkpoint_step_4.pt')
    state = torch.load(ckpt, weights_only=True)
    loaded = model_utils.load_guidance_scale_model(state['config'], pipeline.scheduler, state_dict=state, device=torch.device('cpu'))
    assert torch.equal(loaded.delta_rms_ref, model.delta_rms_ref)
