# Adaptive Projected Guidance (Sadat et al., 2024), applied to the denoised predictions.
import torch


def project(v, onto):
    dtype = v.dtype
    work = torch.float32 if v.device.type == 'mps' else torch.float64  # MPS has no float64
    v, onto = v.to(work), torch.nn.functional.normalize(onto.to(work), dim=[-1, -2, -3])
    parallel = (v * onto).sum(dim=[-1, -2, -3], keepdim=True) * onto
    return parallel.to(dtype), (v - parallel).to(dtype)


class APG:
    def __init__(self, eta=0.0, norm_threshold=15.0, momentum=-0.5):
        self.eta, self.norm_threshold, self.momentum = eta, norm_threshold, momentum
        self.running = 0

    def __call__(self, x0_cond, x0_uncond, scale):
        self.running = x0_cond - x0_uncond + self.momentum * self.running
        diff = self.running
        if self.norm_threshold > 0:
            norm = diff.norm(p=2, dim=[-1, -2, -3], keepdim=True)
            diff = diff * torch.clamp(self.norm_threshold / norm, max=1.0)
        parallel, orthogonal = project(diff, x0_cond)
        return x0_cond + (scale - 1) * (orthogonal + self.eta * parallel)
