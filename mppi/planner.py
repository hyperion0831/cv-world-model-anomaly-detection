"""MPPI over spline knots: diffusion-forcing planner_v0_0 (MPPI_WAYPTS) without logging or validation.

Each iteration samples N knot sequences around the current mean (AR(1)-smoothed Gaussian noise, a per-step
delta box scaled to the knot spacing, a hard clamp to the [-1, 1] action cube), turns them into action
sequences with a natural cubic spline that starts at the current pusher position, scores those, and moves the
mean to the softmax-weighted average of the knots. The update is on the knots, never on the decoded actions.

evaluate(acts) -> rewards is supplied by the caller: (N, H, A) normalised actions in, (N,) rewards out.
"""
import numpy as np
import torch
from scipy.interpolate import CubicSpline


class MPPI:
    def __init__(self, evaluate, device, A=4, N=30, H=10, K=3, n_iter=30, sigma=0.05, beta=0.7,
                 reward_weight=200.0, fail_reward=-10.0, delta_lim=0.05, seed=0):
        assert 2 <= K < H, "need 2 <= knots < horizon"
        self.evaluate, self.A, self.N, self.H, self.K, self.n_iter = evaluate, A, N, H, K, n_iter
        self.sigma, self.beta, self.rw, self.fail = sigma, beta, reward_weight, fail_reward
        self.lim = delta_lim * (H / K)               # per-step box, scaled to the knot spacing
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def spline(self, anchor, knots):                 # (A,), (N,K,A) -> (N,H,A): natural cubic through [anchor | knots]
        pts = torch.cat([anchor.expand(len(knots), 1, self.A), knots], 1).double().cpu().numpy()
        acts = CubicSpline(np.arange(self.K + 1), pts, axis=1, bc_type="natural")(np.linspace(0, self.K, self.H + 1))
        return torch.from_numpy(acts[:, 1:]).float().to(knots.device).clamp(-1, 1)

    def sample(self, mean, anchor):                  # (K,A) -> (N,K,A): AR(1) noise, then the delta box in knot space
        x = mean.expand(self.N, self.K, self.A).clone()
        res = torch.zeros(self.N, self.A, device=x.device)
        for i in range(self.K):
            noise = torch.randn(self.N, self.A, generator=self.gen, device=x.device) * self.sigma
            res = self.beta * noise + (1.0 - self.beta) * res
            x[:, i] = (x[:, i] + res).clamp(-1, 1)
        prev = anchor
        for i in range(self.K):
            x[:, i] = (prev + (x[:, i] - prev).clamp(-self.lim, self.lim)).clamp(-1, 1)
            prev = x[:, i]
        return x

    def plan(self, anchor, mean):                    # anchor (A,) = current pusher, mean (K,A) = warm start
        for _ in range(self.n_iter):
            knots = self.sample(mean, anchor)
            r = self.evaluate(self.spline(anchor, knots)).to(knots.device).float()
            if (r <= self.fail + 1e-9).all():        # every candidate failed the CV read: hold the plan
                continue
            s = r * self.rw
            w = torch.softmax(s - s.max(), 0)        # max-subtract: exp(-2000) underflows in float32
            mean = (knots * w[:, None, None]).sum(0)
        return self.spline(anchor, mean[None])[0], mean   # (H,A) plan, (K,A) converged knots
