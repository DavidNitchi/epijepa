"""Epiplexity: how much of an embedding a ridge readout from a frozen random CNN can predict.

score(z, a) = 0.5 * log2 det(I + eta * W^T W),   W = a @ (z - mean(z))

where a is the ridge map from the reservoir's features on the same batch. A collapsed
embedding scores ~0; spreading predictable structure across more directions raises it.
Maximising this score, traded off against a view-invariance loss, is the whole method.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

RIDGE = 3.0  # readout regularisation
ETA = 30.0   # saturation inside the log-det


class ChannelNorm(nn.Module):
    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), (x.shape[1],)).permute(0, 3, 1, 2)


class Reservoir(nn.Module):
    """Frozen random CNN. Stride 2 after the first stage, so `channels` sets the depth."""

    def __init__(self, width, seed, channels=(16, 32, 64, 64)):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            layers, inc = [], 3
            for i, c in enumerate(channels):
                layers += [nn.Conv2d(inc, c, 3, 1 if i == 0 else 2, 1), ChannelNorm(), nn.ELU()]
                inc = c
            self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(2), nn.Flatten(),
                                     nn.Linear(channels[-1] * 4, width))
        self.requires_grad_(False)

    def forward(self, x):
        return self.net(x)


def ridge_map(h, lam=RIDGE):
    """(H^T H + lam I)^-1 H^T on standardised features, via QR. Shape [features, batch]."""
    h = ((h - h.mean(0)) / h.std(0, unbiased=False).clamp_min(1e-6) / math.sqrt(h.shape[1])).double()
    aug = torch.cat([h, math.sqrt(lam) * torch.eye(h.shape[1], dtype=h.dtype, device=h.device)])
    q, r = torch.linalg.qr(aug, mode="reduced")
    return torch.linalg.solve_triangular(r, q[: h.shape[0]].T, upper=True)


def score(z, a, eta=ETA):
    z = z.double()
    w = a @ (z - z.mean(0))
    eye = torch.eye(w.shape[1], dtype=w.dtype, device=w.device)
    return 0.5 * torch.linalg.slogdet(eye + eta * w.T @ w)[1] / math.log(2)


def heldout_score(z, h, eta=ETA, lam=RIDGE):
    """Cross-fitted score: only readout structure that two disjoint halves of the batch agree on counts.

    `score` measures W^T W for one readout W fitted on the whole batch. A ridge fit also finds weights for
    pure noise, so W^T W = (true structure) + (fitting noise), and the noise term is paid for in bits: unpredictable
    embeddings earn most of the score of predictable ones. Here the readout is fitted twice, W_a on the first
    half of the rows and W_b on the second, and W^T W is replaced by the symmetrised W_a^T W_b. The two fits
    share the true structure but their fitting noise is independent, so it averages out: noise earns ~0.

      S = 0.5 * sum_i sign(l_i) * log2(1 + eta * |l_i|),   l_i = eigenvalues of (W_a^T W_b + W_b^T W_a) / 2

    For l_i >= 0 this is the same log-det as `score`; the odd extension to l_i < 0 (the halves disagree in
    that direction) makes noise cancel in expectation instead of being clipped to a positive value.
    Rows must be ordered window-major with an even number of windows, so that the midpoint splits windows,
    not time steps of one window. Features are standardised on the whole batch (both fits use the same
    coordinates) and the ridge is scaled with the rows of each half (both fits estimate the full-batch W).
    """
    h = ((h - h.mean(0)) / h.std(0, unbiased=False).clamp_min(1e-6) / math.sqrt(h.shape[1])).double()
    z = z.double()
    n, w = h.shape[0] // 2, []
    for hh, zz in ((h[:n], z[:n]), (h[n:], z[n:])):
        aug = torch.cat([hh, math.sqrt(lam * hh.shape[0] / h.shape[0]) * torch.eye(h.shape[1], dtype=h.dtype, device=h.device)])
        q, r = torch.linalg.qr(aug, mode="reduced")
        w.append(torch.linalg.solve_triangular(r, q[: hh.shape[0]].T, upper=True) @ (zz - zz.mean(0)))
    m = w[0].T @ w[1]
    ev = torch.linalg.eigvalsh(0.5 * (m + m.T))
    return 0.5 * (ev.sign() * torch.log1p(eta * ev.abs())).sum() / math.log(2)


def epiplexity(z, x, reservoir, heldout=False):
    """Score of embedding z (differentiable) against the frozen reservoir's view of images x."""
    with torch.no_grad():
        h = reservoir(x)
        a = None if heldout else ridge_map(h)
    return heldout_score(z, h) if heldout else score(z, a)

def dynamics_epiplexity(z, x_next, reservoir, heldout=False):
    return epiplexity(z, x_next, reservoir, heldout)


class LatentReservoir(nn.Module):
    """Frozen random MLP on (z_t, a_t): the bounded observer of the latent dynamics.

    z and a enter through separate random layers and are summed, so a low-dimensional action is not drowned
    out by a 192-d latent (each branch has the same output variance for unit-variance inputs).

    depth = number of hidden layers (default 1: in -> 512 -> ELU -> width). Each extra hidden layer is
    Linear(hidden, hidden) -> non-affine LayerNorm -> ELU, as the CNN reservoir normalises before its ELUs:
    under PyTorch's default init the pre-activations shrink ~2x per layer, so without the norm an extra layer
    would sit in ELU's near-linear range and add little. The extra layers are drawn after the original
    ones, so depth=1 reproduces the earlier reservoir weight for weight.
    """

    def __init__(self, z_dim, a_dim, width, seed, hidden=512, depth=1):
        super().__init__()
        assert depth >= 1, depth
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.fz, self.fa = nn.Linear(z_dim, hidden), nn.Linear(a_dim, hidden, bias=False)
            self.out = nn.Linear(hidden, width)
            self.mid = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(depth - 1))
        self.requires_grad_(False)

    def forward(self, z, a):
        h = F.elu(self.fz(z) + self.fa(a))
        for m in self.mid:
            h = F.elu(F.layer_norm(m(h), (h.shape[-1],)))
        return self.out(h)


def action_centred(reservoir, z, a):
    """Features of (z_t, a_t) with their average over the batch's other actions removed:

        h_c(z_i, a_i) = h(z_i, a_i) - mean_j h(z_i, a_j)

    For a fixed state, h splits into what the observer would compute whatever the action (the mean over actions)
    and how THIS action moves it away from that. Only the second part is kept, so a readout from h_c can explain
    nothing about a target that evolves the same way under every action: content that stays put, changes on its
    own (a moving distractor) or is noise has zero covariance with h_c whenever actions vary independently of the
    state. What is left to score is the learnable structure in the consequences of actions.

    The mean runs over the actions of the rows in the same half of the batch (all n/2 of them, the row's own
    included), so the two halves that `heldout_score` fits separately share nothing. Rows must be ordered
    window-major, as for `heldout_score`. Costs (n/2)^2 reservoir rows per half: 2 x 36,864 at n = 384.
    """
    with torch.autocast(z.device.type, enabled=False):  # a difference of nearly equal features: keep it in fp32
        z, a = z.float(), a.float()
        n, out = z.shape[0] // 2, []
        for zz, aa in ((z[:n], a[:n]), (z[n:], a[n:])):
            k = zz.shape[0]
            if isinstance(reservoir, LatentReservoir) and len(reservoir.mid) == 0:
                # depth 1: h(z, a) = out(elu(fz(z) + fa(a))) with `out` affine, so the mean over actions can be taken
                # before it: the same features, without pushing k^2 rows through fz, fa and out
                hz, ha = reservoir.fz(zz), reservoir.fa(aa)
                mean = reservoir.out(F.elu(hz[:, None] + ha[None]).mean(1))
                own = reservoir.out(F.elu(hz + ha))
            else:
                mean = reservoir(zz.repeat_interleave(k, 0), aa.repeat(k, 1)).view(k, k, -1).mean(1)
                own = reservoir(zz, aa)
            out.append(own - mean)
        return torch.cat(out)


def latent_dynamics_epiplexity(z, a, z_next, reservoir, detach_inputs=False, heldout=False, centre_actions=False):
    """Score of z_{t+1} against a ridge readout from frozen random features of (z_t, a_t).

    Unlike `epiplexity`, the features depend on the encoder (through z_t), so the ridge map is differentiable:
    the encoder is rewarded both for a predictable z_{t+1} and for a z_t whose random features predict it.
    detach_inputs=True stops the second path (gradient through the target only).
    centre_actions=True scores against the action-centred features (`action_centred`).
    """
    z = z.detach() if detach_inputs else z
    h = action_centred(reservoir, z, a) if centre_actions else reservoir(z.float(), a.float())
    return heldout_score(z_next, h) if heldout else score(z_next, ridge_map(h))


def pixel_act_epiplexity(z, a, y, reservoir, heldout=True):
    """Score of a FIXED target y (frozen random-CNN features of the frame change, R(x_{t+1}) - R(x_t)) against the
    action-centred features of (z_t, a_t): how much of what the action does to the image becomes readable once
    the observer knows z_t.

    Same readout and log-det as latent_act; only the target differs. Whatever the encoder does, the target keeps the
    action's effect on the frame, so the action's average effect is explained even by a z_t that carries none of
    the controlled object (S > 0 at the collapsed state), and the pose-dependent rest can only be explained by
    putting the pose into z_t: the score's gradient does not vanish where latent_act's does (its target, z_{t+1} - z_t,
    shrinks with what the encoder leaves out). Content that moves the same way under every action (sliding
    distractors) has zero covariance with the centred features, as in latent_act. The gradient enters through the
    features only: y must carry none.
    """
    assert not y.requires_grad, "pixel_act's target is fixed: compute it without gradient"
    return latent_dynamics_epiplexity(z, a, y, reservoir, False, heldout, centre_actions=True)
