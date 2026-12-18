"""Train LeWM with either SIGReg (LeWM's anti-collapse term) or epiplexity (EpiWM; the score is from EpiJEPA) as the regulariser.

Training starts from LeWM's released recipe: ViT-tiny encoder,
AdaLN predictor, MLP projectors (config/train/model/*.yaml), the dataset and transforms (utils.py, verbatim from
LeWM), AdamW lr 5e-5 / wd 1e-3, 1% linear warmup + cosine decay, grad-clip 1.0, bf16 autocast, batch 128,
history 3, frameskip 5. LeWM trains with Lightning; this is the same loop in plain PyTorch so the loss is visible
every few steps. Checkpoints are written with stable_worldmodel's save_pretrained, so LeWM's eval.py loads them.

  SIGReg:  loss = pred + 0.09 * SIGReg(z)                                   (model=sigreg)
  Epi:     loss = pred - lambda * S(z) / S0                                  (model=epi)
           S = epiplexity of the embeddings w.r.t. a frozen random CNN reservoir of the same frames
           (../epiplexity.py); S0 = S of the untrained model, averaged over 4 batches. The Epi arm's only
           architectural change is a non-affine BatchNorm on the projector output (module.ProjectorBN).
  Epi-dyn: as Epi, with loss.epi.target=next. z_t is scored against the reservoir's view of the NEXT frame
           x_{t+1} of the same window (epiplexity.dynamics_epiplexity); the last frame of a window is unscored,
           so the score sees B*(T-1) rows instead of B*T. S0 is measured the same way.
  Epi-lat: loss.epi.target=latent. The latent-dynamics score: a ridge readout from frozen random features of
           (z_t, a_t) onto z_{t+1} (epiplexity.latent_dynamics_epiplexity; a_t is the normalised action block the
           predictor sees). No pixels enter the score. target=latent_delta scores z_{t+1} - z_t instead, and
           loss.epi.detach_inputs=true stops the gradient through the (z_t, a_t) features.
  Epi-skip: loss.epi.target=latent_skip. The same features of (z_t, a_t), scored on the change ACROSS the input
           frame, z_{t+1} - z_{t-1}. Whatever is identical in the two outer frames (a static background, a resting
           object) cancels in the target exactly, however it is mixed into the latent dimensions, so it earns
           nothing. Unlike latent_delta the subtracted frame is not the input, so the target holds no copy of
           the input: per-frame noise in it is unpredictable from z_t and earns ~0 under heldout=true. The first
           frame of a window has no predecessor, so the score sees B*(T-2) rows (256 at the default sizes).
  Epi-act: loss.epi.target=latent_act, with loss.epi.heldout=true. The learnable structure in the CONSEQUENCES OF
           ACTIONS: the change z_{t+1} - z_t is scored against features of (z_t, a_t) from which their average
           over the batch's other actions has been removed (epiplexity.action_centred). Such features can only
           express how this action shifts the outcome away from what any action would have given, so nothing
           that evolves the same way whatever the agent does can be explained by them: a static background, a
           distractor moving on its own and per-frame noise all earn ~0, in any mixture of the latent dimensions.
           It is the forward counterpart of an inverse-dynamics loss (which asks whether the pair identifies the
           action and is capped by the action's dimension): it counts every latent direction the action moves.
           It needs held-out scoring: in-sample, the readout overfits and anything that varies is paid for.
           It assumes the actions in a batch vary independently of the state (true for noisy scripted data to the
           degree that the noise dominates); the part of the action that is a function of the state leaks credit
           to distractors that are predictable from the state.
           Bootstrap: the score is quadratic in the action-driven part of the latent change, so its gradient
           vanishes where the latent carries none of it: it can hold and sharpen such structure, not create it.
           Without distractors the prediction loss creates it (predicting the only moving thing needs the
           action). With distractors that are predictable on their own the prediction loss is satisfied by them
           first, the score stays at ~0 and no lambda helps (Reacher with rect2). loss.epi.boot=<w> adds
           w * S_latent / S0_latent, the plain latent score of the same rows (as target=latent, same reservoir,
           same held-out setting), which pays for every predictable direction, the task state included;
           loss.epi.boot_steps=<n> decays w linearly to zero over the first n steps (0 = constant). Logged as boot
           (the ratio) and boot_w. EXPERIMENTAL: in a small stand-in (ViT encoder, Reacher frames with rect2)
           w = 0.1 constant and w = 0.3 decayed did not prevent the collapse; it also pays for the distractors.
  Epi-act-cond: loss.epi.target=latent_act_cond, with loss.epi.heldout=true. latent_act with the centring made
           robust to a state-dependent policy (expert data). latent_act subtracts the features' mean over the batch's
           actions, the MARGINAL action distribution; when the action is partly a function of the state, what is left
           is partly a function of z_t, and that pays for anything in the latent that moves predictably (a distractor
           the expert reacts to, or that merely shares the latent with what it reacts to). Here the features'
           CONDITIONAL mean given z_t is removed as well: the action-centred features are ridge-regressed on chi(z_t),
           a second frozen random MLP of the latent alone, within each half of the batch, and only the residual is
           scored (epiplexity.state_centred). Under randomised actions this is latent_act in expectation; under any
           policy, only what the action tells about z_{t+1} beyond z_t is paid. In the synthetic test
           (analysis/centering_sim.py) a distractor the policy depends on earned ~10-45 bits under latent_act from
           R^2(a | state) = 0.1 up, ~0-1 here, for ~1-7% of the action's own signal under random actions.
           The conditional mean is fitted in-sample on each half's N/2 rows, so chi's capacity is a trade-off: too
           little leaves part of the conditional mean (leak), too much interpolates the rows and removes the action's
           own signal as well, the more so the more factors the latent has. In the test, with 2 / 6 / 12 agent
           factors, chi_width 64 kept ~99 / 82 / 84% of the signal under random actions and left ~3 / 10 / 15% of
           latent_act's distractor credit at R^2(a | state) = 0.64; width 512 left less leak but kept ~70% at 6-12.
           loss.epi.chi_width (64), loss.epi.chi_ridge (0.01: a shrunken fit leaves part of the conditional mean,
           i.e. leaks), loss.epi.chi_grad (false: no gradient through chi(z), so the encoder is not paid for making z
           hard for chi to fit). Logged: chi_r2, the share of the centred features' variance the fit removed. By
           chance alone it is ~chi_width / (N/2) (~0.33 at the defaults) when the latent is rich; above that it is
           the part of the features the policy makes predictable from z_t (0.65-0.75 at R^2(a | state) = 0.64 in
           the test). Near 1 means chi interpolates the rows: the action's signal is going with them.
           loss.epi.boot works as for latent_act.
  Epi-inv: loss.epi.target=latent_inv, with loss.epi.heldout=true. Inverse dynamics as the score: the same random MLP
           reservoir (LatentReservoir, built with a z-sized second branch) on (z_t, z_{t+1}), the same exact ridge fit
           and log-det, with the normalised action block a_t as the target (epiplexity.inverse_dynamics_epiplexity).
           The target is fixed, so the gradient reaches the encoder through the features only, at both frames
           (loss.epi.detach_inputs is refused). Only what identifies the action is paid, so static content, distractors
           that move on their own and noise earn ~0 held-out; but the log-det runs over the action's dimensions, so at
           most frameskip * action_dim directions (10, or 25 on Cube / Scene) earn anything, and on Reacher even the
           true state caps the action's R^2 at ~0.17 (see "Warm-up and floor"). A check of the inverse counterpart
           of latent / latent_act. In-sample it pays for high-rank features whatever they encode: run it held-out.
             python train.py data=dmc model=epi loss.reg=epi loss.epi.target=latent_inv loss.epi.heldout=true \
                 loss.epi.weight=1 probe=finger_pos distractor=rect2 max_steps=60000 run_name=reacher_inv_rect2
  Warm-up and floor (epi arms; meant for latent_act, whose score can hold the task state but not create it):
           loss.warmup.reg=<idm|sigreg|pixel_act> loss.warmup.frac=<f>: for the first round(f * max_steps) steps the
           anti-collapse term is not the epi score but
             idm     pred + w * MSE(head(z_t, z_{t+1}), a_t)   (w default 1; module.InverseDynamicsHead, a_t the
                     normalised action block the predictor sees, the pairs of reg_rows, never across a window)
             sigreg  pred + w * SIGReg(z)                      (w default 0.09, LeWM's)
             pixel_act  pred - w * S_px / S0_px                (w default 1; the Epi-pix score below, S0_px its own
                     untrained normaliser; px_ratio = S_px / S0_px is logged in both phases)
           (w = loss.warmup.weight), then the loss switches, hard, to the epi arm's (pred - lambda * S / S0). S0 is
           still measured on the untrained model. loss.epi.sigreg_floor=<w_s> instead adds w_s * SIGReg(z) to the
           epi loss at every epi step. Why: with distractors that are predictable on their own (Reacher, rect2) the
           BatchNorm'd latent has a fixed variance budget, and per unit of variance the prediction loss charges the
           arm (eps_A, action-dependent) more than the rectangles (eps_R ~ 0). The held-out latent_act score pays
           0.5 * log2(1 + eta * alpha * rho_A) for an arm share alpha, rho_A the action-explained part of its
           change, so the arm grows from a small share iff
             (lambda / S0) * eta * rho_A / (2 ln 2)  [= 0.066 lambda rho_A at eta 30, S0 327]  >  eps_A - eps_R
           Both sides are quadratic in the arm's amplitude, so its gradient vanishes at zero: a warm-up only
           provides the seed, and the seed survives the switch only if the inequality holds. The floor adds a term
           whose slope does not vanish at the collapsed state (SIGReg penalises a low-rank latent), but it also
           keeps the rectangles, so it must stay small (LeWM's 0.09 makes the latent isotropic). Measured: the idm
           warm-up never left the action mean (idm = 1.00 throughout, so no gradient reached the encoder): a
           frameskip-5 block is 10 i.i.d. actions of which ~2 combinations move the arm between two frames, so even
           the true state caps the IDM's R^2 at 0.165 (0.176 from three frames; analysis/action_identifiability.py).
           The action itself is not the problem: it explains rho_A ~ 0.67 of the fingertip's change over one block
           (0.73 over two), while the velocity explains only ~0.15. The sigreg warm-up (0.1, lambda 1 and 3) kept
           erank ~45 but never put the arm in the latent: probe_r2 ~ 0, idm ~ 1 and the latent_act epi_ratio ~ 0
           for all 6000 steps (the rectangles fill the budget), and after the switch erank fell to ~2.5 by step 10k.
           So with rect2 the problem is creating the arm, not holding it: a seed from any objective that the
           rectangles alone satisfy (pred, SIGReg, a latent-space score) is empty.
           Probes, never part of the loss of the model: an idm head (on whenever a warm-up or `probe` is on) trains
           on DETACHED latents outside an idm warm-up, so `idm` < 1 says the latent pair identifies the action;
           probe=<column> (e.g. finger_pos on Reacher) adds a linear head from detached z_t to that dataset column,
           logged as probe_r2 (R^2 on each batch before the head's update on it, i.e. held out) and val_probe_r2.
           Both heads have their own AdamW (loss.idm.lr), are created outside the model's RNG stream and are not saved.
           `phase` (1 = warm-up, 2 = epi) is logged whenever a warm-up is set.
             python train.py data=dmc model=epi loss.reg=epi loss.epi.target=latent_act loss.epi.heldout=true \
                 loss.epi.weight=1 loss.warmup.reg=sigreg loss.warmup.frac=0.1 probe=finger_pos distractor=rect2 \
                 max_steps=60000 run_name=reacher_act_sigwarm
             ... loss.epi.sigreg_floor=0.003 probe=finger_pos ...   (the floor, no warm-up)
  Epi-pix: loss.epi.target=pixel_act, with loss.epi.heldout=true. latent_act's action-centred features of (z_t, a_t)
           and its held-out log-det, scored against a FIXED target: the change of the frozen CNN reservoir's view
           of the frame, R(x_{t+1}) - R(x_t) (epiplexity.pixel_act_epiplexity; the reservoir is the frame arm's,
           run once per batch without gradient). Content that moves the same way under every action (sliding
           rectangles) has zero covariance with the centred features, as in latent_act. The difference is at the
           collapsed state: latent_act's target z_{t+1} - z_t shrinks with what the encoder leaves out, so with the
           controlled object at amplitude eps in z the explained eigenvalue is l ~ eps^2 and dS/deps -> 0; here the
           target keeps the object's motion whatever the encoder does, the action's pose-averaged effect is read
           even from a z_t without the object (l0 > 0) and the pose-dependent rest only by encoding the pose, so
           l ~ l0 + c * eps and dS/deps = eta * c / (1 + eta * l0) at eps = 0. It CREATES the object in the latent
           where latent_act can only hold it; it does not remove the distractors (the score is neutral on them, the
           prediction loss still likes them). It needs l0 > 0, i.e. a pose-averaged action effect on the frozen
           features (analysis/pixel_act_check.py measures it, and the slope, on the dataset's frames). On the
           smoke test's stand-in the systematic pull toward the state at the collapsed state was non-zero for
           pixel_act and zero within noise for latent_act, but only ~2% of one batch's gradient: the held-out
           score's batch-to-batch noise dominates a single step and the pull acts over thousands of steps.
           See docs/reacher_collapse.md for the Reacher findings that motivate it.
             python train.py data=dmc model=epi loss.reg=epi loss.epi.target=pixel_act loss.epi.heldout=true \
                 loss.epi.weight=1 probe=finger_pos distractor=rect2 max_steps=60000 run_name=reacher_pix_rect2
             ... loss.epi.target=latent_act loss.warmup.reg=pixel_act loss.warmup.frac=0.2 ...   (as a warm-up)
  Warm start: init_from=<run>/<weights file> (under $STABLEWM_HOME/checkpoints) loads a trained model before the
           first step (S0 is still measured on the untrained one). A diagnostic, e.g. whether a representation
           learned without distractors survives training with them; not a from-scratch result.
  Held-out: loss.epi.heldout=true (any target) trains on the cross-fitted score (epiplexity.heldout_score): the
           readout is fitted on each half of the batch's windows and only structure both fits agree on counts,
           so unpredictable embeddings earn ~0 instead of most of the score. S0 stays the in-sample score of the
           untrained model, so lambda means the same with and without it; `epi_in` logs the in-sample score.
  Distractor: distractor=28 (any arm) overwrites a 28-px corner patch of every frame with random colours, and
           distractor=s12 overwrites 12 randomly placed 14-px cells with random grey levels (never on the agent),
           both redrawn per frame (distractor.NoisePatch). distractor=wood (TwoRoom, Push-T), woodcube (Cube) and
           woodreacher (Reacher) replace the background with a wood crop that is fixed within an episode and differs between
           episodes (distractor.EpisodeWood, MotionJEPA's protocol): predictable in time, irrelevant to the task.
           Evaluate such a model with `eval.py ... +distractor=<same>`.
           distractor=rect2 draws CF-JEPA's moving distractors instead: 2 coloured rectangles per episode sliding
           along the frame edges at a constant speed (distractor.EdgeRects; rect<N> for N of them; TwoRoom,
           Reacher, Cube, Push-T; drawn under the task, by a rule per environment: distractor.RECT_ENVS). They are predictable in time to the degree one frame reveals their speed, and no action
           moves them.
  Stale noise: stale_noise=0.5 (any arm; a training augmentation, never applied in evaluation). On each frame, with
           that probability, every 14-px cell showing only what stayed put through the sample's window is filled
           with random grey, redrawn per frame (distractor.StaleNoise). Static content then comes and goes
           unpredictably from frame to frame, which the prediction loss and the latent score both push against,
           while whatever moved stays visible. stale_cells=0.3 noises that fraction of the unchanged cells instead
           of all of them. Evaluate with the model's distractor only (e.g. +distractor=wood); there is no eval key.

Settings behind the reported results (steps matter: the cosine schedule spans max_steps):
  python train.py data=tworoom model=epi loss.reg=epi loss.epi.weight=0.03 max_steps=30000  run_name=tw_epi
  python train.py data=pusht   model=epi loss.reg=epi loss.epi.weight=0.1  max_steps=60000  run_name=pusht_epi
  python train.py data=ogb     model=epi loss.reg=epi loss.epi.weight=0.03 max_steps=60000  run_name=cube_epi
  python train.py data=dmc     model=epi loss.reg=epi loss.epi.weight=0.3  max_steps=200000 run_name=reacher_epi
Scene (OGBench Scene play data from collect.py; not one of LeWM's environments, so no published setting):
  python train.py data=scene   model=epi loss.reg=epi loss.epi.target=latent loss.epi.weight=0.03 max_steps=60000 run_name=scene_latent
  python train.py data=pusht   model=sigreg loss.reg=sigreg max_steps=60000 run_name=pusht_sigreg   # our SIGReg control
Dynamics variant (same settings, one extra key):
  python train.py data=tworoom model=epi loss.reg=epi loss.epi.target=next   loss.epi.weight=0.03 max_steps=30000 run_name=tw_epi_next
  python train.py data=tworoom model=epi loss.reg=epi loss.epi.target=latent loss.epi.weight=0.03 max_steps=30000 run_name=tw_epi_latent
Static background (wood), the two fixes under test, each on its own:
  python train.py data=tworoom model=epi loss.reg=epi loss.epi.target=latent_skip loss.epi.weight=0.1 distractor=wood max_steps=30000 run_name=tw_skip_wood
  python train.py data=tworoom model=epi loss.reg=epi loss.epi.target=latent      loss.epi.weight=0.1 distractor=wood stale_noise=0.5 max_steps=30000 run_name=tw_latent_wood_stale
Moving distractors (CF-JEPA's sliding rectangles, N = 2) with the action-centred score:
  python train.py data=tworoom model=epi loss.reg=epi loss.epi.target=latent_act loss.epi.heldout=true loss.epi.weight=0.3 distractor=rect2 max_steps=30000 run_name=tw_act_rect2
Expert (state-dependent) actions, the conditionally centred score:
  python train.py data=cube model=epi loss.reg=epi loss.epi.target=latent_act_cond loss.epi.heldout=true loss.epi.weight=0.3 max_steps=60000 run_name=cube_act_cond
Any config key can be overridden with key=value (e.g. seed=2, num_workers=4).
Throughput: the DataLoader workers only read frames (data_fast.py reads just the frames a window uses; the released
datasets store 100 frames per compressed chunk, so rewrite them once with scripts/rechunk_h5.py) and ship them as uint8; the sliding rectangles, the preprocessing and the noise patch run on the batch on the GPU
(gpu_aug.py). Same images as the CPU chain; gpu_aug=false strided_read=false restores the old path exactly.
Logs carry data_ms / step_ms / gpu_ms / data_frac: how much of a step was spent waiting for data.
"""
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf
from stable_worldmodel.wm.utils import save_pretrained

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from epiplexity import (LatentReservoir, Reservoir, StateReservoir, dynamics_epiplexity, epiplexity, state_centred,  # noqa: E402  (EpiJEPA, repo root)
                        inverse_dynamics_epiplexity, latent_dynamics_epiplexity, pixel_act_epiplexity)
from distractor import EdgeRects, EpisodeWood, NoisePatch, RectFrames, StaleNoise, WoodFrames, is_rect, is_wood, rect_env  # noqa: E402
from data_fast import fast_dataset  # noqa: E402
from gpu_aug import GpuEdgeRects, GpuPipeline  # noqa: E402
from module import InverseDynamicsHead, SIGReg  # noqa: E402  (SIGReg: LeWM, verbatim)
from utils import get_column_normalizer, get_img_preprocessor  # noqa: E402  (LeWM, verbatim)

OmegaConf.register_new_resolver("eval", eval, replace=True)


def load_cfg(argv):
    """LeWM's config/train/lewm.yaml + data/<data>.yaml + model/<model>.yaml, then key=value overrides."""
    cli = dict(a.lstrip("+").split("=", 1) for a in argv)
    raw = OmegaConf.to_container(OmegaConf.load(HERE / "config/train/lewm.yaml"), resolve=False)
    for k in ("defaults", "subdir", "trainer", "wandb", "output_model_name"):  # Lightning/hydra-launcher only
        raw.pop(k, None)
    cfg = OmegaConf.create(raw)
    cfg.data = OmegaConf.load(HERE / f"config/train/data/{cli.pop('data', 'pusht')}.yaml")
    cfg.model = OmegaConf.load(HERE / f"config/train/model/{cli.pop('model', 'sigreg')}.yaml")
    cfg.run_name, cfg.max_steps, cfg.ckpt_every, cfg.log_every = "unnamed", 60000, 10000, 200
    cfg.out_dir = "runs"
    cfg.distractor = 0  # distractor.py. Per-frame noise: 28 = corner patch of 28 px, s12 = 12 scattered cells. Static
    #                     per-episode background: wood (white backgrounds), woodcube, woodreacher. Moving rectangles
    #                     (CF-JEPA): rect2 = two of them, rect<N>, rect<N>s5 = speed per model step. 0 = off
    cfg.stale_noise = 0  # training augmentation (distractor.StaleNoise): probability, per frame, of filling the cells that
    #                      did not change within the window with random grey. 0 = off. Not applied in evaluation
    cfg.stale_cells = 1.0  # ... and the fraction of those cells that is filled on such a frame
    cfg.init_from = ""  # "<run>/<weights file>" under $STABLEWM_HOME/checkpoints: start from that model (see "Warm start")
    cfg.gpu_aug = True  # rectangles, uint8 -> float preprocessing and noise patch on the GPU, on the batch (gpu_aug.py);
    #                     false = in the DataLoader workers, as before. Same images either way (see gpu_aug.py)
    cfg.strided_read = True  # read only the frames a window uses from the h5 file (data_fast.py); same samples
    cfg.probe = ""  # dataset column (e.g. finger_pos on Reacher) for a linear probe on detached latents (see "Warm-up and floor")
    for k in cli:
        if OmegaConf.select(cfg, k) is None:
            raise KeyError(f"unknown config key {k!r}")
    cfg.merge_with(OmegaConf.from_dotlist([f"{k}={v}" for k, v in cli.items()]))
    if cfg.probe:  # loaded (and normalised: R^2 does not see an affine rescaling) with the other columns
        for key in ("keys_to_load", "keys_to_cache"):
            if cfg.probe not in cfg.data.dataset[key]:
                cfg.data.dataset[key].append(cfg.probe)
    return cfg


def has_column(dataset, col):
    try:
        dataset.get_col_data(col)
        return True
    except Exception:
        return False


def effective_rank(z):
    sv = torch.linalg.svdvals((z - z.mean(0)).float())
    p = sv / sv.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))


TARGETS = ("frame", "next", "latent", "latent_delta", "latent_skip", "latent_act", "latent_act_cond", "latent_inv",
           "pixel_act")


def reg_rows(emb, pixels, action, target):
    """Arguments of the epiplexity score, each flattened over (window, time) to [N, ...].

    frame:        (z_t, x_t)             every frame with its own embedding (EpiWM), N = B*T
    next:         (z_t, x_{t+1})         N = B*(T-1)
    latent:       (z_t, a_t, z_{t+1})    N = B*(T-1); latent_delta, latent_act and latent_act_cond score
                                         z_{t+1} - z_t instead (the last two against centred features, see score_fn)
    latent_skip:  (z_t, a_t, z_{t+1} - z_{t-1})   N = B*(T-2): input frames t = 1 .. T-2
    latent_inv:   (z_t, z_{t+1}, a_t)    N = B*(T-1); inverse dynamics, the action is the target (idm_rows)
    pixel_act:    (z_t, a_t, R_{t+1} - R_t)       N = B*(T-1); `pixels` must then be the frozen CNN reservoir's
                                         features of the frames, [B, T, W] (forward computes them once per batch)
    Pairs never cross a window: slice on the time axis BEFORE flattening.
    """
    def flat(t):
        return t.reshape(-1, *t.shape[2:]).float()

    if target == "frame":
        return flat(emb), flat(pixels)
    if target == "latent_inv":
        return idm_rows(emb, action)
    if target == "next":
        return flat(emb[:, :-1]), flat(pixels[:, 1:])
    if target == "pixel_act":  # a fixed target: the change of the reservoir's view of the frame
        return flat(emb[:, :-1]), flat(action[:, :-1]), flat(pixels[:, 1:] - pixels[:, :-1])
    if target == "latent_skip":  # the frame before the input is subtracted, never the input itself
        assert emb.shape[1] >= 3, "latent_skip needs windows of at least 3 frames"
        return flat(emb[:, 1:-1]), flat(action[:, 1:-1]), flat(emb[:, 2:] - emb[:, :-2])
    z, z_next = emb[:, :-1], emb[:, 1:]
    return flat(z), flat(action[:, :-1]), flat(z_next - z if target in ("latent_delta", "latent_act", "latent_act_cond") else z_next)


def idm_rows(emb, action):
    """Inverse-dynamics rows (z_t, z_{t+1}, a_t), flattened over (window, time) to [B*(T-1), ...]: the pairs of
    reg_rows' latent targets, sliced on the time axis before flattening so they never cross a window."""
    def flat(t):
        return t.reshape(-1, *t.shape[2:]).float()

    return flat(emb[:, :-1]), flat(emb[:, 1:]), flat(action[:, :-1])


def build_transforms(cfg, dataset, name):
    """The per-sample (DataLoader worker) transform chain, as (name, transform) pairs in the order they run
    (bench_loader.py times each), and the GpuPipeline that forward() applies to the batch (None if gpu_aug=false).

    gpu_aug=true moves the image steps out of the workers: the sliding rectangles, the uint8 -> normalised float
    conversion and the noise patch run on the batch on the GPU (gpu_aug.py), and the workers ship raw uint8
    frames. The static background (wood) and stale noise stay in the workers. gpu_aug=false is the CPU chain as
    it always was. Returns the dataset too: the per-episode distractors reload it with their extra columns.
    """
    dcfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dcfg.pop("name")
    on_gpu = bool(cfg.gpu_aug)
    rect_on_gpu = on_gpu and is_rect(cfg.distractor) and not cfg.stale_noise  # stale noise must see the rectangles
    if on_gpu and is_rect(cfg.distractor) and cfg.stale_noise:
        print("[gpu_aug] stale_noise runs after the rectangles in the workers, so the rectangles stay on the CPU too", flush=True)
    transforms, gpu_rects, ep_col = [], None, None
    if is_wood(cfg.distractor) or is_rect(cfg.distractor):  # per-episode distractors: first step, on the raw frames, as eval.py does
        ep_col = next((c for c in ("ep_idx", "episode_idx") if has_column(dataset, c)), None)
        assert ep_col, f"distractor={cfg.distractor} needs the dataset's episode column (ep_idx or episode_idx)"
        extra = [ep_col] + (["step_idx"] if is_rect(cfg.distractor) else [])  # rectangles move: they need each frame's step
        # cached too: small integer columns, read from memory instead of from the h5 file for every sample
        dataset = fast_dataset(swm.data.load_dataset(name, transform=None, **{
            **dcfg, "keys_to_load": [*dcfg["keys_to_load"], *extra],
            "keys_to_cache": [*dcfg.get("keys_to_cache", []), *extra]}), cfg.strided_read)
        if is_wood(cfg.distractor):  # static background (distractor.EpisodeWood)
            transforms += [("wood", WoodFrames(EpisodeWood(cfg.distractor, seed=cfg.seed), ep_col))]
        else:  # CF-JEPA's sliding rectangles (distractor.EdgeRects)
            rects = EdgeRects(cfg.distractor, seed=cfg.seed, env=rect_env(name))
            if rect_on_gpu:
                gpu_rects = GpuEdgeRects(rects, int(np.max(dataset.get_col_data(ep_col))) + 1)
            else:
                transforms += [("rect", RectFrames(rects, ep_col))]
    if cfg.stale_noise:  # training augmentation on the raw frames, after the background they are trained with is in place
        transforms += [("stale_noise", StaleNoise(cfg.stale_noise, cfg.stale_cells))]
    noise = NoisePatch(cfg.distractor) if cfg.distractor and not is_wood(cfg.distractor) and not is_rect(cfg.distractor) else None
    if not on_gpu:
        transforms += [("img_preprocess", get_img_preprocessor(source="pixels", target="pixels", img_size=cfg.img_size))]
        if noise is not None:  # last image step, so the encoder and the frame reservoir both see the patch
            transforms += [("noise_patch", spt.data.transforms.WrapTorchTransform(noise, source="pixels", target="pixels"))]
    transforms += [(f"normalize_{c}", get_column_normalizer(dataset, c, c)) for c in cfg.data.dataset.keys_to_load if not c.startswith("pixels")]
    gpu = None
    if on_gpu:  # the stats stable_pretraining's ToImage uses (utils.get_img_preprocessor)
        stats = spt.data.dataset_stats.ImageNet
        gpu = GpuPipeline(stats["mean"], stats["std"], cfg.img_size, rects=gpu_rects, ep_col=ep_col, noise=noise)
    return dataset, transforms, gpu


def dataset_name(cfg):
    name = cfg.data.dataset.name
    if name.endswith(".lance") and not (Path(os.environ["STABLEWM_HOME"]) / "datasets" / name).exists():
        name = name.replace(".lance", ".h5")  # the HF mirror ships HDF5
    return name


def load_raw_dataset(cfg, strided=None):
    """The dataset as LeWM's train.py loads it, without transforms; and its resolved name. strided (default
    cfg.strided_read) reads only the frames a window uses when the file stores one frame per chunk (data_fast.py;
    scripts/rechunk_h5.py): the same samples, ~5x less decoding."""
    dcfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dcfg.pop("name")
    name = dataset_name(cfg)
    ds = swm.data.load_dataset(name, transform=None, **dcfg)
    return fast_dataset(ds, cfg.strided_read if strided is None else strided), name


def build_data(cfg):
    """Dataset with its transform chain, the train/val split and both DataLoaders (as LeWM's train.py).

    Also sets cfg.model.action_encoder.input_dim. Returns a namespace with dataset, transforms (the (name,
    transform) pairs of build_transforms), gpu (the GpuPipeline, or None), train_set, val_set, train_dl, val_dl.
    """
    dataset, name = load_raw_dataset(cfg)
    dataset, transforms, gpu = build_transforms(cfg, dataset, name)
    dataset.transform = spt.data.transforms.Compose(*(t for _, t in transforms))
    cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")
    gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=gen)
    train_dl = torch.utils.data.DataLoader(
        train_set, shuffle=True, drop_last=True, generator=gen, batch_size=cfg.loader.batch_size,
        num_workers=cfg.num_workers, pin_memory=True, persistent_workers=cfg.num_workers > 0,
        prefetch_factor=cfg.loader.prefetch_factor if cfg.num_workers > 0 else None)
    # validation reads 20 batches every ckpt_every steps: a couple of short-lived workers, so it does not keep
    # processes (and their prefetched batches) competing with the training workers for the job's CPUs
    vw = min(2, cfg.num_workers)
    val_dl = torch.utils.data.DataLoader(
        val_set, shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(0),
        batch_size=cfg.loader.batch_size, num_workers=vw, pin_memory=True, persistent_workers=False,
        prefetch_factor=2 if vw > 0 else None)
    return SimpleNamespace(dataset=dataset, transforms=transforms, gpu=gpu, train_set=train_set, val_set=val_set,
                           train_dl=train_dl, val_dl=val_dl)


def main():
    cfg = load_cfg(sys.argv[1:])
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    dev = "cuda"
    use_epi = cfg.loss.reg == "epi"
    assert cfg.loss.reg in ("sigreg", "epi")
    assert use_epi == cfg.model.projector["_target_"].endswith("ProjectorBN"), "use model=epi with loss.reg=epi"
    target = cfg.loss.epi.target
    assert target in TARGETS, f"loss.epi.target must be one of {TARGETS}"
    latent = target.startswith("latent") or target == "pixel_act"  # a random MLP on (z_t, a_t), fp32 readout
    # pixel_act rows (z_t, a_t, R(x_{t+1}) - R(x_t)) are needed as the target or as the warm-up's score
    px_warm = cfg.loss.warmup.reg == "pixel_act" and float(cfg.loss.warmup.frac) > 0
    need_px = target == "pixel_act" or px_warm
    assert not need_px or cfg.loss.reg == "epi", "pixel_act (target or warm-up) is an epi score: use loss.reg=epi"
    assert not (target == "pixel_act" and bool(cfg.loss.epi.detach_inputs)), \
        "pixel_act's gradient enters through the (z_t, a_t) features only: loss.epi.detach_inputs must be false"
    assert not (px_warm and target == "pixel_act"), "loss.warmup.reg=pixel_act is a warm-up for another target"
    assert not (target == "latent_inv" and bool(cfg.loss.epi.detach_inputs)), \
        "latent_inv's gradient enters through the (z_t, z_{t+1}) features only: loss.epi.detach_inputs must be false"

    # ---- data (as LeWM's train.py)
    data = build_data(cfg)
    train_set, val_set, train_dl, val_dl, gpu_aug = data.train_set, data.val_set, data.train_dl, data.val_dl, data.gpu

    # ---- model, regularisers, optimiser
    model = hydra.utils.instantiate(cfg.model).to(dev)
    sigreg = SIGReg(**cfg.loss.sigreg.kwargs).to(dev)
    reservoir = Reservoir(cfg.loss.epi.width, cfg.loss.epi.reservoir_seed).to(dev).eval()  # frozen random CNN
    if (latent and target != "latent_inv") or need_px:  # frozen random MLP on (z_t, a_t) instead of a CNN on frames
        lat_res = LatentReservoir(cfg.model.projector.output_dim, cfg.model.action_encoder.input_dim,
                                  cfg.loss.epi.width, cfg.loss.epi.reservoir_seed,
                                  depth=cfg.loss.epi.latent_depth).to(dev).eval()
    if target == "latent_inv":  # the same random MLP on (z_t, z_{t+1}): its action branch takes z_{t+1}
        inv_res = LatentReservoir(cfg.model.projector.output_dim, cfg.model.projector.output_dim,
                                  cfg.loss.epi.width, cfg.loss.epi.reservoir_seed,
                                  depth=cfg.loss.epi.latent_depth).to(dev).eval()
    chi, chi_lam, chi_grad = None, float(cfg.loss.epi.get("chi_ridge", 0.01)), bool(cfg.loss.epi.get("chi_grad", False))
    if target == "latent_act_cond":  # frozen random MLP on z_t alone: the regressors of the features' conditional mean
        chi = StateReservoir(cfg.model.projector.output_dim, int(cfg.loss.epi.get("chi_width", 64)),
                             cfg.loss.epi.reservoir_seed + 1000).to(dev).eval()

    heldout = bool(cfg.loss.epi.heldout)
    if use_epi and target in ("latent_act", "latent_act_cond", "latent_inv", "pixel_act") and not heldout:
        print(f"[{cfg.run_name}] WARNING: target={target} with the in-sample score pays for anything that varies "
              "(noise and moving distractors included); it is meant to run with loss.epi.heldout=true", flush=True)

    def px_fn(prows, heldout=heldout):
        """The pixel_act score: action-centred features of (z_t, a_t) against R(x_{t+1}) - R(x_t)."""
        return pixel_act_epiplexity(*prows, lat_res, heldout)

    def score_fn(rows, heldout=heldout):
        if target == "pixel_act":
            return px_fn(rows, heldout)
        if target == "latent_inv":
            return inverse_dynamics_epiplexity(*rows, inv_res, heldout)
        if latent:
            return latent_dynamics_epiplexity(*rows, lat_res, cfg.loss.epi.detach_inputs, heldout,
                                              centre_actions=target == "latent_act", chi=chi, chi_lam=chi_lam,
                                              chi_grad=chi_grad)
        return (dynamics_epiplexity if target == "next" else epiplexity)(*rows, reservoir, heldout)

    boot, boot_steps = float(cfg.loss.epi.get("boot", 0.0)), int(cfg.loss.epi.get("boot_steps", 0))
    assert boot == 0 or (use_epi and target in ("latent_act", "latent_act_cond")), \
        "loss.epi.boot is the bootstrap of target=latent_act / latent_act_cond"

    def boot_fn(rows, heldout=heldout):
        """The plain latent score of the action-centred arm's rows: z_{t+1} from features of (z_t, a_t)."""
        z, a_, dz = rows
        return latent_dynamics_epiplexity(z, a_, z + dz, lat_res, cfg.loss.epi.detach_inputs, heldout)

    def boot_weight(step):
        return boot * max(0.0, 1.0 - step / boot_steps) if boot_steps else boot

    # warm-up, floor and probes (see "Warm-up and floor"); the heads live outside the model, with their own optimiser
    warm_reg, warm_frac = cfg.loss.warmup.reg, float(cfg.loss.warmup.frac)
    assert warm_reg in ("idm", "sigreg", "pixel_act"), f"loss.warmup.reg={warm_reg} must be idm, sigreg or pixel_act"
    assert 0 <= warm_frac <= 1, f"loss.warmup.frac={warm_frac} must be in [0, 1]"
    assert warm_frac == 0 or use_epi, "loss.warmup is the warm-up of the epi arms (loss.reg=epi)"
    warm_w = float(cfg.loss.warmup.weight) or {"idm": 1.0, "sigreg": 0.09, "pixel_act": 1.0}[warm_reg]
    warm_steps = round(warm_frac * cfg.max_steps)
    floor = float(cfg.loss.epi.sigreg_floor)
    assert floor == 0 or use_epi, "loss.epi.sigreg_floor is part of the epi loss (loss.reg=epi)"
    idm_head = probe_head = None
    heads = []
    with torch.random.fork_rng():  # the model's RNG stream (dropout, SIGReg's projections) stays as without them
        if warm_frac > 0 or cfg.probe:
            idm_head = InverseDynamicsHead(cfg.model.projector.output_dim, cfg.model.action_encoder.input_dim,
                                           cfg.loss.idm.hidden).to(dev).train()
            heads.append(idm_head)
        if cfg.probe:
            probe_head = torch.nn.Linear(cfg.model.projector.output_dim, data.dataset.get_dim(cfg.probe)).to(dev)
            heads.append(probe_head)
    if heads:
        head_opt = torch.optim.AdamW([q for h in heads for q in h.parameters()], lr=cfg.loss.idm.lr, fused=True)

    def idm_loss(irows, detach):
        """MSE of the head's a_t from (z_t, z_{t+1}); detach=True trains the head only (the probe)."""
        z, z_next, a_ = irows
        if detach:
            z, z_next = z.detach(), z_next.detach()
        return (idm_head(z, z_next) - a_).pow(2).mean()

    def probe_err(flat, ptgt):
        """Per-dimension MSE of the linear probe from detached z_t to the probe column, and its R^2 on this batch."""
        err = (probe_head(flat.detach()) - ptgt).pow(2).mean(0)
        return err, 1 - err.detach() / ptgt.var(0, unbiased=False).clamp_min(1e-8)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay, fused=True)
    T, warm = cfg.max_steps, max(1, int(0.01 * cfg.max_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, T - warm)))))
    H, P = cfg.history_size, cfg.num_preds

    out_dir = Path(cfg.out_dir) / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")
    print(f"[{cfg.run_name}] reg={cfg.loss.reg} epi.target={cfg.loss.epi.target} heldout={cfg.loss.epi.heldout} distractor={cfg.distractor} stale_noise={cfg.stale_noise} steps={T} train={len(train_set)} val={len(val_set)} "
          f"params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    if warm_steps:
        term = f"- {warm_w} * S_px / S0_px" if warm_reg == "pixel_act" else f"+ {warm_w} * {warm_reg}"
        print(f"[{cfg.run_name}] {warm_reg} warm-up: steps 1-{warm_steps} use pred {term}, then the {target} score",
              flush=True)
    if floor:
        print(f"[{cfg.run_name}] SIGReg floor: + {floor} * SIGReg at every epi step", flush=True)
    if heads:
        print(f"[{cfg.run_name}] probes on detached latents: idm" + (f", linear z_t -> {cfg.probe}" if cfg.probe else "")
              + f" (lr {cfg.loss.idm.lr}; not part of the model's loss)", flush=True)
    print(f"[{cfg.run_name}] workers: {[n for n, _ in data.transforms]} | on GPU: {gpu_aug} | strided_read={cfg.strided_read}", flush=True)

    def forward(batch, sig=True):
        """Prediction loss, SIGReg (None if not sig), all embeddings [B*T, D], the score's rows, the inverse-dynamics
        rows, the probe column [B*T, k] (None without a probe), the pixel_act rows (None unless pixel_act is the
        target or the warm-up; then they are also the score's rows)."""
        batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
        if gpu_aug is not None:  # rectangles, preprocessing, noise patch on the GPU (the workers ship uint8 frames)
            batch = gpu_aug(batch)
        batch["action"] = torch.nan_to_num(batch["action"], 0.0)
        with torch.autocast("cuda", torch.bfloat16):
            out = model.encode(batch)
            emb, act = out["emb"], out["act_emb"]
            pred = model.predict(emb[:, :H], act[:, :H])
        emb = emb.float()
        l_pred = (pred.float() - emb[:, P:]).pow(2).mean()
        l_sig = sigreg(emb.transpose(0, 1)) if sig else None
        flat = emb.reshape(-1, emb.size(-1))
        ptgt = batch[cfg.probe].reshape(flat.shape[0], -1).float() if cfg.probe else None
        prows = None
        if need_px:  # the frozen CNN's view of every frame, once per batch; the target carries no gradient
            pix = batch["pixels"]
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                pf = reservoir(pix.reshape(-1, *pix.shape[2:])).float().view(*pix.shape[:2], -1)
            prows = reg_rows(emb, pf, batch["action"], "pixel_act")
        rows = prows if target == "pixel_act" else reg_rows(emb, batch["pixels"], batch["action"], target)
        return l_pred, l_sig, flat, rows, idm_rows(emb, batch["action"]), ptgt, prows

    # ---- S0: epiplexity of the untrained model on four training batches (EpiJEPA's normaliser)
    model.train()
    it = iter(train_dl)
    with torch.no_grad():
        s0 = []
        for _ in range(4):
            s0.append(float(score_fn(forward(next(it))[3], heldout=False)))  # always the in-sample score  # fp32 here; the per-step score runs under bf16 autocast
    S0 = float(np.mean(s0))
    print(f"[{cfg.run_name}] S0={S0:.3f}", flush=True)
    S0_px = S0 if target == "pixel_act" else 1.0
    if px_warm:  # the warm-up's own normaliser, measured the same way
        with torch.no_grad():
            S0_px = float(np.mean([float(px_fn(forward(next(it))[6], heldout=False)) for _ in range(4)]))
        print(f"[{cfg.run_name}] S0_px={S0_px:.3f} (pixel_act warm-up)", flush=True)
    S0_boot = 1.0
    if boot:
        with torch.no_grad():
            S0_boot = float(np.mean([float(boot_fn(forward(next(it))[3], heldout=False)) for _ in range(4)]))
        print(f"[{cfg.run_name}] bootstrap: plain latent score, weight {boot}"
              + (f" decaying to 0 over {boot_steps} steps" if boot_steps else " (constant)") + f", S0_boot={S0_boot:.3f}", flush=True)
    if cfg.init_from:  # after S0, so lambda keeps its meaning
        ckpt = Path(os.environ["STABLEWM_HOME"]) / "checkpoints" / cfg.init_from
        missing, unexpected = model.load_state_dict(torch.load(ckpt, map_location=dev), strict=False)
        assert not missing and not unexpected, f"init_from={cfg.init_from}: missing {missing}, unexpected {unexpected}"
        print(f"[{cfg.run_name}] warm start from {ckpt}", flush=True)

    log, t0, step, epoch = [], time.time(), 0, 0
    # Throughput accounting over each log window (no extra sync: the CUDA events are read at log steps only).
    #   data_ms  main process blocked waiting for the next batch from the DataLoader
    #   step_ms  wall time per step (the wait included, the logging/validation/checkpoint work excluded)
    #   gpu_ms   GPU-side span from the start of forward to the end of opt.step (idle gaps inside the step included)
    win = dict(wait=0.0, wall=0.0, n=0, events=[])
    # A non-finite loss is flagged on the GPU and checked at log and checkpoint steps: testing it on the CPU every
    # step made the CPU wait for the GPU each step, so it could not queue the next step's work in the meantime.
    bad, checked = torch.zeros((), dtype=torch.bool, device=dev), 0

    def check_finite():
        nonlocal checked
        if bad.item():
            raise RuntimeError(f"non-finite loss between steps {checked + 1} and {step}")
        checked = step

    t_last = time.perf_counter()
    while step < T:
        for batch in train_dl:
            t_got = time.perf_counter()
            win["wait"] += t_got - t_last
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            log_now = (step + 1) % cfg.log_every == 0 or step == 0
            warmup = step < warm_steps  # this step is in the warm-up (never, unless loss.warmup.frac > 0)
            sig_now = log_now or not use_epi or floor > 0 or (warmup and warm_reg == "sigreg")
            l_pred, l_sig, flat, rows, irows, ptgt, prows = forward(batch, sig=sig_now)
            if warmup:  # the warm-up's term is the anti-collapse term; the score is not computed
                if warm_reg == "idm":
                    l_idm = idm_loss(irows, detach=False)
                    loss = l_pred + warm_w * l_idm
                elif warm_reg == "pixel_act":  # fp32 readout, as the latent scores
                    sp = px_fn(prows).float() / S0_px
                    loss = l_pred - warm_w * sp
                else:
                    loss = l_pred + warm_w * l_sig
                bw = 0.0
            elif use_epi:
                # the CNN reservoir runs in bf16 as in EpiWM; the latent readout stays fp32 (gradients flow through it)
                with torch.autocast("cuda", torch.bfloat16, enabled=not latent):
                    s = score_fn(rows).float() / S0
                loss = l_pred - cfg.loss.epi.weight * s
                bw = boot_weight(step)
                if bw > 0:
                    sb = boot_fn(rows).float() / S0_boot
                    loss = loss - bw * sb
                if floor:
                    loss = loss + floor * l_sig
            else:
                loss = l_pred + cfg.loss.sigreg.weight * l_sig
            total = loss  # + the probes' losses, which train their heads only (no gradient to the model)
            if idm_head is not None and not (warmup and warm_reg == "idm"):
                l_idm = idm_loss(irows, detach=True)
                total = total + l_idm
            if probe_head is not None:
                p_err, p_r2 = probe_err(flat, ptgt)
                total = total + p_err.mean()
            bad |= ~torch.isfinite(total.detach())
            opt.zero_grad(set_to_none=True)
            if heads:
                head_opt.zero_grad(set_to_none=True)
            total.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if heads:
                head_opt.step()
            if warm_steps and step == warm_steps and step < T:
                print(f"[{cfg.run_name}] step {step}: {warm_reg} warm-up over, switching to the {target} score", flush=True)
            ev1.record()
            win["events"].append((ev0, ev1)); win["n"] += 1
            win["wall"] += time.perf_counter() - t_last

            if log_now:
                check_finite()
                with torch.no_grad():
                    epi_ratio = float(s) if use_epi and not warmup else float(score_fn([r.detach() for r in rows])) / S0
                row = dict(step=step, epoch=epoch, loss=loss.item(), pred=l_pred.item(), sigreg=l_sig.item(),
                           epi_ratio=epi_ratio, erank=effective_rank(flat.detach()), grad_norm=float(gn),
                           lr=sched.get_last_lr()[0], it_s=step / (time.time() - t0))
                torch.cuda.synchronize()
                n = max(1, win["n"])
                row.update(data_ms=1e3 * win["wait"] / n, step_ms=1e3 * win["wall"] / n,
                           gpu_ms=sum(a.elapsed_time(b) for a, b in win["events"]) / n,
                           data_frac=win["wait"] / max(win["wall"], 1e-9))
                win = dict(wait=0.0, wall=0.0, n=0, events=[])
                if warm_steps:
                    row["phase"] = 1 if warmup else 2
                if px_warm:  # the pixel_act score (the warm-up's term in phase 1; a label-free arm detector after it)
                    with torch.no_grad():
                        row["px_ratio"] = float(sp) if warmup else float(px_fn([r.detach() for r in prows])) / S0_px
                if idm_head is not None:  # the idm warm-up's loss, or the detached probe
                    row["idm"] = float(l_idm.detach())
                if probe_head is not None:  # R^2 of the linear probe, before its update on this batch
                    row["probe_r2"] = float(p_r2.mean())
                if boot:  # the bootstrap term as it entered this step's loss (0 once its weight has decayed away)
                    row.update(boot=float(sb.detach()) if bw > 0 else 0.0, boot_w=bw)
                if chi is not None:  # share of the centred features' variance chi(z_t) explained (the policy's part)
                    with torch.no_grad():
                        st = {}
                        state_centred(lat_res, chi, rows[0].detach(), rows[1].detach(), lam=chi_lam, stats=st)
                        row["chi_r2"] = st["chi_r2"]
                if heldout:  # the in-sample score of the same batch: epi_in - epi_ratio is the credit given to noise
                    with torch.no_grad():
                        row["epi_in"] = float(score_fn([r.detach() for r in rows], heldout=False)) / S0
                log.append(row)
                print(f"[{cfg.run_name}] " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

            if step % cfg.ckpt_every == 0 or step == T:
                check_finite()
                model.eval()
                with torch.no_grad():  # 20 validation batches
                    vals, val_it = [], iter(val_dl)
                    for i, vb in enumerate(val_it):
                        vp, vs, vflat, vrows, virows, vptgt, _ = forward(vb)
                        vals.append((float(vp), float(vs), float(score_fn(vrows)) / S0, effective_rank(vflat))
                                    + ((float(idm_loss(virows, detach=True)),) if idm_head is not None else ())
                                    + ((float(probe_err(vflat, vptgt)[1].mean()),) if probe_head is not None else ()))
                        if i == 19:
                            break
                    del val_it  # shuts its workers down
                v = np.mean(vals, 0)
                val = dict(step=step, val_pred=v[0], val_sigreg=v[1], val_epi_ratio=v[2], val_erank=v[3])
                if idm_head is not None:
                    val["val_idm"] = v[4]
                if probe_head is not None:
                    val["val_probe_r2"] = v[-1]
                print(f"[{cfg.run_name}] VAL " + " ".join(f"{k}={x:.4g}" if isinstance(x, float) else f"{k}={x}" for k, x in val.items()), flush=True)
                log.append(val)
                save_pretrained(model, run_name=cfg.run_name, config=cfg.model, filename=f"weights_step{step}.pt")
                json.dump(dict(S0=S0, S0_boot=S0_boot, S0_px=S0_px, warm_steps=warm_steps, log=log), open(out_dir / "train_log.json", "w"))
                model.train()
            t_last = time.perf_counter()  # logging, validation and checkpointing are not counted as the next step's wait
            if step >= T:
                break
        epoch += 1
    print(f"[{cfg.run_name}] done in {(time.time() - t0) / 3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
