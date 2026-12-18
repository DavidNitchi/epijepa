import os

os.environ.setdefault("MUJOCO_GL", "egl")  # [EpiWM addition] egl unless the caller chose another backend (e.g. osmesa)

import json
import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm

from distractor import EdgeRects, EpisodeWood, NoisePatch, is_rect, is_wood, rect_env  # [EpiWM addition]
from eval_starts import chunk as chunk_rows, displacement, sample_starts  # [EpiWM addition]


class CheckedWorld(swm.World):
    """[EpiWM addition] swm.World that, before a dataset-driven evaluation starts stepping, renders every simulator
    at the state it was just reset to and compares the frame with the dataset frame of that state.

    The planner's first observation and its goal image come from the dataset; every later observation is rendered
    by the simulator. If the two disagree (a state column that does not restore the scene, another camera or
    resolution, a library version that draws things differently), success drops for a reason that has nothing to
    do with the model. `render_tol` is the largest tolerated mean absolute difference per frame, on the 0-255
    scale (identical states differ by well under 1: GPU and software rasterisers disagree on edges); None = off.
    """

    render_tol = None

    def match_dataset_rendering(self):
        """Reacher only. LeWM's Reacher frames show DeepMind Control's floor as four alternating quadrants: the
        2 x 2 checker texture laid once over the 0.6 m arena. The same model under the MuJoCo this repo pins (3.14)
        renders that floor in ONE colour, because the floor material's `texuniform` flag is now honoured for
        planes, so half of every simulator frame would differ from every frame the model was trained on by about
        27 grey levels (mean difference 20 against under 3 once fixed). Clearing the flag on the compiled model
        restores the dataset's look; the render check below measures what is left."""
        import mujoco
        for env in self.envs.envs:
            physics = getattr(getattr(env.unwrapped, "env", None), "physics", None)
            if physics is None or "Reacher" not in type(env.unwrapped).__name__:
                continue
            grid = mujoco.mj_name2id(physics.model.ptr, mujoco.mjtObj.mjOBJ_MATERIAL, "grid")
            if grid >= 0:
                physics.model.mat_texuniform[grid] = 0

    def _run(self, *args, **kwargs):
        self.match_dataset_rendering()
        if self.render_tol is not None:
            diff = []
            for i, env in enumerate(self.envs.envs):
                frame, stored = np.asarray(env.unwrapped.render()), np.asarray(self.infos["pixels"][i, -1])
                assert frame.shape == stored.shape, f"render check: simulator frame {frame.shape} vs dataset frame {stored.shape}"
                diff.append(np.abs(frame.astype(np.int16) - stored.astype(np.int16)).mean())
            print(f"render check: simulator vs dataset start frame, mean abs difference {np.mean(diff):.2f} "
                  f"(max {np.max(diff):.2f} over {len(diff)} episodes, tolerance {self.render_tol})", flush=True)
            if np.max(diff) > self.render_tol:
                raise RuntimeError("render check failed: the simulator does not reproduce the dataset's frames at the "
                                   "start states, so its observations would not match the goal images (see CheckedWorld)")
        return super()._run(*args, **kwargs)


class PlannerView:
    """[EpiWM addition] Mixin for the distractor policies: keeps the observation and goal frames the planner is GIVEN
    (after the distractor is drawn) for the first `dump` environments, written by `write_view` as
    planner_view_env_<i>.mp4 (observation above, goal below, one frame per call), next to the library's env_<i>.mp4.
    The library's videos are recorded from World.infos, the simulator's own frames, which the distractor policies
    never modify (they draw on a copy): those videos never show the wood or the rectangles, these do."""

    dump = 0

    def _keep(self, info_dict):
        if not self.dump:
            return
        if not hasattr(self, "_frames"):
            self._frames = [[] for _ in range(self.dump)]
        pix, goal = np.asarray(info_dict["pixels"]), np.asarray(info_dict["goal"])
        for i in range(min(self.dump, len(pix))):
            p, g = pix[i], goal[i]
            while p.ndim > 3:   # history axis: the latest frame
                p = p[-1]
            while g.ndim > 3:
                g = g[-1]
            if p.shape[-1] != 3:  # channels first
                p, g = np.moveaxis(p, 0, -1), np.moveaxis(g, 0, -1)
            self._frames[i].append(np.ascontiguousarray(np.concatenate([p, g], 0).astype(np.uint8)))

    def write_view(self, out_dir, tag=""):
        import imageio
        for i, frames in enumerate(getattr(self, "_frames", [])):
            if not frames:
                continue
            path = Path(out_dir) / f"planner_view{tag}_env_{i}.mp4"
            with imageio.get_writer(path, fps=15, codec="libx264") as w:
                for f in frames:
                    w.append_data(f)
            print(f"planner view ({len(frames)} frames) saved to {path}", flush=True)


class WoodPolicy(PlannerView, swm.policy.WorldModelPolicy):
    """[EpiWM addition] Planner whose observations and goal image get the static wood background (+distractor=wood*),
    on the raw frames and with one crop per dataset episode, as train.py applies it (distractor.EpisodeWood)."""

    def __init__(self, *args, wood=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.wood = wood

    def _prepare_info(self, info_dict):
        ids = info_dict.get("goal_ep_idx", info_dict.get("goal_episode_idx"))  # the goal row's episode, set by World.evaluate
        assert ids is not None, "the wood background needs the dataset's ep_idx / episode_idx column"
        ids = np.asarray(ids).reshape(len(ids), -1)[:, 0]
        info_dict = dict(info_dict)
        for k in ("pixels", "goal"):
            info_dict[k] = self.wood(np.asarray(info_dict[k]), ids)
        self._keep(info_dict)
        return super()._prepare_info(info_dict)


class RectPolicy(PlannerView, swm.policy.WorldModelPolicy):
    """[EpiWM addition] Planner whose observations and goal image get CF-JEPA's sliding rectangles (+distractor=rect<N>),
    on the raw frames, as train.py applies them (distractor.EdgeRects): one set of rectangles per dataset episode,
    each frame showing them where they are at its own step. The observation is `start + k` after k environment
    steps (get_action is called once per step); the goal image is the dataset frame `goal_offset` steps after the
    start, so its rectangles have moved on from where the first observation shows them."""

    def __init__(self, *args, rects=None, goal_offset=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.rects, self.goal_offset, self._key, self._t = rects, int(goal_offset), None, 0

    def _prepare_info(self, info_dict):
        first = lambda k: np.asarray(info_dict[k]).reshape(len(info_dict[k]), -1)[:, 0]  # constant over the history axis
        ep_key = "goal_ep_idx" if "goal_ep_idx" in info_dict else "goal_episode_idx"
        assert ep_key in info_dict and "goal_step_idx" in info_dict, "the rectangles need the dataset's episode and step_idx columns"
        ep, goal_step = first(ep_key), first("goal_step_idx")
        key = (ep.tobytes(), goal_step.tobytes())
        if key != self._key:  # a new set of starts: the clock restarts
            self._key, self._t = key, 0
        info_dict = dict(info_dict)
        pix, goal = np.asarray(info_dict["pixels"]), np.asarray(info_dict["goal"])
        assert pix.ndim == 5 and pix.shape[1] == 1, f"distractor=rect* expects one observation frame per step, got {pix.shape}"
        now = goal_step - self.goal_offset + self._t
        info_dict["pixels"] = np.stack([self.rects(pix[i], ep[i], now[i]) for i in range(len(pix))])
        info_dict["goal"] = np.stack([self.rects(goal[i], ep[i], goal_step[i]) for i in range(len(goal))])
        self._t += 1
        self._keep(info_dict)
        return super()._prepare_info(info_dict)


def img_transform(cfg):
    steps = [
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=cfg.eval.img_size),
    ]
    # [EpiWM addition] optional +distractor=<spec>: the same per-frame noise as train.py's distractor=<spec> (28 =
    # corner patch, s12 = 12 scattered cells), drawn independently for every observation and goal image.
    if cfg.get("distractor") and not is_wood(cfg.distractor) and not is_rect(cfg.distractor):  # those two are applied by WoodPolicy / RectPolicy
        steps.append(NoisePatch(cfg.distractor))
    transform = transforms.Compose(steps)
    return transform


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )
    return dataset

@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    """Run evaluation of dinowm vs random policy."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"
    if cfg.get("distractor"):  # [EpiWM addition] make the patch draws repeatable (the planner has its own generator)
        torch.manual_seed(cfg.seed)

    # create world environment
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    # [EpiWM addition] optional +eval_chunk="i/n": sample the SAME num_eval starts as usual but evaluate only chunk i
    # of n (fewer parallel envs -> less host RAM; Cube at num_eval>=200 needs it). Pooling the n chunks reproduces
    # the full eval's start set exactly.
    chunk = cfg.get("eval_chunk")
    if chunk:
        ci, cn = (int(x) for x in str(chunk).split("/"))
        cfg.world.num_envs = len(np.array_split(np.arange(cfg.eval.num_eval), cn)[ci])
    world = CheckedWorld(**cfg.world, image_shape=(224, 224))
    world.render_tol = cfg.eval.get("render_check")  # [EpiWM addition] None unless the config sets it

    # create the transform
    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != "action":
            process[f"goal_{col}"] = process[col]

    # -- run evaluation
    policy = cfg.get("policy", "random")

    if policy != "random":
        model = swm.wm.utils.load_pretrained(cfg.policy)
        model = model.to("cuda")
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        config = swm.PlanConfig(**cfg.plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        if is_wood(cfg.get("distractor", 0)):  # [EpiWM addition]
            policy = WoodPolicy(solver=solver, config=config, process=process, transform=transform,
                                wood=EpisodeWood(cfg.distractor, seed=cfg.seed))
        elif is_rect(cfg.get("distractor", 0)):  # [EpiWM addition]
            policy = RectPolicy(solver=solver, config=config, process=process, transform=transform,
                                rects=EdgeRects(cfg.distractor, seed=cfg.seed, env=rect_env(cfg.world.env_name)),
                                goal_offset=cfg.eval.goal_offset_steps)
        else:
            policy = swm.policy.WorldModelPolicy(
                solver=solver, config=config, process=process, transform=transform
            )

    else:
        policy = swm.policy.RandomPolicy()

    results_path = (
        Path(swm.data.utils.get_cache_dir(), cfg.policy).parent
        if cfg.policy != "random"
        else Path(swm.data.utils.get_cache_dir(), "random")  # [EpiWM addition] was the code directory (videos included)
    )

    # sample the episodes and the starting indices: rows whose goal (goal_offset_steps later) stays in the episode,
    # drawn with seed cfg.seed and sorted. [EpiWM addition] The sampler lives in eval_starts.py (same arithmetic) so
    # the analysis scripts can rebuild a start set offline from the dataset columns.
    # Optional eval.nontrivial=true: drop the starts whose goal is already met. With the goal only 25 steps ahead,
    # in many windows no object moves (the arm is on its way), the simulator's success test passes at step 0 and
    # even a random policy "succeeds": about half the time on Cube and Scene. eval.goal_predicates restates that
    # test on dataset columns: a start is trivial when every listed column changes by at most `tol` (Euclidean
    # norm) between the start row and the goal row.
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    predicates = None
    if cfg.eval.get("nontrivial"):
        predicates = [(dataset.get_col_data(p.key), p.tol) for p in cfg.eval.goal_predicates]
    random_episode_indices = sample_starts(
        dataset.get_col_data(col_name), dataset.get_col_data("step_idx"), cfg.eval.num_eval, cfg.seed,
        cfg.eval.goal_offset_steps, predicates, verbose=True,
    )
    if chunk:  # [EpiWM addition]
        random_episode_indices = chunk_rows(random_episode_indices, ci, cn)

    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < (cfg.world.num_envs if chunk else cfg.eval.num_eval):  # [EpiWM addition: chunk-aware]
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    # [EpiWM addition] with a wood / rectangle distractor, save what the planner is shown for the first few starts
    # (+dump_inputs=<n>, default 4; 0 = off): the library's env_<i>.mp4 shows the clean simulator frames
    if isinstance(policy, PlannerView):
        policy.dump = int(cfg.get("dump_inputs", 4) or 0)
    world.set_policy(policy)

    results_path.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video=results_path,
    )
    end_time = time.time()
    if isinstance(policy, PlannerView):  # [EpiWM addition]
        policy.write_view(results_path, f"_c{ci}" if chunk else "")
    
    print(metrics)

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")  # separate from previous runs

        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")

        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")

    # [EpiWM addition] one line per start next to the results file (<results>.starts.jsonl): which start, whether it
    # succeeded, and how far each eval.goal_predicates column (and the effector) moves between the start and the
    # goal row, so success can be split afterwards by what the goal asked for (analysis/cube_probe.py).
    rows = np.asarray(random_episode_indices)
    off = cfg.eval.goal_offset_steps
    keys = [p.key for p in cfg.eval.get("goal_predicates") or []]
    keys += [k for k in ("proprio_effector_pos",) if k in dataset.column_names and k not in keys]
    moved = {k: displacement(dataset.get_col_data(k), off)[rows] for k in keys}
    call = dict(policy=str(cfg.policy), seed=int(cfg.seed), num_eval=int(cfg.eval.num_eval),
                nontrivial=bool(cfg.eval.get("nontrivial")), eval_chunk=str(chunk or ""),
                distractor=str(cfg.get("distractor") or ""), goal_offset=int(off), time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    successes = np.asarray(metrics["episode_successes"]).reshape(-1)
    assert len(successes) == len(rows), f"{len(successes)} successes for {len(rows)} starts"
    with results_path.with_suffix(".starts.jsonl").open("a") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps(dict(call, row=int(r), ep=int(np.asarray(eval_episodes).reshape(-1)[i]),
                                    step=int(np.asarray(eval_start_idx).reshape(-1)[i]), success=bool(successes[i]),
                                    **{f"moved_{k}": float(v[i]) for k, v in moved.items()})) + "\n")


if __name__ == "__main__":
    run()
