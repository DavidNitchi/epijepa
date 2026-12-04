"""Collect the OGBench Scene dataset with stable-worldmodel's scripted expert, in the layout of LeWM's released files.

LeWM ships datasets for TwoRoom, Push-T, Cube and Reacher only. Scene (`swm/OGBScene-v0`: one cube, a drawer, a
window and two buttons that lock them) is the multi-object step up from Cube, and the public Scene files in this
format were recorded with the library's default options, under which the cube starts in the same place in every
episode and is rarely moved. This script records play data with the library's own environment and expert
(`stable_worldmodel.envs.ogbench.ExpertPolicy`, which wraps OGBench's Markov oracles): the oracle solves one randomly
drawn sub-task after another (move the cube, press a button, open/close the drawer or the window) until the
episode ends. train.py (`data=scene`) and eval.py (`--config-name=scene.yaml`) read the result exactly like
`ogbench/cube_single_expert.h5`.

Usage (scripts/collect_scene_rorqual.sh runs these as cluster jobs):
  python collect.py scene --episodes 10000                      # one process -> $STABLEWM_HOME/datasets/ogbench/scene_play.h5
  python collect.py scene --episodes 10000 --shard 3/10         # shard 3 of 10 -> scene_play.shard3of10.h5
  python collect.py merge scene --shards 10                     # concatenate the shards into scene_play.h5
  python collect.py scene --episodes 20 --out /tmp/x.h5         # anything can be redirected with --out

What is written (one HDF5 dataset per column, rows = steps, episodes back to back; names as in LeWM's Cube file):
  pixels            uint8 [N, 224, 224, 3], one zstd-compressed chunk per frame (the library's HDF5Writer stores raw
                    frames: 300 GB for 10k episodes instead of about 120 GB)
  action            float32 [N, 5]: the action taken FROM this row's state; NaN on the last row of an episode
                    (train.py zero-fills it, as with the released files)
  observation, qpos, qvel, button_states, proprio_*, privileged_*
                    the environment's info dict. '/' in a key becomes '_' (privileged/block_0_pos ->
                    privileged_block_0_pos), the naming of the released Cube file that config/eval/cube.yaml uses
  variation.<name>  the factors of variation in force (cube start/goal, arm start)
  ep_idx, step_idx  episode number and 0-based step within it;  ep_len, ep_offset  per-episode index
Rows are the states AFTER each step: the library's collector (0.1.1) does not record the reset frame, so an episode
of `--steps` environment steps has `--steps` rows (LeWM's Cube file has 201: it includes the reset frame).

Differences from the library's scripts/data/collect_scene.py, each needed for a usable dataset:
  * Scene resamples nothing unless asked: with `options=None` every episode starts with the cube and the arm at
    the same place. `SCENE_VARS` below are passed explicitly; they are what OGBench's Scene randomises at reset.
  * The library keeps one cube goal per episode, so a second "move the cube" sub-task is a no-op. OGBench draws a
    new goal for every sub-task; `resample_cube_goal` restores that.
  * OGBench's health check (data_gen_scripts/generate_manipspace.py) is applied: an episode in which the cube
    leaves the visible workspace without being in the drawer is discarded and replaced.
Collection is not bit-reproducible: the library seeds its variation space from the clock at every reset.
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import sys
import time
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

HERE = Path(__file__).resolve().parent

SCENE_VARS = ["cube.start_position", "cube.start_yaw", "cube.goal_position", "cube.goal_yaw", "agent.ee_start_position"]
PRESETS = {
    "scene": dict(env="swm/OGBScene-v0", variation=SCENE_VARS, out="ogbench/scene_play.h5",
                  kwargs=dict(multiview=False, width=224, height=224, visualize_info=False, terminate_at_goal=False,
                              mode="data_collection")),
}
DROP = ("render_time", "prev_qpos", "prev_qvel", "prev_button_states", "time", "id", "reward", "terminated", "truncated")


def scene_healthy(ep):
    """OGBench's check (data_gen_scripts/generate_manipspace.py): the cube must stay visible unless it is in the drawer."""
    xyz = np.asarray(ep["privileged/block_0_pos"])
    too_right = (xyz[:, 1] >= 0.29).any()
    too_left = ((xyz[:, 1] <= -0.3) & ((xyz[:, 2] < 0.06) | (xyz[:, 2] > 0.08))).any()
    return not (too_right or too_left)


class Writer:
    """HDF5 writer for `World.collect(writer=...)`: LeWM's layout, compressed frames, optional episode filter.

    `World.collect` enters and exits the writer once per call and this script calls it several times (to replace
    discarded episodes), so the file is opened in __init__ and closed by close(); enter/exit are no-ops.
    """

    def __init__(self, path, target, healthy=None):
        self.path, self.target, self.healthy = Path(path), target, healthy
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = h5py.File(self.path, "w", libver="latest")
        self.f.attrs["complete"] = False
        self.rows, self.episodes, self.discarded, self.t0 = 0, 0, 0, time.time()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def write_episodes(self, episodes):
        for ep in episodes:
            if self.episodes >= self.target:
                continue  # the collector finishes its current round; extra episodes are dropped
            if self.healthy is not None and not self.healthy(ep):
                self.discarded += 1
                continue
            self._write(ep)

    def _write(self, ep):
        n = len(ep["pixels"])
        cols = {}
        for k, v in ep.items():
            if k in DROP:
                continue
            a = np.asarray(v)
            if a.dtype.kind in "OUS" or len(a) != n:
                continue  # strings (env_name, privileged/target_task) are not needed downstream
            cols[k.replace("/", "_")] = a
        act = cols["action"].astype(np.float32)
        act[-1] = np.nan  # the collector rotates the first action to the end; that slot has no successor state
        cols["action"] = act
        cols["step_idx"] = np.arange(n, dtype=np.int64)
        cols["ep_idx"] = np.full(n, self.episodes, dtype=np.int64)
        if not self.rows:
            for k, a in cols.items():
                kw = dict(shape=(0, *a.shape[1:]), maxshape=(None, *a.shape[1:]), dtype=a.dtype)
                if k == "pixels":  # one frame per chunk: the dataloader reads single frames at random
                    kw.update(chunks=(1, *a.shape[1:]), **hdf5plugin.Zstd(clevel=3))
                else:
                    kw.update(chunks=(min(4096, max(1, 2**20 // max(1, a[0].nbytes))), *a.shape[1:]))
                self.f.create_dataset(k, **kw)
            self.f.create_dataset("ep_len", shape=(0,), maxshape=(None,), dtype=np.int32)
            self.f.create_dataset("ep_offset", shape=(0,), maxshape=(None,), dtype=np.int64)
        elif set(cols) != set(self.f.keys()) - {"ep_len", "ep_offset"}:
            raise RuntimeError(f"episode columns changed: {sorted(set(cols) ^ (set(self.f.keys()) - {'ep_len', 'ep_offset'}))}")
        for k, a in cols.items():
            d = self.f[k]
            d.resize(self.rows + n, axis=0)
            d[self.rows:] = a
        for k, val in (("ep_len", n), ("ep_offset", self.rows)):
            d = self.f[k]
            d.resize(self.episodes + 1, axis=0)
            d[self.episodes] = val
        self.rows += n
        self.episodes += 1
        if self.episodes % 50 == 0 or self.episodes == self.target:
            dt = time.time() - self.t0
            print(f"[collect] {self.episodes}/{self.target} episodes, {self.rows} rows, {self.discarded} discarded, "
                  f"{self.rows / dt:.1f} rows/s, {self.path.stat().st_size / 1e9:.2f} GB", flush=True)
            self.f.flush()

    def close(self, complete):
        self.f.attrs["complete"] = bool(complete)
        self.f.close()


def resample_cube_goal(world):
    """Draw a new cube goal for every sub-task, as OGBench's generator does. The library reads the goal from
    its variation space, which it only resamples at reset, and the expert calls `set_new_target` on the
    unwrapped simulator, so the hook has to sit on that method."""
    for env in world.envs.envs:
        u = env.unwrapped

        def new_target(*a, _u=u, _orig=u.set_new_target, **k):
            _u.variation_space["cube"]["goal_position"].sample()
            _u.variation_space["cube"]["goal_yaw"].sample()
            return _orig(*a, **k)

        u.set_new_target = new_target


def collect(args):
    import stable_worldmodel as swm
    from stable_worldmodel.envs.ogbench import ExpertPolicy

    preset = PRESETS[args.preset]
    out = resolve_out(args)
    shard, nshard = (int(x) for x in args.shard.split("/")) if args.shard else (0, 1)
    assert 0 <= shard < nshard, f"--shard {args.shard}: use i/n with 0 <= i < n"
    target = len(np.array_split(np.arange(args.episodes), nshard)[shard])
    if nshard > 1:
        out = out.with_name(f"{out.stem}.shard{shard}of{nshard}.h5")
    if out.exists():
        with h5py.File(out, "r") as f:
            done = bool(f.attrs.get("complete", False)) and len(f["ep_len"]) == target
        if done and not args.overwrite:
            print(f"[collect] {out} is complete ({target} episodes); nothing to do (--overwrite to redo)")
            return
        print(f"[collect] replacing {'the' if done else 'an incomplete'} {out}")
    seed = args.seed * 1000 + shard
    print(f"[collect] preset={args.preset} env={preset['env']} episodes={target} steps={args.steps} num_envs={args.num_envs} "
          f"seed={seed} MUJOCO_GL={os.environ.get('MUJOCO_GL')} -> {out}", flush=True)

    world = swm.World(preset["env"], num_envs=args.num_envs, image_shape=(224, 224), max_episode_steps=args.steps,
                      **preset["kwargs"])
    resample_cube_goal(world)
    world.set_policy(ExpertPolicy(seed=seed))
    writer = Writer(out, target, scene_healthy)
    try:
        rounds = 0
        while writer.episodes < target:  # more than one round only to replace discarded episodes
            world.collect(writer=writer, episodes=target - writer.episodes, seed=seed * 100003 + rounds * 7919,
                          options={"variation": list(preset["variation"])}, progress=False)
            rounds += 1
        writer.close(complete=True)
    except BaseException:
        writer.close(complete=False)
        raise
    world.close()
    print(f"[collect] done: {writer.episodes} episodes, {writer.rows} rows, {writer.discarded} discarded, "
          f"{(time.time() - writer.t0) / 3600:.2f} h -> {out}", flush=True)


def merge(args):
    """Concatenate <out>.shard{i}of{n}.h5, i = 0..n-1, into <out>. Frames are copied as compressed chunks."""
    out = resolve_out(args)
    n = args.shards
    parts = [out.with_name(f"{out.stem}.shard{i}of{n}.h5") for i in range(n)]
    for p in parts:
        with h5py.File(p, "r") as f:
            assert f.attrs.get("complete", False), f"{p} is not complete: collect it again before merging"
    tmp = out.with_name(out.name + ".part")
    rows = eps = 0
    with h5py.File(tmp, "w", libver="latest") as dst:
        for p in parts:
            with h5py.File(p, "r") as src:
                m, e = src["pixels"].shape[0], src["ep_len"].shape[0]
                for k, s in src.items():
                    if k not in dst:
                        dst.create_dataset(k, shape=(0, *s.shape[1:]), maxshape=(None, *s.shape[1:]), dtype=s.dtype,
                                           chunks=s.chunks, **({} if k != "pixels" else hdf5plugin.Zstd(clevel=3)))
                    d = dst[k]
                    if k in ("ep_len", "ep_offset"):
                        d.resize(eps + e, axis=0)
                        d[eps:] = s[:] + (rows if k == "ep_offset" else 0)
                    elif k == "pixels":
                        d.resize(rows + m, axis=0)
                        for i in range(m):  # raw chunk copy: no decompression
                            mask, raw = s.id.read_direct_chunk((i, 0, 0, 0))
                            d.id.write_direct_chunk((rows + i, 0, 0, 0), raw, mask)
                    else:
                        d.resize(rows + m, axis=0)
                        d[rows:] = s[:] + (eps if k == "ep_idx" else 0)
                rows, eps = rows + m, eps + e
                print(f"[merge] {p.name}: {e} episodes, {m} rows", flush=True)
        dst.attrs["complete"] = True
    os.replace(tmp, out)
    print(f"[merge] wrote {out}: {eps} episodes, {rows} rows, {out.stat().st_size / 1e9:.1f} GB")
    print(f"[merge] the shards can now be deleted: rm {out.with_name(out.stem)}.shard*of{n}.h5")


def resolve_out(args):
    if args.out:
        return Path(args.out)
    home = os.environ.get("STABLEWM_HOME")
    assert home, "set STABLEWM_HOME (datasets go to $STABLEWM_HOME/datasets/...) or pass --out"
    return Path(home) / "datasets" / PRESETS[args.preset]["out"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("preset", choices=[*PRESETS, "merge"])
    ap.add_argument("merge_preset", nargs="?", choices=list(PRESETS), help="with `merge`: which dataset")
    ap.add_argument("--episodes", type=int, default=10000, help="episodes in the whole dataset (all shards together)")
    ap.add_argument("--steps", type=int, default=200, help="environment steps per episode (as LeWM's Cube data)")
    ap.add_argument("--num-envs", type=int, default=10, help="environments stepped in turn by this process")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default=None, help="i/n: collect shard i of n into <out>.shard<i>of<n>.h5")
    ap.add_argument("--shards", type=int, default=None, help="with `merge`: number of shards")
    ap.add_argument("--out", default=None, help="output .h5 (default $STABLEWM_HOME/datasets/<preset file>)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.preset == "merge":
        assert args.merge_preset and args.shards, "usage: collect.py merge <preset> --shards N"
        args.preset = args.merge_preset
        merge(args)
    else:
        collect(args)


if __name__ == "__main__":
    main()
