#!/usr/bin/env python3
"""Planning-success table across regularisers (frame / latent / sigreg ...) and environments, from the logs.

Sources, merged and de-duplicated (every evaluation prints a RESULT line in its log and appends a row to the TSV):
  * `RESULT run=<run> checkpoint=step<N> n=<n> success=<x>% [distractor=<d>] [starts=nontrivial]` lines in any SLURM log
    (training logs outs/epiwm-*.out, stand-alone evaluation logs outs/epiwm-eval-*.out, or logs kept elsewhere,
    e.g. the timed-out tasks epiwm-tworoom-28279126_{0,1}.out: pass them as extra arguments)
  * outs/<env>_success.tsv  (run, checkpoint, n, success, date, [distractor=<d>], [starts=nontrivial])
For each (run, n) the latest checkpoint wins (then the last record read). Rows are methods, columns are
conditions (environment + training noise), each cell is the mean +- std over seeds, with the seed count.
Evaluations on non-trivial starts (starts=nontrivial: only starts whose goal is not already met, see
scripts/eval_epiwm_rorqual.sh) are a condition of their own, "<condition> [nontrivial]", never pooled with the
standard sets. The random-policy floor (run <prefix>_random) appears as the method "random policy".

Run from the repo root (stdlib only, any python >= 3.8):
  python3 scripts/results_table.py                                   # everything found, n=50 and n=200
  python3 scripts/results_table.py --list                            # one line per run: what was parsed
  python3 scripts/results_table.py --envs tworoom tworoom_noises12 cube --arms frame latent sigreg
  python3 scripts/results_table.py --envs tworoom cube --n 200 --format latex -o outs/table.tex
  python3 scripts/results_table.py outs/*.out path/to/epiwm-tworoom-28279126_*.out   # explicit logs

Run names (scripts/train_epiwm_rorqual.sh): <prefix>_<arm>_s<seed>[_w<lambda>][_ho][_noise<d>][_stale<p>][_idm<f>[w<w>]][_sigwarm<f>[w<w>]][_pxwarm<f>[w<w>]][_sigfloor<w>][_<tag>]
  prefix tw -> tworoom, cube -> cube, pusht -> pusht, scene -> scene, reacher -> reacher; lambda defaults to 0.03 for the epi arms
  (sigreg has none). <d> is the distractor spec: 28, s12 (per-frame noise), wood, woodcube (static background),
  rect2, rect<N> (CF-JEPA's sliding rectangles).
  _stale<p> marks the stale-noise training augmentation (train.py stale_noise=<p>); it is part of the method
  ("latent λ=0.1 +stale0.5"), not of the condition, because the evaluation is the same with and without it.
  Runs with an extra _<tag> (e.g. _smoke) are dropped unless --keep-tagged.
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

ENV_OF_PREFIX = {"tw": "tworoom", "cube": "cube", "pusht": "pusht", "scene": "scene", "reacher": "reacher"}
FINAL_STEPS = {"tworoom": 30000, "cube": 60000, "pusht": 60000, "scene": 60000, "reacher": 60000}
ARMS = ("latent_delta", "latent_skip", "latent_act_cond", "latent_act", "latent_inv", "latent", "pixel_act", "frame", "next", "sigreg")  # longer names before latent for the regex
DEFAULT_LAMBDA = "0.03"

RUN_RE = re.compile(
    r"^(?P<prefix>tw|cube|pusht|scene|reacher)_(?P<arm>" + "|".join(ARMS) + r")_s(?P<seed>\d+)"
    r"(?:_w(?P<lam>[0-9.eE+-]+?))?(?P<ho>_ho)?(?:_noise(?P<noise>[A-Za-z0-9]+))?(?:_stale(?P<stale>[0-9.]+(?:c[0-9.]+)?))?"
    r"(?:_idm(?P<idm>[0-9.]+(?:w[0-9.eE+-]+)?))?(?:_sigwarm(?P<sigwarm>[0-9.]+(?:w[0-9.eE+-]+)?))?"
    r"(?:_pxwarm(?P<pxwarm>[0-9.]+(?:w[0-9.eE+-]+)?))?(?:_sigfloor(?P<sigfloor>[0-9.eE+-]+?))?"
    r"(?:_(?P<tag>.+))?$"
)
RESULT_RE = re.compile(
    r"RESULT run=(?P<run>\S+) checkpoint=(?P<ckpt>\S+) n=(?P<n>\d+) success=(?P<succ>[0-9.]+)%"
    r"(?:[ \t]+distractor=(?P<dist>\S+))?(?:[ \t]+starts=(?P<starts>\S+))?"
)
RANDOM_RE = re.compile(r"^(?P<prefix>tw|cube|pusht|scene|reacher)_random$")  # the random-policy floor


def ckpt_step(label: str) -> int:
    m = re.search(r"step(\d+)", label)
    return int(m.group(1)) if m else -1


def read_records(paths: list[str]) -> tuple[list[dict], list[str]]:
    """All evaluation records, in reading order (TSVs first, then logs, each sorted by name)."""
    recs, read = [], []
    tsvs = sorted(p for p in paths if p.endswith(".tsv"))
    logs = sorted(p for p in paths if not p.endswith(".tsv"))
    for p in tsvs:
        try:
            lines = Path(p).read_text(errors="replace").splitlines()
        except OSError as e:
            print(f"warning: cannot read {p}: {e}", file=sys.stderr)
            continue
        read.append(p)
        for line in lines:
            f = line.split("\t")
            if len(f) < 4 or not f[2].isdigit():
                continue
            notes = dict(x.split("=", 1) for x in f[5:] if "=" in x)
            recs.append(dict(run=f[0], ckpt=f[1], n=int(f[2]), succ=float(f[3]), dist=notes.get("distractor"),
                             starts=notes.get("starts"), src=p))
    for p in logs:
        try:
            text = Path(p).read_text(errors="replace")
        except OSError as e:
            print(f"warning: cannot read {p}: {e}", file=sys.stderr)
            continue
        read.append(p)
        for m in RESULT_RE.finditer(text):
            recs.append(dict(run=m["run"], ckpt=m["ckpt"], n=int(m["n"]), succ=float(m["succ"]),
                             dist=m["dist"], starts=m["starts"], src=p))
    return recs, read


def describe(run: str, eval_dist: str | None, starts: str | None = None) -> dict | None:
    hard = " [nontrivial]" if starts == "nontrivial" else ""
    m = RANDOM_RE.match(run)
    if m:  # no checkpoint, no seed, no training condition: its column is the evaluation's
        env = ENV_OF_PREFIX[m["prefix"]]
        cond = env + (f"_noise{eval_dist}" if eval_dist else "") + hard
        return dict(env=env, cond=cond, arm="random", lam=None, ho=False, seed=0, tag=None, method="random policy")
    m = RUN_RE.match(run)
    if not m:
        return None
    env = ENV_OF_PREFIX[m["prefix"]]
    arm = m["arm"]
    lam = None if arm == "sigreg" else (m["lam"] or DEFAULT_LAMBDA)
    ho = bool(m["ho"]) and arm != "sigreg"
    cond = env + (f"_noise{m['noise']}" if m["noise"] else "")
    if eval_dist and eval_dist != m["noise"]:  # e.g. trained clean, evaluated with noise
        cond += f" (eval noise{eval_dist})"
    cond += hard
    method = arm if lam is None else f"{arm} λ={lam}" + (" held-out" if ho else "")
    if m["stale"]:
        method += f" +stale{m['stale']}"
    if m["idm"]:  # inverse-dynamics warm-up (train.py loss.idm): part of the method, like stale noise
        method += f" +idm{m['idm']}"
    if m["sigwarm"]:  # SIGReg warm-up (train.py loss.warmup.reg=sigreg)
        method += f" +sigwarm{m['sigwarm']}"
    if m["pxwarm"]:  # pixel_act warm-up (train.py loss.warmup.reg=pixel_act)
        method += f" +pxwarm{m['pxwarm']}"
    if m["sigfloor"]:  # constant SIGReg floor (train.py loss.epi.sigreg_floor)
        method += f" +sigfloor{m['sigfloor']}"
    return dict(env=env, cond=cond, arm=arm, lam=lam, ho=ho, seed=int(m["seed"]), tag=m["tag"], method=method)


def mean_std(xs: list[float]) -> tuple[float, float]:
    mu = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else 0.0
    return mu, sd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="logs / TSVs (default: outs/*.out outs/*_success.tsv)")
    ap.add_argument("--extra", nargs="*", default=[], help="logs to read in addition to the defaults")
    ap.add_argument("--envs", nargs="*", help="conditions to keep, e.g. tworoom tworoom_noises12 cube (default: all)")
    ap.add_argument("--arms", nargs="*", help="arms to keep: frame latent latent_delta latent_skip latent_act latent_act_cond latent_inv pixel_act next sigreg (default: all)")
    ap.add_argument("--lambdas", nargs="*", help="keep only these lambdas for the epi arms, e.g. 0.03 0.1, or "
                    "per arm: frame=0.03 latent=0.1 (sigreg always kept)")
    ap.add_argument("--heldout", choices=["any", "yes", "no"], default="any", help="held-out (_ho) latent runs")
    ap.add_argument("--n", nargs="*", type=int, default=[50, 200], help="evaluation sets to show (default 50 200)")
    ap.add_argument("--any-ckpt", action="store_true",
                    help="also use runs whose latest evaluated checkpoint is not the final one (marked *)")
    ap.add_argument("--keep-tagged", action="store_true", help="keep runs with an extra RUN_TAG (e.g. _smoke)")
    ap.add_argument("--per-seed", action="store_true", help="append the per-seed values to each cell")
    ap.add_argument("--format", choices=["md", "csv", "latex"], default="md")
    ap.add_argument("--list", action="store_true", help="print the per-run records used, then the table")
    ap.add_argument("-o", "--out", help="write the table here as well as to stdout")
    a = ap.parse_args()

    paths = a.files or (glob.glob("outs/*.out") + glob.glob("outs/*_success.tsv"))
    paths = list(dict.fromkeys(paths + a.extra))
    if not paths:
        sys.exit("no logs found: run from the repo root, or pass log files")
    recs, read = read_records(paths)
    print(f"# read {len(read)} files, {len(recs)} evaluation records", file=sys.stderr)

    # latest checkpoint per (run, n, eval distractor, kind of starts); later records win ties
    best: dict[tuple, dict] = {}
    for r in recs:
        k = (r["run"], r["n"], r["dist"], r.get("starts"))
        if k not in best or ckpt_step(r["ckpt"]) >= ckpt_step(best[k]["ckpt"]):
            best[k] = r

    lam_any, lam_arm = set(), {}
    for item in a.lambdas or []:
        if "=" in item:
            arm, v = item.split("=", 1)
            lam_arm.setdefault(arm, set()).add(v)
        else:
            lam_any.add(item)

    cells: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))  # (method, cond) -> n -> [(seed, succ, *)]
    unparsed, kept = set(), []
    for (run, n, dist, starts), r in sorted(best.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        d = describe(run, dist, starts)
        if d is None:
            unparsed.add(run)
            continue
        if d["tag"] and not a.keep_tagged:
            continue
        if a.envs and d["cond"] not in a.envs:
            continue
        if a.arms and d["arm"] not in a.arms:
            continue
        if d["lam"] is not None and (lam_any or lam_arm):
            allowed = lam_arm.get(d["arm"], lam_any)
            if allowed and float(d["lam"]) not in {float(x) for x in allowed}:
                continue
        if a.heldout == "yes" and d["arm"] != "sigreg" and not d["ho"]:
            continue
        if a.heldout == "no" and d["ho"]:
            continue
        if n not in a.n:
            continue
        final = d["arm"] == "random" or ckpt_step(r["ckpt"]) == FINAL_STEPS[d["env"]]
        if not final and not a.any_ckpt:
            print(f"# skipped {run} n={n}: latest evaluated checkpoint is {r['ckpt']} (use --any-ckpt)",
                  file=sys.stderr)
            continue
        method = d["method"] + (f" [{d['tag']}]" if d["tag"] else "")
        cells[(method, d["cond"])][n].append((d["seed"], r["succ"], not final))
        kept.append((d["cond"], method, d["seed"], n, r))

    if unparsed:
        print(f"# ignored run names that do not follow the naming scheme: {' '.join(sorted(unparsed))}",
              file=sys.stderr)
    if a.list:
        print(f"{'condition':<22} {'method':<28} {'seed':>5} {'n':>4} {'succ':>6} {'ckpt':<11} source", file=sys.stderr)
        for cond, method, seed, n, r in sorted(kept, key=lambda t: t[:4]):
            print(f"{cond:<22} {method:<28} {seed:>5} {n:>4} {r['succ']:>6.1f} {r['ckpt']:<11} {Path(r['src']).name}",
                  file=sys.stderr)
    if not cells:
        sys.exit("no runs match the filters")

    arm_order = {arm: i for i, arm in enumerate(("frame", "latent", "latent_act", "latent_act_cond", "latent_inv", "latent_skip", "latent_delta", "next", "sigreg", "random"))}
    def method_key(m: str):
        arm = m.split(" ")[0]
        lam = re.search(r"λ=([0-9.eE+-]+)", m)
        return (arm_order.get(arm, 99), float(lam.group(1)) if lam else 0.0, "held-out" in m, m)
    methods = sorted({m for m, _ in cells}, key=method_key)
    conds = a.envs if a.envs else sorted({c for _, c in cells})
    conds = [c for c in conds if any((m, c) in cells for m in methods)]

    def cell(m: str, c: str, n: int) -> str:
        vals = cells.get((m, c), {}).get(n, [])
        if not vals:
            return "–"
        mu, sd = mean_std([v for _, v, _ in vals])
        star = "*" if any(s for _, _, s in vals) else ""
        txt = f"{mu:.1f} ± {sd:.1f} ({len(vals)})" if len(vals) > 1 else f"{mu:.1f} (1)"
        if a.per_seed:
            txt += " [" + ", ".join(f"s{s}:{v:g}" for s, v, _ in sorted(vals)) + "]"
        return txt + star

    header = ["method"] + [f"{c} n={n}" if len(a.n) > 1 else c for c in conds for n in a.n]
    rows = [[m] + [cell(m, c, n) for c in conds for n in a.n] for m in methods]

    buf = io.StringIO()
    if a.format == "csv":
        csv.writer(buf).writerows([header] + rows)
    elif a.format == "latex":
        esc = lambda s: s.replace("_", r"\_").replace("±", r"$\pm$").replace("λ", r"$\lambda$").replace("–", "--")
        buf.write("\\begin{tabular}{l" + "c" * (len(header) - 1) + "}\n\\toprule\n")
        buf.write(" & ".join(esc(h) for h in header) + " \\\\\n\\midrule\n")
        for r in rows:
            buf.write(" & ".join(esc(x) for x in r) + " \\\\\n")
        buf.write("\\bottomrule\n\\end{tabular}\n")
    else:
        buf.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            buf.write("| " + " | ".join(r) + " |\n")
    note = ("Planning success (%), mean ± std over seeds (number of seeds)."
            + (" * = not the final checkpoint." if a.any_ckpt else ""))
    if a.format == "md":
        buf.write("\n" + note + "\n")
    elif a.format == "latex":
        buf.write("% " + note.replace("%", r"\%") + "\n")
    out = buf.getvalue()
    print(out, end="")
    if a.out:
        Path(a.out).write_text(out)
        print(f"# wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
