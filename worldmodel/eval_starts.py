"""The start rows of a dataset-driven planning evaluation (eval.py), on plain numpy columns.

eval.py and the analysis scripts (analysis/cube_probe.py) share this, so a start set can be rebuilt offline from
the dataset's columns alone (no simulator, no model) and lined up with the per-episode successes eval.py logs.

  valid_starts   rows whose goal, `goal_offset` rows later, is still inside the same episode
  goal_met       rows whose goal is already met at the start: every listed column changes by at most its `tol`
                 (Euclidean norm) between the start row and the goal row (eval.goal_predicates)
  sample_starts  eval.py's sampler: `num_eval` of the valid (optionally: not already met) rows, drawn with
                 np.random.default_rng(seed) and sorted
  chunk          the rows of chunk i of n (+eval_chunk=i/n), as eval.py splits them
"""
import numpy as np


def valid_starts(ep, step, goal_offset):
    """Bool [N]: step <= episode length - goal_offset - 1, the episode length being its largest step_idx + 1."""
    ep, step = np.asarray(ep).reshape(-1), np.asarray(step).reshape(-1).astype(np.int64)
    _, inv = np.unique(ep, return_inverse=True)
    last = np.full(inv.max() + 1, np.iinfo(np.int64).min)
    np.maximum.at(last, inv, step)
    return step <= (last + 1 - goal_offset - 1)[inv]


def displacement(col, goal_offset):
    """[N]: Euclidean change of a column between each row and the row `goal_offset` later (inf where there is none)."""
    col = np.asarray(col, dtype=np.float64).reshape(len(col), -1)
    change = np.full(len(col), np.inf)
    change[:-goal_offset] = np.linalg.norm(col[goal_offset:] - col[:-goal_offset], axis=1)
    return change


def goal_met(predicates, goal_offset, n):
    """Bool [N]: every (column, tol) in `predicates` changes by at most tol between the start and the goal row."""
    met = np.ones(n, dtype=bool)
    for col, tol in predicates:
        met &= displacement(col, goal_offset) <= tol
    return met


def sample_starts(ep, step, num_eval, seed, goal_offset, predicates=None, verbose=False):
    """eval.py's start rows (sorted). `predicates`: [(column array, tol), ...] -> eval.nontrivial=true."""
    valid = valid_starts(ep, step, goal_offset)
    if predicates:
        met = goal_met(predicates, goal_offset, len(valid))
        if verbose:
            print(f"nontrivial: {int((valid & met).sum())} of {int(valid.sum())} starts already meet their goal; dropped")
        valid &= ~met
    valid_indices = np.nonzero(valid)[0]
    if verbose:
        print(valid.sum(), "valid starting points found for evaluation.")
    g = np.random.default_rng(seed)
    pick = g.choice(len(valid_indices) - 1, size=num_eval, replace=False)
    return np.sort(valid_indices[pick])


def chunk(rows, i, n):
    """Chunk i of n of the sorted start rows (+eval_chunk=i/n)."""
    return np.array_split(rows, n)[i]
