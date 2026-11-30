"""Sensitivity of speculative lookahead-angle preparation (STAR, d = 9).

Runs the full STAR configuration on the interleaved layout (optimized return
with move decomposition, rematerialization, synchronous) with lookahead angles
off and on, for

* the preparation success probability: the model of the paper, or a fixed
  value for every preparation attempt, and
* the movement cost: the linear model of the paper, or free movement.

One Trotter step, 16 and 100 logical qubits, one and five AODs, 30 trials
(seed ``42 + trial``). Writes ``raw_per_trial.csv`` and ``summary.csv`` to
``output/evaluation/lookahead/``; ``script/tables/write_table07_lookahead.py``
turns the summary into the appendix table.

    uv run script/evaluation_lookahead.py [--summary-only]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT_DIR = "output/evaluation/lookahead"
SUCCESS = [None, 0.3, 0.5, 0.8, 0.95]  # None = model of the paper
MOVEMENT = ["linear", "free"]
SIZES = [4, 10]
AODS = [1, 5]
N_BOOT = 10_000


def _run(task):
    p, movement, lookahead, n, aods, trial = task
    import evaluation_ablation as R
    from src.ds import set_transport_model
    from src.star.config import update_config

    update_config(TMR_SUCCESS_RATE_OVERRIDE=p)
    set_transport_model(movement, code_distance=R.CODE_DISTANCE)
    cfg = ("col_based", lookahead, False, 2, True, False, "matching", "dynamic")
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, rows = R._run_star((cfg, n, n, aods, trial))
    total = sum(float(r["total_time"]) for r in rows)
    attempts = sum(float(r["tmr_total"]) for r in rows)
    return dict(success_probability="model" if p is None else p, movement=movement,
                lookahead=lookahead, n_qubits=n * n, n_aods=aods, trial=trial,
                seed=42 + trial, total_qec_cycles=total, n_preparation_attempts=attempts)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    keys = ["movement", "success_probability", "n_qubits", "n_aods"]
    for key, g in raw.groupby(keys, sort=False):
        off = g[~g["lookahead"]]["total_qec_cycles"].to_numpy()
        on = g[g["lookahead"]]["total_qec_cycles"].to_numpy()
        b_off = off[rng.integers(0, len(off), (N_BOOT, len(off)))].mean(axis=1)
        b_on = on[rng.integers(0, len(on), (N_BOOT, len(on)))].mean(axis=1)
        red = 100 * (1 - b_on / b_off)
        rows.append(dict(zip(keys, key)) | dict(
            n_trials=len(off), off_mean_qec_cycles=off.mean(), on_mean_qec_cycles=on.mean(),
            reduction_pct=100 * (1 - on.mean() / off.mean()),
            reduction_ci95_lo=np.percentile(red, 2.5), reduction_ci95_hi=np.percentile(red, 97.5),
            off_preparation_attempts=g[~g["lookahead"]]["n_preparation_attempts"].mean(),
            on_preparation_attempts=g[g["lookahead"]]["n_preparation_attempts"].mean()))
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    parser.add_argument("--summary-only", action="store_true", help="reuse the per-trial CSV")
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    raw_path = os.path.join(OUT_DIR, "raw_per_trial.csv")
    if not args.summary_only:
        tasks = list(itertools.product(SUCCESS, MOVEMENT, [False, True], SIZES, AODS, range(args.trials)))
        with ProcessPoolExecutor(args.workers) as ex:
            raw = pd.DataFrame(list(ex.map(_run, tasks, chunksize=4)))
        raw.to_csv(raw_path, index=False)
        print(f"{len(raw)} compiles -> {raw_path}")
    raw = pd.read_csv(raw_path)
    raw["success_probability"] = raw["success_probability"].astype(str)
    summary = summarize(raw)
    summary.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)
    print(summary.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
