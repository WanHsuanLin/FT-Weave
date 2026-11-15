"""Revision sweep: effect of nonzero classical feedback latency (STAR).

Reruns the figure-8 STAR workload (one second-order Trotter step of the 2D
TFIM, d = 9) with the ``feedback_latency`` option of
``factory_angle_execution`` / ``factory_angle_execution_parallel`` swept from 0
(instantaneous feedback, the setting of figures 8 and 9) upwards.

``feedback_latency`` is one lumped delay, in QEC cycles, between the end of a
measured operation (TMR post-selection, teleportation gate) and the start of
any instruction that depends on its outcome. It stands for the whole feedback
path of Sec. II: readout, transport of the results to the controller, decoding,
real-time compilation, and delivery of the new instructions. Outcome-independent
operations (the return move) are not delayed.

Per trial the RNG is ``numpy.random.default_rng(42 + trial)`` and the compile
call is the one of ``script/evaluation_fidelity_star.py``, so the latency-0
rows reproduce the d = 9 rows of the official sweep.

Outputs (``output/evaluation/feedback_latency/``):

``raw_per_trial_qec_cycles.csv``
    One row per (policy, n_qubits, n_aods, latency, trial).
``summary.csv``
    Mean execution time per (policy, n_qubits, n_aods, latency), its ratio to
    the latency-0 time, the speedup over the baseline policy at the same
    latency, and the asynchronous/synchronous time ratio.
``feedback_latency.pdf``
    Speedup over the baseline and async/sync ratio against latency.

Run from the repository root::

    uv run script/revision/run_feedback_latency.py --trials 10
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

OUT_DIR = "output/evaluation/feedback_latency"
CODE_DISTANCE = 9
QUBIT_LAYOUTS = [(4, 4), (6, 6), (8, 8), (10, 10)]
N_AODS = [1, 2, 3, 5]
LOGICAL_SE_INTERVAL = 10
# Feedback latency in QEC cycles; 0 disables the model.
LATENCIES = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]

# (placement, prepare_lookahead_angles, trivial_return, consider_skip_rus,
#  decompose_move, parallel_execution) -- the figure-8 strategies of
# script/evaluation_fidelity_star.py.
POLICIES = {
    "baseline": ("seperate_region_row", False, True, 0, False, False),
    "routing_opt": ("seperate_region_row", False, False, 0, True, False),
    "async": ("col_based", True, False, 2, False, True),  # Greedy exec.
    "sync": ("col_based", False, False, 2, True, False),  # High parallelism exec.
}
LABELS = {
    "baseline": "Baseline",
    "routing_opt": "+ Routing opt.",
    "async": "Asynchronous (greedy exec.)",
    "sync": "Synchronous (high parallelism exec.)",
}
FIELDS = ["policy", "n_qubits", "n_aods", "feedback_latency", "trial", "total_time"]


def _run(task):
    policy, n_cols, n_rows, n_aods, latency, trial = task
    placement, lookahead, trivial_return, skip, decompose, parallel = POLICIES[policy]
    from src.error_model import PhysicalErrorModel
    from src.star.config import update_config
    from src.star.tfim_star import generate_one_layer_2d_tfim_circuit_star

    update_config(LOGICAL_SE_INTERVAL=LOGICAL_SE_INTERVAL)
    config = {
        "n_aods": n_aods,
        "consider_skip_rus": skip,
        "trivial_return": trivial_return,
        "decompose_move": decompose,
        "tmr_assignment_method": "matching",
        "prepare_lookahead_angles": lookahead,
        "rng": np.random.default_rng(42 + trial),
        "save_log": False,
        # None keeps the original (instantaneous-feedback) code path.
        "feedback_latency": latency if latency > 0 else None,
    }
    _, _, rows = generate_one_layer_2d_tfim_circuit_star(
        n_qubits=n_cols * n_rows,
        qubit_layout=(n_rows, n_cols),
        placement=placement,
        J=1.0,
        h=1.0,
        dt=2 * PhysicalErrorModel("lookahead").get_error_rate("p_ph"),
        code_distance=CODE_DISTANCE,
        config=config,
        parallel_execution=parallel,
        analyze_result=True,
    )
    return {
        "policy": policy,
        "n_qubits": n_cols * n_rows,
        "n_aods": n_aods,
        "feedback_latency": latency,
        "trial": trial,
        "total_time": sum(float(r["total_time"]) for r in rows),
    }


def summarize(out_dir: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    raw = pd.read_csv(os.path.join(out_dir, "raw_per_trial_qec_cycles.csv"))
    keys = ["policy", "n_qubits", "n_aods", "feedback_latency"]
    mean = raw.groupby(keys, as_index=False)["total_time"].mean()
    mean = mean.rename(columns={"total_time": "mean_qec_cycles"})

    def attach(df, ref, on, name):
        ref = ref.rename(columns={"mean_qec_cycles": name})
        return df.merge(ref[on + [name]], on=on)

    zero = mean[mean["feedback_latency"] == 0]
    base = mean[mean["policy"] == "baseline"]
    sync = mean[mean["policy"] == "sync"]
    out = attach(mean, zero, ["policy", "n_qubits", "n_aods"], "t0")
    out = attach(out, base, ["n_qubits", "n_aods", "feedback_latency"], "tb")
    out = attach(out, sync, ["n_qubits", "n_aods", "feedback_latency"], "ts")
    out["slowdown_vs_zero_latency"] = out["mean_qec_cycles"] / out["t0"]
    out["speedup_over_baseline"] = out["tb"] / out["mean_qec_cycles"]
    out["time_ratio_to_sync"] = out["mean_qec_cycles"] / out["ts"]
    out = out.drop(columns=["t0", "tb", "ts"]).sort_values(keys)
    out.to_csv(os.path.join(out_dir, "summary.csv"), index=False, float_format="%.4f")

    sizes = sorted(out["n_qubits"].unique())
    aods = sorted(out["n_aods"].unique())
    fig, axes = plt.subplots(2, len(sizes), figsize=(3.4 * len(sizes), 6), sharex=True,
                             sharey="row")
    for col, n in enumerate(sizes):
        for i, a in enumerate(aods):
            for policy, style in [("sync", "-o"), ("async", "--s")]:
                sub = out[(out["n_qubits"] == n) & (out["n_aods"] == a)
                          & (out["policy"] == policy)]
                axes[0, col].plot(sub["feedback_latency"], sub["speedup_over_baseline"],
                                  style, color=f"C{i}", markersize=3,
                                  label=f"{policy}, {a} AOD" + ("s" if a > 1 else ""))
            sub = out[(out["n_qubits"] == n) & (out["n_aods"] == a)
                      & (out["policy"] == "async")]
            axes[1, col].plot(sub["feedback_latency"], sub["time_ratio_to_sync"], "-o",
                              color=f"C{i}", markersize=3,
                              label=f"{a} AOD" + ("s" if a > 1 else ""))
        axes[1, col].axhline(1.0, color="gray", linewidth=0.6)
        axes[0, col].set_title(f"{n} logical qubits")
        axes[1, col].set_xlabel("Feedback latency (QEC cycles)")
        for row in (0, 1):
            axes[row, col].set_xscale("symlog", linthresh=0.1)
            axes[row, col].grid(True, linewidth=0.3, alpha=0.5)
    axes[0, 0].set_ylabel("Speedup over baseline\n(same latency)")
    axes[1, 0].set_ylabel("Async / sync execution time")
    axes[0, -1].legend(fontsize=6, frameon=False, ncol=2)
    axes[1, -1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    path = os.path.join(out_dir, "feedback_latency.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"), dpi=160)

    wide = out.pivot_table(index=["n_qubits", "n_aods", "feedback_latency"],
                           columns="policy", values="mean_qec_cycles")
    wide["sync speedup"] = wide["baseline"] / wide["sync"]
    wide["async speedup"] = wide["baseline"] / wide["async"]
    wide["async/sync"] = wide["async"] / wide["sync"]
    print(wide.round(2).to_string())
    print(f"Wrote {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--latencies", type=float, nargs="+", default=LATENCIES)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if not args.summarize_only:
        tasks = [
            (policy, n_cols, n_rows, n_aods, latency, trial)
            for policy in POLICIES
            for n_cols, n_rows in QUBIT_LAYOUTS
            for n_aods in N_AODS
            for latency in args.latencies
            for trial in range(args.trials)
        ]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_run, tasks, chunksize=4))
        with open(os.path.join(args.out_dir, "raw_per_trial_qec_cycles.csv"), "w",
                  newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} runs in {time.time() - t0:.0f} s")
    summarize(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
