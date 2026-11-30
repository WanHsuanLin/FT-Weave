"""Effect of classical control latency on execution time (STAR, table VIII).

Runs the figure-8 STAR workload (one second-order Trotter step of the 2D
TFIM, d = 9, 100 logical qubits, four AODs as in figure 7) in the full
configuration under the synchronous and the asynchronous policy, and replays
the recorded execution of every trial with a nonzero latency of the classical
control loop (``src/star/control_latency_replay.py``): the decisions of the
recorded run are kept and the delays are inserted between the measured
operations and the instructions that depend on them. ``--simulate`` reruns the
simulation with the delays instead, so that the decisions react to them. The
model has two parts, both in QEC cycles of 1 ms:

``feedback_latency`` (communication)
    Round-trip communication time between the quantum hardware and the
    real-time compiler. It is charged at every real-time control event, i.e.
    between the end of a measured operation (preparation post-selection,
    teleportation gate) and the start of any instruction that depends on its
    outcome. Outcome-independent operations are not delayed: the return move,
    and (in the replay) the three angle-independent syndrome-extraction rounds
    that open a preparation, so the exchange that follows a teleportation only
    has to complete before the rotation of the next preparation.

``teleport_solve_latency`` (computation)
    Time the real-time compiler needs to solve one teleportation round
    (assignment, forward routing, rematerialization, AOD scheduling). It is
    charged, in addition, at the start of every teleportation round, the
    decision on the critical path. The return move is computed while the
    forward move, the gate and its syndrome extraction run. The value is the
    mean latency of the forward teleportation decision of the C++
    implementation for that policy and problem size, projected to the embedded
    control processor (``output/evaluation/runtime``).

AOD job requests (communication, replay only, asynchronous policy)
    Worst case for the asynchronous policy: an AOD that has finished a move
    asks the compiler for its next job, so its next move starts no earlier
    than one round trip after the previous one ended. The synchronous policy
    schedules the moves of a round together and has no such exchange.

``dispatch_solve_latency`` (computation, replay only)
    Mean projected latency of the preparation dispatch. The rotation of a
    preparation starts no earlier than the outcomes it depends on plus one
    round trip plus this time.

Every run also counts its real-time control events and the teleportation
rounds it solves (``src/star/control_events.py``).

Per trial the RNG is ``numpy.random.default_rng(42 + trial)`` and the compile
call is the one of ``script/evaluation_ablation.py``, with the same 30 trials,
so the zero-latency rows reproduce the d = 9 rows of the ablation sweep.

Outputs (``output/evaluation/control_latency/``):

``raw_per_trial_qec_cycles.csv``
    One row per (policy, round-trip communication time, trial).
``summary.csv``
    Per (policy, round-trip communication time): mean execution time, number of
    control events and solved teleportation rounds, the communication and
    solve time they add up to, and the increase over zero latency.

Run from the repository root (after the runtime benchmark)::

    uv run script/evaluation_control_latency.py
    uv run script/evaluation_control_latency.py --simulate --trials 2000 \\
        --out-dir output/evaluation/control_latency/simulated
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

OUT_DIR = "output/evaluation/control_latency"
# Measured forward-teleportation latency per policy (see the module docstring).
RUNTIME = {
    "sync": "output/evaluation/runtime/decision_runtime_summary.csv",
    "async": "output/evaluation/runtime/async/decision_runtime_summary.csv",
}
QEC_CYCLE_US = 1000.0
CODE_DISTANCE = 9
QUBIT_LAYOUT = (10, 10)
# Five AODs, the hardware regime in which the asynchronous policy is faster
# (figure 8), so that the round trip at which its advantage vanishes can be
# located. With a single AOD the asynchronous policy cannot overlap a
# preparation with a teleportation and reduces to the synchronous one.
N_AODS = int(os.environ.get("FTW_CONTROL_LATENCY_N_AODS", 5))  # set by --n-aods for the workers
# The forward-teleportation latency is measured on the benchmark machine and
# projected to an embedded control processor, as in figure 14.
PROJECTION_FACTOR = 4.5
LOGICAL_SE_INTERVAL = 10
# Round-trip communication time in microseconds: none (solve time only); round
# values from 10 us to 8 ms that are not tied to a particular link (reported
# FPGA-to-FPGA links take below 1 us and dedicated FPGA-to-CPU/GPU links a few
# microseconds, both below the first value); the values in between locate the
# round trip at which the two policies take the same time. ``None`` is the
# zero-latency reference (no communication and no solve time).
COMMUNICATION_US = [None, 0.0, 10.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0,
                    700.0, 800.0, 900.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0,
                    5000.0, 6000.0, 7000.0, 8000.0]

# (placement, prepare_lookahead_angles, trivial_return, consider_skip_rus,
#  decompose_move, parallel_execution): the full configuration under the
# synchronous policy, and the same strategy under the asynchronous policy,
# which does not support relay decomposition.
POLICIES = {
    "sync": ("col_based", False, False, 2, True, False),
    "async": ("col_based", False, False, 2, False, True),
}
FIELDS = ["policy", "n_qubits", "n_aods", "communication_us", "teleport_solve_us",
          "dispatch_solve_us", "trial",
          "total_time", "n_control_events", "n_teleport_solves", "n_aod_requests"]


def solve_time_us(decision: str = "teleport") -> dict[tuple[str, int], float]:
    """Mean projected latency of a controller decision, per (policy, size)."""
    import pandas as pd

    out = {}
    for policy, path in RUNTIME.items():
        d = pd.read_csv(path)
        d = d[(d["policy"] == policy) & (d["decision"] == decision) & (d["component"] == "total")]
        for r in d.itertuples():
            out[(policy, int(r.n_qubits))] = PROJECTION_FACTOR * float(r.mean_us)
    return out


def _replay(task):
    """One zero-latency run per (policy, trial), replayed for every round trip."""
    policy, solve_us, dispatch_us, trial = task
    from src.star.control_latency_replay import count_aod_jobs, replay_circuit

    reference, circuit = _run((policy, None, solve_us, trial), return_circuit=True)
    # Only the asynchronous policy hands out the moves one AOD job at a time.
    request = policy == "async"
    reference["n_aod_requests"] = count_aod_jobs(circuit) if request else 0
    rows = [reference]
    for comm_us in COMMUNICATION_US:
        if comm_us is None:
            continue
        increase = replay_circuit(circuit, comm_us / QEC_CYCLE_US, solve_us / QEC_CYCLE_US,
                                  dispatch_us / QEC_CYCLE_US,
                                  comm_us / QEC_CYCLE_US if request else 0.0)
        rows.append({**reference, "communication_us": comm_us,
                     "teleport_solve_us": round(solve_us, 3),
                     "dispatch_solve_us": round(dispatch_us, 3),
                     "total_time": reference["total_time"] + increase})
    return rows


def _run(task, return_circuit: bool = False):
    policy, comm_us, solve_us, trial = task
    placement, lookahead, trivial_return, skip, decompose, parallel = POLICIES[policy]
    n_cols, n_rows = QUBIT_LAYOUT
    from src.error_model import PhysicalErrorModel
    from src.star import control_events
    from src.star.config import update_config
    from src.star.tfim_star import generate_one_layer_2d_tfim_circuit_star

    update_config(LOGICAL_SE_INTERVAL=LOGICAL_SE_INTERVAL)
    reference = comm_us is None
    config = {
        "n_aods": N_AODS,
        "consider_skip_rus": skip,
        "trivial_return": trivial_return,
        "decompose_move": decompose,
        "tmr_assignment_method": "matching",
        "prepare_lookahead_angles": lookahead,
        "rng": np.random.default_rng(42 + trial),
        "save_log": False,
        # None keeps the original (instantaneous-feedback) code path.
        "feedback_latency": comm_us / QEC_CYCLE_US if comm_us else None,
        "teleport_solve_latency": 0.0 if reference else solve_us / QEC_CYCLE_US,
    }
    if parallel:
        # Every AOD may serve a preparation, so factories restart independently.
        config["n_aods_se"] = N_AODS
    control_events.reset()
    circuit, _, rows = generate_one_layer_2d_tfim_circuit_star(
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
    counts = control_events.snapshot()
    row = {
        "policy": policy,
        "n_qubits": n_cols * n_rows,
        "n_aods": N_AODS,
        "communication_us": "none" if reference else comm_us,
        "teleport_solve_us": 0.0 if reference else round(solve_us, 3),
        "dispatch_solve_us": 0.0,
        "trial": trial,
        "total_time": sum(float(r["total_time"]) for r in rows),
        "n_control_events": counts["communication"],
        "n_teleport_solves": counts["teleport_solve"],
        "n_aod_requests": 0,
    }
    return (row, circuit) if return_circuit else row


def summarize(out_dir: str) -> None:
    import pandas as pd

    raw = pd.read_csv(os.path.join(out_dir, "raw_per_trial_qec_cycles.csv"))
    raw["communication_us"] = raw["communication_us"].astype(str)
    keys = ["policy", "communication_us"]
    out = raw.groupby(keys, as_index=False, sort=False).agg(
        n_qubits=("n_qubits", "first"),
        n_aods=("n_aods", "first"),
        n_trials=("trial", "count"),
        teleport_solve_us=("teleport_solve_us", "first"),
        mean_qec_cycles=("total_time", "mean"),
        n_control_events=("n_control_events", "mean"),
        n_teleport_solves=("n_teleport_solves", "mean"),
        n_aod_requests=("n_aod_requests", "mean"),
    )
    comm = pd.to_numeric(out["communication_us"], errors="coerce").fillna(0.0)
    # Time the events add up to if none of it overlapped with other operations.
    out["communication_overhead_cycles"] = out["n_control_events"] * comm / QEC_CYCLE_US
    out["solve_overhead_cycles"] = out["n_teleport_solves"] * out["teleport_solve_us"] / QEC_CYCLE_US
    ref = out[out["communication_us"] == "none"].set_index("policy")["mean_qec_cycles"]
    out["increase_qec_cycles"] = out["mean_qec_cycles"] - out["policy"].map(ref)
    # Standard error of the increase, from the per-trial differences.
    base = raw[raw["communication_us"] == "none"].set_index(["policy", "trial"])["total_time"]
    diff = raw["total_time"] - pd.Series(list(zip(raw["policy"], raw["trial"]))).map(base).to_numpy()
    se = diff.groupby([raw["policy"], raw["communication_us"]]).sem()
    out["increase_se_qec_cycles"] = [se[(p, c)] for p, c in zip(out["policy"], out["communication_us"])]
    out["increase_pct"] = 100 * out["increase_qec_cycles"] / out["policy"].map(ref)
    out.to_csv(os.path.join(out_dir, "summary.csv"), index=False, float_format="%.4f")
    # Round trip at which the asynchronous policy stops being faster (linear
    # interpolation between the evaluated round trips).
    wide = out[out["communication_us"] != "none"].assign(
        comm=lambda d: d["communication_us"].astype(float)
    ).pivot(index="comm", columns="policy", values="mean_qec_cycles").sort_index()
    gap = wide["sync"] - wide["async"]
    crossover = None
    for (c0, g0), (c1, g1) in zip(list(gap.items()), list(gap.items())[1:]):
        if g0 > 0 >= g1:
            crossover = c0 + (c1 - c0) * g0 / (g0 - g1)
            break
    with open(os.path.join(out_dir, "crossover.txt"), "w") as f:
        f.write(f"{crossover}\n")
    print(f"asynchronous advantage vanishes at a round trip of {crossover} us")
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--simulate", action="store_true",
                        help="rerun the simulation with the delays instead of replaying")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--n-aods", type=int, default=N_AODS,
                        help="number of AODs (give another --out-dir for a value other than the default)")
    args = parser.parse_args()
    os.environ["FTW_CONTROL_LATENCY_N_AODS"] = str(args.n_aods)
    globals()["N_AODS"] = args.n_aods

    os.makedirs(args.out_dir, exist_ok=True)
    if not args.summarize_only:
        solve = solve_time_us()
        dispatch = solve_time_us("prepare")
        n = QUBIT_LAYOUT[0] * QUBIT_LAYOUT[1]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            if args.simulate:
                tasks = [
                    (policy, comm, solve[(policy, n)], trial)
                    for policy in POLICIES
                    for comm in COMMUNICATION_US
                    for trial in range(args.trials)
                ]
                rows = list(pool.map(_run, tasks, chunksize=4))
            else:
                tasks = [(policy, solve[(policy, n)], dispatch[(policy, n)], trial)
                         for policy in POLICIES for trial in range(args.trials)]
                rows = [row for group in pool.map(_replay, tasks) for row in group]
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
