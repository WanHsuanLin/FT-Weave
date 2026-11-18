"""Revision sweep: figure-8 STAR strategies on a nonuniform-angle workload.

Reviewer B: with a translationally invariant TFIM every qubit needs the same
rotation angle, so prepared STAR resource states are interchangeable across
qubits. Here the couplings and fields are random (``J_ij = J (1 + u_ij)``,
``h_i = h (1 + u_i)``, ``u ~ Uniform(-W, W)``), so every rotation angle is
distinct and no prepared state can be handed to another qubit. Lattice, Trotter
step, ``dt``, mean angle, code distance and compile flags are those of
``script/evaluation_ablation.py``.

Trial ``t`` uses execution seed ``42 + t`` (as in the uniform sweep, so trials
are paired) and an independent coefficient seed ``10_000 + t``.

Only the figure-8 STAR configurations (plus one static-allocation control) are
run; the uniform reference is read from ``raw_per_trial_qec_cycles.csv``.

    uv run script/revision/run_fig08_nonuniform.py --trials 30
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "script")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import evaluation_ablation as base  # noqa: E402

OUT_PATH = "output/evaluation/revision_30seeds/nonuniform_raw_per_trial_qec_cycles.csv"
COEFFICIENT_SEED_OFFSET = 10_000
CONFIGS = [(*s, "matching", "dynamic") for s in base.STAR_FIG8[:4]] + [
    # Control: static allocation never shares prepared states between qubits.
    ("col_based", False, False, 0, True, False, "matching", "static"),
]
FIELDS = base.RAW_FIELDS + ["disorder", "coefficient_seed"]


def _run(job):
    task, disorder = job
    cfg, n_cols, n_rows, n_aods, trial = task
    placement, lookahead, tr, skip, dm, parallel, method, allocation = cfg
    from src.star.config import update_config
    from src.star.general_circuit_star import compile_circuit_star
    from src.tfim_logical import generate_one_layer_2d_tfim_circuit_cz

    update_config(LOGICAL_SE_INTERVAL=base.LOGICAL_SE_INTERVAL)
    n_qubits = n_cols * n_rows
    qc = generate_one_layer_2d_tfim_circuit_cz(
        n_qubits=n_qubits,
        qubit_layout=(n_rows, n_cols),
        J=1.0,
        h=1.0,
        dt=base._tfim_dt(),
        logical=True,
        order=2,
        disorder=disorder,
        disorder_rng=np.random.default_rng(COEFFICIENT_SEED_OFFSET + trial),
    )
    config = {
        "n_aods": n_aods,
        "consider_skip_rus": skip,
        "trivial_return": tr,
        "decompose_move": dm,
        "tmr_assignment_method": method,
        "prepare_lookahead_angles": lookahead,
        "rng": np.random.default_rng(42 + trial),
        "save_log": False,
    }
    if allocation == "static":
        config["static_factory_allocation"] = True
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, rows = compile_circuit_star(
                qc,
                n_qubits=n_qubits,
                qubit_layout=(n_rows, n_cols),
                placement=placement,
                code_distance=base.CODE_DISTANCE,
                config=config,
                parallel_execution=parallel,
                analyze_result=True,
            )
    except Exception as exc:  # noqa: BLE001
        rows = f"{type(exc).__name__}: {exc}"
    row = base._raw_row("star", task, rows)
    row["disorder"] = disorder
    row["coefficient_seed"] = COEFFICIENT_SEED_OFFSET + trial
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--disorder", type=float, nargs="+", default=[0.5])
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    args = parser.parse_args()

    jobs = [
        ((cfg, n_cols, n_rows, n_aods, trial), w)
        for w in args.disorder
        for cfg in CONFIGS
        for n_cols, n_rows in base.QUBIT_LAYOUTS
        for n_aods in base.N_AODS
        for trial in range(args.trials)
    ]
    print(f"{len(jobs)} compiles on {args.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_run, jobs, chunksize=8))
    failed = [r for r in rows if r["status"] != "ok"]
    print(f"{len(failed)} of {len(rows)} compiles failed", flush=True)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"done in {time.time() - t0:.0f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
