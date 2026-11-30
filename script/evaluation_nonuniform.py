"""Figure-8 STAR strategies on a nonuniform-angle workload (figure 13).

With a translationally invariant TFIM every qubit needs the same rotation
angle, so prepared STAR resource states are interchangeable across qubits. Here the couplings and fields are random, so every rotation angle is distinct
and no prepared state can be handed to another qubit. By default every Rz
rotation angle is drawn uniformly from ``--angle-range`` (0.5e-4 to 3e-3, the
small-angle regime STAR is designed for): one angle per bond and one per site,
that is ``J_ij = theta_ij / (2 dt)`` and ``h_i = theta_i / dt``. ``--disorder W``
selects the earlier model instead (``J_ij = J (1 + u_ij)``,
``h_i = h (1 + u_i)``, ``u ~ Uniform(-W, W)``). Lattice, Trotter step, ``dt``,
code distance and compile flags are those of ``script/evaluation_ablation.py``.

Trial ``t`` uses execution seed ``42 + t`` (as in the uniform sweep, so trials
are paired) and an independent coefficient seed ``10_000 + t``.

The cumulative STAR strategies of figure 8(a) are run on both layouts with one
AOD; the uniform reference is read from the ablation sweep
(``output/evaluation/ablation/raw_per_trial_qec_cycles.csv``). Writes
``output/evaluation/nonuniform/raw_per_trial_qec_cycles.csv``.

    uv run script/evaluation_nonuniform.py --trials 30

``--arch t_cultivation`` runs the cumulative cultivation strategies of figure
8(b) on the same Hamiltonian and writes
``output/evaluation/nonuniform/t_cultivation_raw_per_trial_qec_cycles.csv``.
T states are interchangeable whatever the angle, but every rotation has its
own Clifford+T sequence, so the T gates of different qubits are not aligned in
layers. Every compile runs in a fresh process: the gridsynth decomposition of
an angle depends on the decompositions computed before it in the same process,
so reusing a worker would make the result depend on the order of the jobs.

    uv run script/evaluation_nonuniform.py --arch t_cultivation --trials 30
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

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "script")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import evaluation_ablation as base  # noqa: E402

OUT_PATH = "output/evaluation/nonuniform/raw_per_trial_qec_cycles.csv"
COEFFICIENT_SEED_OFFSET = 10_000
N_AODS = [1, 3]  # the bars of figures 8(a) and 13 use three AODs; one AOD for the text
# The strategies of figure 8(a) (STAR_CONFIGS in
# script/figures/plot_fig08_split_microarchitecture.py), on both layouts:
# (placement, lookahead, trivial_return, skip_rus, decompose_move, parallel,
#  tmr_assignment_method, factory_allocation)
CONFIGS = [
    cfg
    for placement in base.PLACEMENTS
    for cfg in (
        (placement, False, True, 0, False, False, "fixed", "static_schedule"),
        (placement, False, True, 0, False, False, "matching", "dynamic_distance_matching"),
        (placement, False, True, 0, False, False, "matching", "dynamic"),
        (placement, False, False, 0, True, False, "matching", "dynamic"),
        (placement, False, False, 2, True, False, "matching", "dynamic"),
        (placement, False, False, 2, False, True, "matching", "dynamic"),
    )
]
FIELDS = base.RAW_FIELDS + ["disorder", "angle_min", "angle_max", "coefficient_seed"]
ANGLE_RANGE = (0.5e-4, 3e-3)


def _workload(spec) -> tuple[dict, dict]:
    """Circuit arguments and CSV columns of a workload: ``("range", lo, hi)`` or ``("disorder", W)``."""
    if spec[0] == "range":
        return {"angle_range": (spec[1], spec[2])}, {"disorder": 0.0, "angle_min": spec[1], "angle_max": spec[2]}
    return {"disorder": spec[1]}, {"disorder": spec[1], "angle_min": "", "angle_max": ""}
T_OUT_PATH = "output/evaluation/nonuniform/t_cultivation_raw_per_trial_qec_cycles.csv"
# The strategies of figure 8(b) (T_CONFIGS in the figure-8 script), both layouts:
# (placement, trivial_return, decompose_move, redistribute_stage1_success, variant)
T_CONFIGS = [
    cfg
    for placement in base.PLACEMENTS
    for cfg in (
        (placement, True, False, False, "static_schedule"),
        (placement, True, False, False, "distance_matching"),
        (placement, True, False, False),
        (placement, False, True, False),
        (placement, False, True, False, "rematerialize"),
        (placement, False, True, True, "rematerialize"),
    )
]


def _run_t(job):
    task, spec = job
    circuit_args, columns = _workload(spec)
    cfg, n_cols, n_rows, n_aods, trial = task
    placement, tr, dm, rs = cfg[:4]
    variant = cfg[4] if len(cfg) > 4 else ""
    from src.ds import get_microarchitecture
    from src.routing_aware_matching import set_teleport_assignment
    from src.t_cultivation.config import update_config
    from src.t_cultivation.general_circuit_t import compile_circuit_t_cultivation
    from src.tfim_logical import generate_one_layer_2d_tfim_circuit_cz

    update_config(
        STAGE_2_FIDELITY_TARGET=base.T_FIDELITY_TARGET,
        FACTORY_PHYSICAL_SIZE=base.T_FACTORY_PHYSICAL_SIZE,
        STAGE_1_RESOURCE_UNITS=1,
        LOGICAL_SE_INTERVAL=base.LOGICAL_SE_INTERVAL,
    )
    n_qubits = n_cols * n_rows
    lq, ms = get_microarchitecture(
        n_qubits=n_qubits,
        n_factories=n_qubits,
        qubit_layout=(n_rows, n_cols),
        placement=placement,
    )
    config = {
        "n_aods": n_aods,
        "rng": np.random.default_rng(42 + trial),
        "to_decompose": False,
        "print_profile": False,
        "epsilon": base.EPSILON,
        "trivial_return": tr,
        "decompose_move": dm,
        "redistribute_stage1_success": rs,
    }
    set_teleport_assignment({"distance_matching": "distance"}.get(variant, "refined"))
    if variant == "static_schedule":
        config["static_schedule"] = True
    elif variant == "rematerialize":
        config["rematerialize"] = True
    qc = generate_one_layer_2d_tfim_circuit_cz(
        n_qubits=n_qubits,
        qubit_layout=(n_rows, n_cols),
        J=1.0,
        h=1.0,
        dt=base._tfim_dt(),
        logical=True,
        order=2,
        **circuit_args,
        disorder_rng=np.random.default_rng(COEFFICIENT_SEED_OFFSET + trial),
    )
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, rows = compile_circuit_t_cultivation(
                qc,
                n_qubits=n_qubits,
                qubit_layout=(n_rows, n_cols),
                placement=placement,
                code_distance=base.CODE_DISTANCE,
                config=config,
                split_layers=True,
                analyze_result=True,
                logic_qubit_locations=lq,
                magic_state_locations=ms,
            )
    except Exception as exc:  # noqa: BLE001
        rows = f"{type(exc).__name__}: {exc}"
    row = base._raw_row("t_cultivation", task, rows)
    row.update(columns)
    row["coefficient_seed"] = COEFFICIENT_SEED_OFFSET + trial
    return row


def _run(job):
    task, spec = job
    circuit_args, columns = _workload(spec)
    cfg, n_cols, n_rows, n_aods, trial = task
    placement, lookahead, tr, skip, dm, parallel, method, allocation = cfg
    from src.routing_aware_matching import set_teleport_assignment
    from src.star.config import update_config
    from src.star.general_circuit_star import compile_circuit_star
    from src.tfim_logical import generate_one_layer_2d_tfim_circuit_cz

    update_config(LOGICAL_SE_INTERVAL=base.LOGICAL_SE_INTERVAL)
    set_teleport_assignment(
        "distance" if allocation == "dynamic_distance_matching" else "refined"
    )
    n_qubits = n_cols * n_rows
    qc = generate_one_layer_2d_tfim_circuit_cz(
        n_qubits=n_qubits,
        qubit_layout=(n_rows, n_cols),
        J=1.0,
        h=1.0,
        dt=base._tfim_dt(),
        logical=True,
        order=2,
        **circuit_args,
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
    if allocation == "static_schedule":
        config["static_schedule"] = True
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
    row.update(columns)
    row["coefficient_seed"] = COEFFICIENT_SEED_OFFSET + trial
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--angle-range", type=float, nargs=2, default=list(ANGLE_RANGE),
                        metavar=("LO", "HI"), help="every Rz angle is uniform in [LO, HI]")
    parser.add_argument("--disorder", type=float, default=None,
                        help="use relative coefficient disorder of this width instead of --angle-range")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    parser.add_argument("--arch", choices=["star", "t_cultivation"], default="star")
    args = parser.parse_args()
    cultivation = args.arch == "t_cultivation"
    out_path = T_OUT_PATH if cultivation else OUT_PATH

    spec = (("disorder", args.disorder) if args.disorder is not None
            else ("range", *args.angle_range))
    jobs = [
        ((cfg, n_cols, n_rows, n_aods, trial), spec)
        for cfg in (T_CONFIGS if cultivation else CONFIGS)
        for n_cols, n_rows in base.QUBIT_LAYOUTS
        for n_aods in N_AODS
        for trial in range(args.trials)
    ]
    print(f"{len(jobs)} compiles on {args.workers} workers", flush=True)
    t0 = time.time()
    if cultivation:
        # One process per compile (see the module docstring).
        with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
            rows = list(pool.map(_run_t, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_run, jobs, chunksize=8))
    failed = [r for r in rows if r["status"] != "ok"]
    print(f"{len(failed)} of {len(rows)} compiles failed", flush=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"done in {time.time() - t0:.0f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
