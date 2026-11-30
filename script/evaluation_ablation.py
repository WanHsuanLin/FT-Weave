"""Compilation-strategy ablation sweep: figure 8 and tables VI and VII.

Runs the figure-8 workload (one second-order Trotter step of the 2D TFIM,
d = 9) for every combination of the compile flags, so that each technique can
be isolated with the microarchitecture and execution policy held fixed.

Per trial the RNG is ``numpy.random.default_rng(42 + trial)`` and the compile
call is identical to ``script/evaluation_fidelity_{star,t_cultivation}.py``,
so the figure-8 configurations reproduce the d = 9 rows of the official CSVs.

Outputs (``output/evaluation/ablation/``):

``raw_per_trial_qec_cycles.csv``
    One row per (architecture, configuration, n_qubits, n_aods, trial).
Run from the repository root::

    uv run script/evaluation_ablation.py
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

OUT_DIR = "output/evaluation/ablation"
CODE_DISTANCE = 9
QUBIT_LAYOUTS = [(4, 4), (6, 6), (8, 8), (10, 10)]
N_AODS = [1, 2, 3, 5]
LOGICAL_SE_INTERVAL = 10
EPSILON = 1e-4  # gridsynth accuracy (T-cultivation)
T_FIDELITY_TARGET = 1e-8
T_FACTORY_PHYSICAL_SIZE = 2  # d = 9 setting of the official sweep
PLACEMENTS = ["seperate_region_row", "col_based"]

# --- STAR -------------------------------------------------------------------
# (placement, prepare_lookahead_angles, trivial_return, consider_skip_rus,
#  decompose_move, parallel_execution, tmr_assignment_method, factory_allocation)
# factory_allocation: "static_schedule" is the fully static baseline (one fixed
# factory per qubit, row-by-row masked routing; ``static_schedule`` in src);
# "dynamic" re-divides the idle factories among the remaining
# qubits every preparation round; "static" freezes the initial allocation
# (``static_factory_allocation`` in ``src/star/analog_rotation_execution.py``).
STAR_FIG8 = [
    ("seperate_region_row", False, True, 0, False, False),  # Baseline
    ("seperate_region_row", False, False, 0, True, False),  # + Routing opt.
    ("col_based", True, False, 2, False, True),  # Greedy exec.
    ("col_based", False, False, 2, True, False),  # High parallelism exec.
    ("col_based", True, False, 2, True, False),  # Runtime profile (fig. 9)
]
# Routing levels as (trivial_return, decompose_move). ``decompose_move`` only
# acts on the optimized return route, and the asynchronous policy does not
# support it, so (True, True) is redundant and async has two levels.
_ROUTING_SYNC = [(True, False), (False, False), (False, True)]
_ROUTING_ASYNC = [(True, False), (False, False)]


def star_configs() -> list[tuple]:
    cfgs: list[tuple] = []
    for placement, lookahead, skip in itertools.product(
        PLACEMENTS, [False, True], [0, 2]
    ):
        for tr, dm in _ROUTING_SYNC:
            cfgs.append((placement, lookahead, tr, skip, dm, False, "matching", "dynamic"))
        for tr, dm in _ROUTING_ASYNC:
            cfgs.append((placement, lookahead, tr, skip, dm, True, "matching", "dynamic"))
    # Routing-aware ("matching") vs naive factory assignment, interleaved layout.
    cfgs += [
        ("col_based", False, True, 0, False, False, "naive", "dynamic"),
        ("col_based", False, False, 2, True, False, "naive", "dynamic"),
        ("col_based", True, False, 2, True, False, "naive", "dynamic"),
        ("col_based", True, False, 2, False, True, "naive", "dynamic"),
    ]
    # Static factory allocation (no runtime reallocation, no lookahead, no
    # rematerialization); synchronous policy only.
    for placement in PLACEMENTS:
        for tr, dm in _ROUTING_SYNC:
            cfgs.append((placement, False, tr, 0, dm, False, "matching", "static"))
    # Fully static schedule (``static_schedule``): qubit i keeps factory i,
    # row-by-row masked routing, trivial return. No runtime scheduling at all.
    for placement in PLACEMENTS:
        cfgs.append((placement, False, True, 0, False, False, "fixed", "static_schedule"))
    # Real-time baseline whose runtime allocation ignores the success rate: the
    # idle factories are divided uniformly among the waiting qubits each round.
    for placement in PLACEMENTS:
        cfgs.append((placement, False, True, 0, False, False, "matching", "dynamic_uniform"))
    # Real-time strategies of figure 8 with the distance-only teleportation
    # matching (``set_teleport_assignment("distance")``) instead of the default
    # routing-aware one (quadratic-penalty matching followed by the refinement).
    for s in STAR_FIG8:
        cfgs.append((*s, "matching", "dynamic_distance_matching"))
    for s in STAR_FIG8:
        assert (*s, "matching", "dynamic") in cfgs
    # FT-Weave stage compilation as plotted in the split figure 8: distance-only
    # teleportation matching and reversed return moves, on both layouts.
    for placement in PLACEMENTS:
        c = (placement, False, True, 0, False, False, "matching", "dynamic_distance_matching")
        if c not in cfgs:
            cfgs.append(c)
        # The same with the quadratic-penalty matching cost but no refinement
        # (``set_teleport_assignment("quadratic")``), for the ablation table.
        cfgs.append(
            (placement, False, True, 0, False, False, "matching", "dynamic_quadratic_matching")
        )
    return cfgs


# --- T-cultivation ----------------------------------------------------------
# (placement, trivial_return, decompose_move, redistribute_stage1_success)
T_FIG8 = [
    ("seperate_region_row", True, False, False),
    ("seperate_region_row", False, True, False),
    ("col_based", False, True, False),
    ("col_based", False, True, True),
]


def t_configs() -> list[tuple]:
    cfgs = [
        (placement, tr, dm, rs)
        for placement in PLACEMENTS
        for tr, dm in _ROUTING_SYNC
        for rs in [False, True]
    ]
    for s in T_FIG8:
        assert s in cfgs
    # Fully static schedule (5th element): qubit i keeps factory i, row-by-row
    # masked routing, trivial return, no check-stage redistribution.
    cfgs += [(placement, True, False, False, "static_schedule") for placement in PLACEMENTS]
    # Figure 8 strategies with the distance-only teleportation matching.
    cfgs += [(*s, "distance_matching") for s in T_FIG8]
    # FT-Weave stage compilation as plotted in the split figure 8, both layouts.
    for placement in PLACEMENTS:
        c = (placement, True, False, False, "distance_matching")
        if c not in cfgs:
            cfgs.append(c)
        # Quadratic-penalty matching cost without the refinement.
        cfgs.append((placement, True, False, False, "quadratic_matching"))
    # Resource rematerialization (``rematerialize``) on every dynamic setting.
    cfgs += [(*s, "rematerialize") for s in cfgs if len(s) == 4]
    return cfgs


def _tfim_dt() -> float:
    from src.error_model import PhysicalErrorModel

    p_ph = PhysicalErrorModel("lookahead").get_error_rate("p_ph")
    l1, alpha, omega = 1, 2, 1
    return l1 * alpha * p_ph / omega


def _run_star(task):
    cfg, n_cols, n_rows, n_aods, trial = task
    placement, lookahead, tr, skip, dm, parallel, method, allocation = cfg
    from src.star.config import update_config
    from src.star.tfim_star import generate_one_layer_2d_tfim_circuit_star

    from src.routing_aware_matching import set_teleport_assignment

    set_teleport_assignment(
        {
            "dynamic_distance_matching": "distance",
            "dynamic_quadratic_matching": "quadratic",
        }.get(allocation, "refined")
    )
    update_config(
        LOGICAL_SE_INTERVAL=LOGICAL_SE_INTERVAL,
        SUCCESS_RATE_AWARE_ALLOCATION=allocation != "dynamic_uniform",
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
    elif allocation == "static_schedule":
        config["static_schedule"] = True
    _, _, rows = generate_one_layer_2d_tfim_circuit_star(
        n_qubits=n_cols * n_rows,
        qubit_layout=(n_rows, n_cols),
        placement=placement,
        J=1.0,
        h=1.0,
        dt=_tfim_dt(),
        code_distance=CODE_DISTANCE,
        config=config,
        parallel_execution=parallel,
        analyze_result=True,
    )
    for r in rows:
        r["tmr_assignment_method"] = method  # src hard-codes "matching"
    return "star", task, rows


def _run_t(task):
    cfg, n_cols, n_rows, n_aods, trial = task
    placement, tr, dm, rs = cfg[:4]
    from src.ds import get_microarchitecture
    from src.t_cultivation.config import update_config
    from src.t_cultivation.tfim_t import (
        generate_one_layer_2d_tfim_circuit_t_cultivation,
    )

    update_config(
        STAGE_2_FIDELITY_TARGET=T_FIDELITY_TARGET,
        FACTORY_PHYSICAL_SIZE=T_FACTORY_PHYSICAL_SIZE,
        STAGE_1_RESOURCE_UNITS=1,
        LOGICAL_SE_INTERVAL=LOGICAL_SE_INTERVAL,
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
        "epsilon": EPSILON,
        "trivial_return": tr,
        "decompose_move": dm,
        "redistribute_stage1_success": rs,
    }
    from src.routing_aware_matching import set_teleport_assignment

    variant = cfg[4] if len(cfg) > 4 else ""
    set_teleport_assignment(
        {"distance_matching": "distance", "quadratic_matching": "quadratic"}.get(variant, "refined")
    )
    if variant == "static_schedule":
        config["static_schedule"] = True
    elif variant == "rematerialize":
        config["rematerialize"] = True
    _, _, rows = generate_one_layer_2d_tfim_circuit_t_cultivation(
        n_qubits=n_qubits,
        qubit_layout=(n_rows, n_cols),
        placement=placement,
        J=1.0,
        h=1.0,
        dt=_tfim_dt(),
        code_distance=CODE_DISTANCE,
        config=config,
        analyze_result=True,
        logic_qubit_locations=lq,
        magic_state_locations=ms,
    )
    for r in rows:
        r["trial"] = trial
        r["code_distance"] = CODE_DISTANCE
        r["fidelity_target"] = T_FIDELITY_TARGET
        r["factory_physical_size"] = T_FACTORY_PHYSICAL_SIZE
    return "t_cultivation", task, rows


def _run(arch_task):
    """Compile one trial. A compile that raises inside ``src`` is reported as a
    failure (rows = error string) instead of aborting the sweep."""
    import contextlib
    import io

    arch, task = arch_task
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return _run_star(task) if arch == "star" else _run_t(task)
    except Exception as exc:  # noqa: BLE001
        return arch, task, f"{type(exc).__name__}: {exc}"


def _fsum(rows, key):
    return float(sum(float(r.get(key) or 0.0) for r in rows))


RAW_FIELDS = [
    "architecture",
    "placement",
    "execution_policy",
    "prepare_lookahead_angles",
    "consider_skip_rus",
    "trivial_return",
    "decompose_move",
    "tmr_assignment_method",
    "factory_allocation",
    "redistribute_stage1_success",
    "code_distance",
    "n_qubits",
    "n_aods",
    "trial",
    "seed",
    "total_qec_cycles",
    "forward_move_cycles",
    "return_move_cycles",
    "preparation_cycles",
    "teleportation_cnot_cycles",
    "n_teleportation_cnot",
    "n_preparation_attempts",
    "n_rz_rounds",
    "status",
]

def _raw_row(arch, task, rows) -> dict:
    cfg, n_cols, n_rows, n_aods, trial = task
    status = "ok"
    if isinstance(rows, str):  # compile raised; keep the row, leave metrics empty
        status, rows = rows, []
    base = {
        "status": status,
        "architecture": arch,
        "code_distance": CODE_DISTANCE,
        "n_qubits": n_cols * n_rows,
        "n_aods": n_aods,
        "trial": trial,
        "seed": 42 + trial,
        "total_qec_cycles": _fsum(rows, "total_time") if rows else "",
        "forward_move_cycles": _fsum(rows, "movement_time"),
        "return_move_cycles": _fsum(rows, "return_movement_time"),
        "teleportation_cnot_cycles": _fsum(rows, "RUS_round"),
        "n_teleportation_cnot": int(_fsum(rows, "n_cnot")),
        "n_rz_rounds": len(rows),
    }
    if arch == "star":
        placement, lookahead, tr, skip, dm, parallel, method, allocation = cfg
        base.update(
            placement=placement,
            execution_policy="asynchronous" if parallel else "synchronous",
            prepare_lookahead_angles=lookahead,
            consider_skip_rus=skip,
            trivial_return=tr,
            decompose_move=dm,
            tmr_assignment_method=method,
            factory_allocation=allocation,
            redistribute_stage1_success="",
            preparation_cycles=_fsum(rows, "TMR_round"),
            n_preparation_attempts=int(_fsum(rows, "tmr_total")),
        )
    else:
        placement, tr, dm, rs = cfg[:4]
        base.update(
            placement=placement,
            execution_policy="synchronous",
            prepare_lookahead_angles="",
            consider_skip_rus="",
            trivial_return=tr,
            decompose_move=dm,
            tmr_assignment_method="",
            factory_allocation=cfg[4] if len(cfg) > 4 else "",
            redistribute_stage1_success=rs,
            preparation_cycles=_fsum(rows, "stage1_time")
            + _fsum(rows, "stage2_time"),
            n_preparation_attempts=int(_fsum(rows, "tmr_total")),
        )
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep the trials already in the raw CSV and run only the missing ones.",
    )
    parser.add_argument(
        "--rerun",
        choices=["star", "t_cultivation"],
        help="With --resume, discard the kept trials of this architecture.",
    )
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    tasks = []
    for arch, cfgs in (("star", star_configs()), ("t_cultivation", t_configs())):
        for cfg in cfgs:
            for n_cols, n_rows in QUBIT_LAYOUTS:
                for n_aods in N_AODS:
                    for trial in range(args.trials):
                        tasks.append((arch, (cfg, n_cols, n_rows, n_aods, trial)))
    raw_path = os.path.join(OUT_DIR, "raw_per_trial_qec_cycles.csv")
    key_fields = RAW_FIELDS[: RAW_FIELDS.index("seed")]

    def key_of(row: dict) -> tuple:
        return tuple(str(row[k]) for k in key_fields)

    done: dict[tuple, dict] = {}
    if args.resume and os.path.exists(raw_path):
        with open(raw_path, newline="") as f:
            for row in csv.DictReader(f):
                if "factory_allocation" not in row:
                    row["factory_allocation"] = (
                        "dynamic" if row["architecture"] == "star" else ""
                    )
                if row["status"] == "ok" and row["architecture"] != args.rerun:
                    done[key_of(row)] = row
    todo = [t for t in tasks if key_of(_raw_row(*t, [])) not in done]
    print(
        f"{len(todo)} compiles on {args.workers} workers "
        f"({len(tasks) - len(todo)} kept from {raw_path})",
        flush=True,
    )

    results: dict[tuple, list[dict]] = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (arch, task, rows) in enumerate(pool.map(_run, todo, chunksize=8)):
            results[(arch, task)] = rows
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)

    failed = [k for k, v in results.items() if isinstance(v, str)]
    print(f"{len(failed)} of {len(todo)} compiles failed", flush=True)
    with open(raw_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        w.writeheader()
        for arch, task in tasks:
            if (arch, task) in results:
                w.writerow(_raw_row(arch, task, results[(arch, task)]))
            else:
                w.writerow(done[key_of(_raw_row(arch, task, []))])

    print(f"done in {time.time() - t0:.0f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
