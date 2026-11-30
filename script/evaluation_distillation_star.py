"""Ablation of the surface-code 15-to-1 (five-patch) factory on the STAR backend.

``n`` factories share ``5 n`` resource patches that generate the noisy T states;
a failed T teleportation is corrected by a transversal S, which takes one more
QEC cycle (its own SE round). The factory circuit
(``src/distillation/15-to-1-5patch.json``) is three ``Rz(pi/4)`` layers on five
patches separated by CNOT layers with the static routing of the protocol; the
first of them acts on fresh patches and is a direct injection (no
teleportation). See
``src/distillation/scheduler.py`` for the machine model.

    Static schedule    fixed resource patch per lane patch, row-by-row moves,
                       resource states invoked on demand, SE dispatched
                       independently
    FT-Weave           real-time control: patches re-allocated every round and
                       prepared ahead during the CNOT layers; vanilla
                       scheduling (static-circuit SE and magic-generation SE
                       dispatched independently, so their epochs queue)
    + SE merging       advanced scheduling: non-SE work is drained and the SE
                       owed by both sides runs as one epoch
    + Routing opt.     optimized, decomposed return moves
    + Async factories  a factory that finishes its T layer proceeds to its
                       CNOT layers without waiting for the others

Two architectures are compared: ``alternating`` (resource rows interleaved with
the lanes) and ``split`` (lanes in one region, resource patches in another).

Model: preparation succeeds with probability 0.5, a teleportation needs the
next correction with probability 0.5, moves use the kinematic transport model.
Per trial the RNG is ``numpy.random.default_rng(42 + trial)``.

    uv run script/evaluation_distillation_star.py

Outputs (``output/evaluation/distillation/``):

``star_15_to_1_raw.csv``      one row per (layout, setting, n, n_aods, trial)

The mean and 95% CI per (layout, setting, n, n_aods) are printed.

The workload is ``k n`` output T states, ``k = 1 .. 4`` consecutive attempts of
each of the ``n`` factories. The reported metric is ``mean_production_time``:
the time a factory takes per T state it delivers (its last delivery divided by
its ``k`` deliveries), averaged over the ``n`` factories. (``total_time``, the
time the last T state is delivered, and ``mean_lane_time``, the mean time of a
factory's first delivery, are kept in the CSVs.)
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.distillation import LAYOUTS, load_protocol, simulate_factories  # noqa: E402
from src.ds import set_transport_model  # noqa: E402
from src.star.config import get_config, update_config  # noqa: E402

OUT_DIR = "output/evaluation/distillation"
PREPARATION_SUCCESS_RATE = 0.5
TELEPORTATION_SUCCESS_RATE = 0.5

# label -> options of ``simulate_factories``
SETTINGS = {
    "Static schedule": dict(
        static_schedule=True, prepare_ahead=False, merge_se=False,
        trivial_return=True, decompose_move=False, lane_sync=True,
    ),
    "FT-Weave": dict(
        static_schedule=False, prepare_ahead=True, merge_se=False,
        trivial_return=True, decompose_move=False, lane_sync=True,
    ),
    "+ SE merging": dict(
        static_schedule=False, prepare_ahead=True, merge_se=True,
        trivial_return=True, decompose_move=False, lane_sync=True,
    ),
    "+ Routing opt.": dict(
        static_schedule=False, prepare_ahead=True, merge_se=True,
        trivial_return=False, decompose_move=True, lane_sync=True,
    ),
    "+ Async factories": dict(
        static_schedule=False, prepare_ahead=True, merge_se=True,
        trivial_return=False, decompose_move=True, lane_sync=False,
    ),
}  # fmt: skip
OPTION_FIELDS = list(next(iter(SETTINGS.values())))

_MODEL_KEYS = ("TMR_SUCCESS_RATE_OVERRIDE", "TELEPORTATION_SUCCESS_RATE")


@contextlib.contextmanager
def distillation_model(code_distance: int, transport: str = "kinematic"):
    """Model of the distillation evaluation; restores the previous one on exit."""
    saved = get_config()
    update_config(
        TMR_SUCCESS_RATE_OVERRIDE=PREPARATION_SUCCESS_RATE,
        TELEPORTATION_SUCCESS_RATE=TELEPORTATION_SUCCESS_RATE,
    )
    try:
        yield set_transport_model(transport, code_distance=code_distance)
    finally:
        set_transport_model("linear")
        update_config(**{key: saved[key] for key in _MODEL_KEYS})


def run(protocol, options: dict, **machine):
    """``simulate_factories`` with the executor's prints silenced."""
    with contextlib.redirect_stdout(io.StringIO()):
        return simulate_factories(protocol, **options, **machine)


METRICS = [
    "mean_production_time",
    "total_time",
    "mean_lane_time",
    "cycles_per_attempt",
    "rz_layer_time",
    "cnot_layer_time",
    "preparation_time",
    "magic_move_time",
    "magic_return_move_time",
    "routed_move_time",
    "n_se_epochs",
    "n_preparation_attempts",
    "n_t_preparations",
    "n_s_corrections",
    "n_teleportations",
    "n_logical_se",
]
KEY_FIELDS = [
    "layout",
    "setting",
    "n_factories",
    "n_resource_patches",
    "n_aods",
    "n_outputs",
]
RAW_FIELDS = KEY_FIELDS + OPTION_FIELDS + ["code_distance", "trial", "seed"] + METRICS


def mean_ci(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return float(values.mean()), float(half)


def summarize(rows: list[dict]) -> list[dict]:
    cases: dict[tuple, list[dict]] = {}
    for row in rows:
        cases.setdefault(tuple(row[k] for k in KEY_FIELDS), []).append(row)
    summary = []
    for key, sel in cases.items():
        entry = dict(zip(KEY_FIELDS, key), n_trials=len(sel))
        for metric in METRICS:
            entry[f"{metric}_mean"], entry[f"{metric}_ci95"] = mean_ci(
                [r[metric] for r in sel]
            )
        summary.append(entry)
    # Speedups compare the average T production time, same machine and
    # workload.
    lookup = {tuple(e[k] for k in KEY_FIELDS): e for e in summary}
    for entry in summary:
        for label, name in (("Static schedule", "static"), ("FT-Weave", "ft_weave")):
            ref = lookup[(entry["layout"], label, *[entry[k] for k in KEY_FIELDS[2:]])]
            entry[f"speedup_vs_{name}"] = (
                ref["mean_production_time_mean"] / entry["mean_production_time_mean"]
            )
    return summary


def parallel_map(function, tasks, workers: int):
    """``function`` over ``tasks`` in worker processes, in task order."""
    if workers <= 1:
        return [function(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, tasks))


def _run_case(task) -> list[dict]:
    """All trials of one (layout, setting, n, n_aods, attempts) case."""
    layout, label, n, n_aods, attempts, trials, code_distance, transport = task
    protocol = load_protocol()
    options = SETTINGS[label]
    rows = []
    with distillation_model(code_distance, transport):
        for trial in range(trials):
            _, profile = run(
                protocol,
                options,
                code_distance=code_distance,
                n_aods=n_aods,
                rng=np.random.default_rng(42 + trial),
                n_factories=n,
                layout=layout,
                repeats=attempts,
            )
            rows.append(
                {
                    "layout": layout,
                    "setting": label,
                    "n_factories": n,
                    "n_resource_patches": n * protocol.n_blocks,
                    "n_aods": n_aods,
                    "n_outputs": n * attempts,
                    **options,
                    "code_distance": code_distance,
                    "trial": trial,
                    "seed": 42 + trial,
                    **{m: profile[m] for m in METRICS},
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--code-distance", type=int, default=9)
    parser.add_argument("--factories", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument(
        "--attempts",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4],
        help="attempts per factory: the workload is attempts x factories T states",
    )
    parser.add_argument("--n-aods", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS, default=list(LAYOUTS))
    parser.add_argument(
        "--transport", choices=["kinematic", "linear"], default="kinematic"
    )
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    protocol = load_protocol()
    print(f"{protocol.name}: {protocol.n_blocks} patches, {protocol.n_rotations} T")
    tasks = [
        (layout, label, n, n_aods, attempts, args.trials, args.code_distance, args.transport)
        for layout in args.layouts
        for label in SETTINGS
        for n in args.factories
        for n_aods in args.n_aods
        for attempts in args.attempts
    ]
    rows = [row for case in parallel_map(_run_case, tasks, args.workers) for row in case]

    os.makedirs(OUT_DIR, exist_ok=True)
    raw_path = os.path.join(OUT_DIR, "star_15_to_1_raw.csv")
    with open(raw_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)

    print(
        "\nAverage T production time, QEC cycles per T state "
        f"(d = {args.code_distance}, {args.trials} trials)"
    )
    lookup = {tuple(e[k] for k in KEY_FIELDS): e for e in summary}
    for layout in args.layouts:
        for n_aods in args.n_aods:
            for n in args.factories:
                print(f"\n{layout} layout, {n_aods} AOD, n = {n} factories")
                cols = "".join(f"{f'{k * n} T':>16}" for k in args.attempts)
                print(f"{'setting':<20}{cols}")
                for label in SETTINGS:
                    cells = ""
                    for k in args.attempts:
                        e = lookup[(layout, label, n, n * protocol.n_blocks, n_aods, k * n)]
                        cell = (
                            f"{e['mean_production_time_mean']:.1f} "
                            f"±{e['mean_production_time_ci95']:.1f}"
                        )
                        cells += f"{cell:>16}"
                    print(f"{label:<20}{cells}")
    print(f"\n{raw_path}")


if __name__ == "__main__":
    main()
