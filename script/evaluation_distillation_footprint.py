"""Architecture study: T throughput of 15-to-1 variants on the same footprint.

A footprint of ``N`` logical patches is divided between distillation factories
and resource patches (noisy T / S generation):

* ``16patch x k`` - ``k`` sixteen-patch factories (fifteen measured patches
  plus the output; all fifteen rotations in one T layer) and ``N - 16 k``
  resource patches, for every ``k`` that leaves at least one;
* ``5patch x k`` - ``k`` five-patch factories (rotations spread over three T
  layers) and ``N - 5 k`` resource patches, for ``k = 1, 2, 3``.

Every machine runs the full FT-Weave scheduling (real-time control, merged SE,
routing optimization), with the factories in lockstep and asynchronous, on the
same workload: ``--workload`` output T states (12 by default), split evenly
over its factories. The average T production time (a factory's last delivery
divided by its number of deliveries, averaged over the factories and shared
between them) gives the cycles per T state, the throughput and the space-time
cost per T state, which are compared with ``theoretical_bound`` (no movement, no
waiting, no discarded state).

    uv run script/evaluation_distillation_footprint.py

Outputs (``output/evaluation/distillation/``):

``footprint_raw.csv``      one row per (machine, execution, n_aods, trial)
``footprint_summary.csv``  mean / 95% CI, the bound and the gap per machine
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _path in (_REPO_ROOT, os.path.dirname(__file__)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from evaluation_distillation_star import (  # noqa: E402
    PREPARATION_SUCCESS_RATE,
    SETTINGS,
    TELEPORTATION_SUCCESS_RATE,
    distillation_model,
    mean_ci,
    parallel_map,
    run,
)
from src.distillation import (  # noqa: E402
    PROTOCOL_PATHS,
    load_protocol,
    theoretical_bound,
)

OUT_DIR = "output/evaluation/distillation"
EXECUTIONS = {"sync": "+ Routing opt.", "async": "+ Async factories"}
KEY_FIELDS = ["footprint", "variant", "n_factories", "n_resource_patches", "n_aods", "execution"]
METRICS = ["total_time", "cycles_per_output", "throughput", "spacetime_per_output"]


def machines(footprints, max_five_patch_factories):
    """(footprint, variant, protocol key, factories, resource patches)."""
    for footprint in footprints:
        for k in range(1, footprint // 16 + 1):
            if footprint - 16 * k > 0:
                yield footprint, f"16patch x{k}", "16patch", k, footprint - 16 * k
        for k in range(1, max_five_patch_factories + 1):
            if footprint - 5 * k > 0:
                yield footprint, f"5patch x{k}", "5patch", k, footprint - 5 * k


def _run_case(task) -> list[dict]:
    """All trials of one machine, execution and AOD count."""
    (footprint, variant, key, k, patches, execution, n_aods,
     workload, trials, code_distance, layout) = task  # fmt: skip
    protocol = load_protocol(PROTOCOL_PATHS[key])
    rows = []
    with distillation_model(code_distance):
        for trial in range(trials):
            _, profile = run(
                protocol,
                SETTINGS[EXECUTIONS[execution]],
                code_distance=code_distance,
                n_aods=n_aods,
                rng=np.random.default_rng(42 + trial),
                n_factories=k,
                n_resource_patches=patches,
                layout=layout,
                repeats=workload // k,
            )
            assert profile["footprint"] == footprint
            assert profile["n_outputs"] == workload
            # Average T production time of the machine: the factories' mean
            # time per delivered T state, shared between the k factories.
            cycles = profile["mean_production_time"] / k
            rows.append(
                {
                    "footprint": footprint,
                    "variant": variant,
                    "n_factories": k,
                    "n_resource_patches": patches,
                    "n_aods": n_aods,
                    "execution": execution,
                    "workload": workload,
                    "trial": trial,
                    "seed": 42 + trial,
                    "total_time": profile["total_time"],
                    "cycles_per_output": cycles,
                    "throughput": 1 / cycles,
                    "spacetime_per_output": footprint * cycles,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--workload", type=int, default=12, help="output T states")
    parser.add_argument("--footprints", type=int, nargs="+", default=[20, 25, 30, 32, 40])
    parser.add_argument("--max-factories", type=int, default=3)
    parser.add_argument("--n-aods", type=int, nargs="+", default=[1, 2])
    parser.add_argument(
        "--executions", nargs="+", choices=list(EXECUTIONS), default=list(EXECUTIONS)
    )
    parser.add_argument("--code-distance", type=int, default=9)
    parser.add_argument("--layout", default="alternating")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    protocols = {key: load_protocol(path) for key, path in PROTOCOL_PATHS.items()}
    tasks, bounds = [], {}
    for footprint, variant, key, k, patches in machines(
        args.footprints, args.max_factories
    ):
        if args.workload % k:
            raise SystemExit(f"--workload must be a multiple of {k} factories")
        bounds[(footprint, variant)] = theoretical_bound(
            protocols[key],
            k,
            patches,
            preparation_success=PREPARATION_SUCCESS_RATE,
            teleportation_success=TELEPORTATION_SUCCESS_RATE,
        )
        for execution in args.executions:
            if execution == "async" and k == 1:
                continue  # one factory: nothing to desynchronize
            for n_aods in args.n_aods:
                tasks.append(
                    (footprint, variant, key, k, patches, execution, n_aods,
                     args.workload, args.trials, args.code_distance, args.layout)
                )  # fmt: skip
    rows = [row for case in parallel_map(_run_case, tasks, args.workers) for row in case]

    os.makedirs(OUT_DIR, exist_ok=True)
    raw_path = os.path.join(OUT_DIR, "footprint_raw.csv")
    with open(raw_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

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
        bound = bounds[(entry["footprint"], entry["variant"])]
        entry.update(
            bound_generation_limit=bound["generation_limit"],
            bound_circuit_limit=bound["circuit_limit"],
            bound_cycles_per_output=bound["cycles_per_attempt"] / entry["n_factories"],
            bound_throughput=bound["throughput"],
            bound_spacetime_per_output=bound["spacetime_per_output"],
            gap=entry["spacetime_per_output_mean"] / bound["spacetime_per_output"],
        )
        summary.append(entry)
    summary_path = os.path.join(OUT_DIR, "footprint_summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    print(
        f"Space-time cost per output T state, patch x QEC cycles "
        f"(d = {args.code_distance}, {args.trials} trials, {args.workload} T states)"
    )
    for n_aods in args.n_aods:
        print(f"\n{n_aods} AOD")
        print(
            f"{'footprint':>9} {'machine':<12}{'resource':>9}{'execution':>10}"
            f"{'cycles/T':>10}{'T/kcycle':>10}{'space-time':>12}{'bound':>9}{'gap':>7}"
        )
        for e in summary:
            if e["n_aods"] != n_aods:
                continue
            print(
                f"{e['footprint']:>9} {e['variant']:<12}{e['n_resource_patches']:>9}"
                f"{e['execution']:>10}"
                f"{e['cycles_per_output_mean']:>10.1f}"
                f"{1000 * e['throughput_mean']:>10.1f}"
                f"{e['spacetime_per_output_mean']:>12.0f}"
                f"{e['bound_spacetime_per_output']:>9.0f}{e['gap']:>7.2f}"
            )
    print(f"\n{raw_path}\n{summary_path}")


if __name__ == "__main__":
    main()
