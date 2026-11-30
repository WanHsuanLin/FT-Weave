"""Run the two official evaluation sweeps in parallel.

Produces the same CSVs as::

    uv run script/evaluation_fidelity_star.py --trials N
    uv run script/evaluation_fidelity_t_cultivation.py --trials N

by calling the *unmodified* ``run_evaluation_star`` /
``run_evaluation_t_cultivation`` on shards of the sweep (one code distance and
one problem size each) in separate processes, then concatenating the shard
CSVs in the order of the sequential sweep. Each compile is seeded by
``42 + trial`` only, so the result does not depend on the sharding.

``raw_fidelity_results.csv`` (the deterministic physical baseline) is left
untouched.

    uv run script/revision/run_official_sweeps_parallel.py --trials 30
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

REL_OUT = "output/evaluation/fidelity"
STAR_FILES = ["star_fidelity_results.csv", "star_full_trotter_profiling_results.csv"]
T_FILES = [
    "t_cultivation_fidelity_results.csv",
    "t_cultivation_fidelity_profiling_results.csv",
]


def _tfim(n_trotter_from_dt: bool):
    from src.error_model import PhysicalErrorModel

    pem = PhysicalErrorModel("lookahead")
    dt = 1 * 2 * pem.get_error_rate("p_ph") / 1
    return pem, [(1.0, 1.0, dt, int((10 / 1.0) / dt) if n_trotter_from_dt else 1)]


def _star_shard(args):
    workdir, code_distance, layout, trials = args
    os.makedirs(workdir, exist_ok=True)
    os.chdir(workdir)
    import script.evaluation_fidelity_star as m
    from src.error_model import LogicalErrorModel

    pem, tfim = _tfim(True)
    with contextlib.redirect_stdout(io.StringIO()):
        m.run_evaluation_star(
            params={
                "qubit_layout": [layout],
                "tfim": tfim,
                "n_aods": m.N_AODS,
                "settings": m.SETTINGS,
                "trials_per_config": trials,
                "logical_se_interval": m.LOGICAL_SE_INTERVAL,
            },
            logical_error_models=[
                LogicalErrorModel(physical_model=pem, code_distance=code_distance)
            ],
            analyze_result=True,
        )
    return workdir


def _t_shard(args):
    workdir, placement, setting_idx, layout, trials = args
    os.makedirs(workdir, exist_ok=True)
    os.chdir(workdir)
    import script.evaluation_fidelity_t_cultivation as m

    pem, tfim = _tfim(False)
    t_settings = [
        m.TSetting(fidelity_target=1e-8, factory_physical_size=2, distance=7),
        m.TSetting(fidelity_target=1e-8, factory_physical_size=2, distance=9),
        m.TSetting(fidelity_target=1e-8, factory_physical_size=4, distance=13),
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        m.run_evaluation_t_cultivation(
            params={
                "qubit_layout": [layout],
                "tfim": tfim,
                "epsilon": m.EPSILON,
                "logical_se_interval": m.LOGICAL_SE_INTERVAL,
                "settings": [t_settings[setting_idx]],
                "n_aods": m.N_AODS,
                "trials_per_config": trials,
                "placement_methods": [placement],
                "compile_settings": [
                    e[1:] for e in m.ABLATION_GRID if e[0] == placement
                ],
            },
            physical_error_model=pem,
            analyze_result=True,
            verbose=False,
        )
    return workdir


def _run(job):
    kind, args = job
    return (_star_shard if kind == "star" else _t_shard)(args)


def _concat(shard_dirs: list[str], name: str, dest_dir: str) -> int:
    n = 0
    with open(os.path.join(dest_dir, name), "w", newline="") as out:
        for i, d in enumerate(shard_dirs):
            with open(os.path.join(d, REL_OUT, name), newline="") as f:
                header = f.readline()
                if i == 0:
                    out.write(header)
                for line in f:
                    out.write(line)
                    n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    parser.add_argument(
        "--only",
        choices=["star", "t_cultivation"],
        help="Run only this architecture's sweep; leave the other CSVs untouched.",
    )
    parser.add_argument(
        "--out-dir",
        default=REL_OUT,
        help="Directory (relative to the repository root) for the result CSVs.",
    )
    parser.add_argument(
        "--star-code-distances",
        type=int,
        nargs="+",
        default=None,
        help="Restrict the STAR sweep to these code distances.",
    )
    args = parser.parse_args()

    import script.evaluation_fidelity_star as ms
    import script.evaluation_fidelity_t_cultivation as mt

    dest = os.path.join(_REPO_ROOT, args.out_dir)
    os.makedirs(dest, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="ftweave_sweep_")
    star_jobs, t_jobs = [], []
    # Sequential STAR order: code distance -> layout -> n_aods -> setting -> trial.
    for d in args.star_code_distances or ms.CODE_DISTANCES:
        for layout in ms.QUBIT_LAYOUTS:
            w = os.path.join(tmp, f"star_{len(star_jobs):03d}")
            star_jobs.append(("star", (w, d, layout, args.trials)))
    # Sequential T order: placement -> cultivation setting -> layout -> ...
    for placement in sorted({e[0] for e in mt.ABLATION_GRID}):
        for si in range(3):
            for layout in mt.QUBIT_LAYOUTS:
                w = os.path.join(tmp, f"t_{len(t_jobs):03d}")
                t_jobs.append(
                    ("t", (w, placement, si, layout, args.trials))
                )

    if args.only == "star":
        t_jobs = []
    elif args.only == "t_cultivation":
        star_jobs = []
    jobs = star_jobs + t_jobs
    # Largest problems first so the pool stays balanced.
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i][1][-3][0])
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_run, jobs[i]) for i in order]
        for k, fut in enumerate(futures):
            fut.result()
            print(f"  shard {k + 1}/{len(jobs)} done  {time.time() - t0:.0f}s", flush=True)

    for name in STAR_FILES if star_jobs else []:
        n = _concat([j[1][0] for j in star_jobs], name, dest)
        print(f"{name}: {n} rows")
    for name in T_FILES if t_jobs else []:
        n = _concat([j[1][0] for j in t_jobs], name, dest)
        print(f"{name}: {n} rows")
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
