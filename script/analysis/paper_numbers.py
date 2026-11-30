"""Numbers quoted in the revised manuscript (d = 9, linear transport, 30 seeds).

Reads ``output/evaluation/ablation/raw_per_trial_qec_cycles.csv``
(``script/evaluation_ablation.py``) and, for the ``nonuniform_*`` groups (the
random-coefficient TFIM of figure 13, one and three AODs), the two files of
``output/evaluation/nonuniform/`` (``script/evaluation_nonuniform.py``). Writes
``output/analysis/paper_numbers.csv``.

A reduction is ``1 - mean(treatment) / mean(baseline)`` for one problem size
and AOD count. "All sizes" is the mean of the per-size reductions over 16, 36,
64 and 100 logical qubits. Intervals are 95% bootstrap percentiles (10,000
resamples of the trials within each size). Speedup = 1 / (1 - reduction).

    uv run script/analysis/paper_numbers.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

DATA_DIR = "output/analysis"
SIZES = (16, 36, 64, 100)
N_BOOT = 10_000
SEP, INT = "seperate_region_row", "col_based"

# STAR: (placement, policy, lookahead, skip_rus, trivial_return, decompose_move, allocation)
S = {
    # "stage" is FT-Weave stage compilation without protocol-specific techniques
    # (the bar labelled FT-Weave in figure 8); "full" adds all of them.
    "static": lambda pl: (pl, "synchronous", False, 0, True, False, "static_schedule"),
    "stage": lambda pl: (pl, "synchronous", False, 0, True, False, "dynamic_distance_matching"),
    # stage compilation with the quadratic-penalty matching cost only
    "stage_quad": lambda pl: (pl, "synchronous", False, 0, True, False, "dynamic_quadratic_matching"),
    # stage compilation with the routing-aware teleportation assignment
    # (quadratic-penalty matching cost followed by the refinement)
    "stage_ra": lambda pl: (pl, "synchronous", False, 0, True, False, "dynamic"),
    "return_opt": lambda pl: (pl, "synchronous", False, 0, False, False, "dynamic"),
    "routing": lambda pl: (pl, "synchronous", False, 0, False, True, "dynamic"),
    "remat_no_decomp": lambda pl: (pl, "synchronous", False, 2, False, False, "dynamic"),
    "full": lambda pl: (pl, "synchronous", False, 2, False, True, "dynamic"),
    "lookahead": lambda pl: (pl, "synchronous", True, 2, False, True, "dynamic"),
    "async": lambda pl: (pl, "asynchronous", False, 2, False, False, "dynamic"),
}
# T: (placement, trivial_return, decompose_move, redistribute, variant)
T = {
    "static": lambda pl: (pl, True, False, False, "static_schedule"),
    "stage": lambda pl: (pl, True, False, False, "distance_matching"),
    "stage_quad": lambda pl: (pl, True, False, False, "quadratic_matching"),
    "stage_ra": lambda pl: (pl, True, False, False, ""),
    "routing": lambda pl: (pl, False, True, False, ""),
    "remat": lambda pl: (pl, False, True, False, "rematerialize"),
    "redist": lambda pl: (pl, False, True, True, ""),
    "full": lambda pl: (pl, False, True, True, "rematerialize"),
}
STAR_KEYS = ["placement", "execution_policy", "prepare_lookahead_angles", "consider_skip_rus",
             "trivial_return", "decompose_move", "factory_allocation"]
T_KEYS = ["placement", "trivial_return", "decompose_move", "redistribute_stage1_success",
          "factory_allocation"]


class Data:
    def __init__(self, paths=("output/evaluation/ablation/raw_per_trial_qec_cycles.csv",)) -> None:
        raw = pd.concat([pd.read_csv(path, low_memory=False) for path in paths])
        raw = raw[(raw["status"] == "ok") & (raw["code_distance"] == 9)].copy()
        raw["factory_allocation"] = raw["factory_allocation"].fillna("")
        star = raw[(raw["architecture"] == "star") & raw["tmr_assignment_method"].isin(["matching", "fixed"])]
        self.frames = {"star": (star, STAR_KEYS), "t": (raw[raw["architecture"] == "t_cultivation"], T_KEYS)}
        self.cache: dict = {}

    def trials(self, arch: str, cfg: tuple, n: int, aods: int) -> np.ndarray:
        key = (arch, cfg, n, aods)
        if key not in self.cache:
            df, keys = self.frames[arch]
            mask = (df["n_qubits"] == n) & (df["n_aods"] == aods)
            for k, v in zip(keys, cfg):
                mask &= df[k] == v
            vals = df.loc[mask, "total_qec_cycles"].to_numpy(float)
            if len(vals) != 30:
                raise SystemExit(f"{key}: {len(vals)} trials")
            self.cache[key] = vals
        return self.cache[key]


def reduction(data: Data, arch: str, base: tuple, treat: tuple, aods_b: int, aods_t: int,
              sizes=SIZES, rng=None) -> tuple[float, float, float, float, float]:
    """(reduction, ci_lo, ci_hi, baseline mean, treatment mean), averaged over ``sizes``."""
    rng = rng or np.random.default_rng(0)
    point, boot, mb, mt = [], [], [], []
    for n in sizes:
        b, t = data.trials(arch, base, n, aods_b), data.trials(arch, treat, n, aods_t)
        point.append(1 - t.mean() / b.mean())
        bb = b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(axis=1)
        tt = t[rng.integers(0, len(t), (N_BOOT, len(t)))].mean(axis=1)
        boot.append(1 - tt / bb)
        mb.append(b.mean()); mt.append(t.mean())
    boot = np.mean(boot, axis=0)
    return (float(np.mean(point)), *np.percentile(boot, [2.5, 97.5]), float(np.mean(mb)), float(np.mean(mt)))


def main() -> None:
    data = Data()
    nonuniform = Data(("output/evaluation/nonuniform/raw_per_trial_qec_cycles.csv",
                       "output/evaluation/nonuniform/t_cultivation_raw_per_trial_qec_cycles.csv"))
    rows = []

    def add(group, arch, label, base, treat, aods_b, aods_t=None, sizes=SIZES, size_label="all sizes",
            source=None):
        aods_t = aods_b if aods_t is None else aods_t
        r, lo, hi, mb, mt = reduction(source or data, arch, base, treat, aods_b, aods_t, sizes)
        rows.append(dict(group=group, architecture=arch, comparison=label, sizes=size_label,
                         baseline_n_aods=aods_b, treatment_n_aods=aods_t,
                         baseline_mean_qec_cycles=round(mb, 1), treatment_mean_qec_cycles=round(mt, 1),
                         reduction_pct=round(100 * r, 1), reduction_ci95_lo=round(100 * lo, 1),
                         reduction_ci95_hi=round(100 * hi, 1), speedup=round(1 / (1 - r), 2),
                         speedup_ci95_lo=round(1 / (1 - lo), 2), speedup_ci95_hi=round(1 / (1 - hi), 2)))

    def both(group, arch, label, base, treat, aods_list=(1, 2, 3, 5), each_size=False):
        for a in aods_list:
            add(group, arch, label, base, treat, a)
            for n in (SIZES if each_size else (100, 16)):
                add(group, arch, label, base, treat, a, sizes=(n,), size_label=str(n))

    for arch, C in (("star", S), ("t", T)):
        # Headline: static baseline on the separate-region layout -> full FT-Weave on interleaved.
        both("headline", arch, "static (separate) -> full configuration (interleaved)", C["static"](SEP), C["full"](INT))
        for a in (1, 2, 3, 5):
            for n in SIZES:
                add("headline_grid", arch, "static (separate) -> full configuration (interleaved)",
                    C["static"](SEP), C["full"](INT), a, sizes=(n,), size_label=str(n))
        # Layout alone, strategy fixed.
        for name in ("static", "stage", "full"):
            both("layout_only", arch, f"{name}: separate -> interleaved", C[name](SEP), C[name](INT))
        # Runtime alone, layout fixed; and each cumulative step.
        steps = (["static", "stage", "stage_ra", "routing", "full"] if arch == "star"
                 else ["static", "stage", "stage_ra", "routing", "remat", "full"])
        for pl, pname in ((SEP, "separate"), (INT, "interleaved")):
            both("runtime_only", arch, f"{pname}: static -> full configuration", C["static"](pl), C["full"](pl))
            both("runtime_only", arch, f"{pname}: stage compilation -> full configuration", C["stage"](pl), C["full"](pl))
            for a, b in zip(steps, steps[1:]):
                both("step", arch, f"{pname}: {a} -> {b}", C[a](pl), C[b](pl))
        # AOD scaling.
        for name, pl, pname in (("static", SEP, "separate"), ("stage", SEP, "separate"), ("stage", INT, "interleaved"), ("full", INT, "interleaved"), ("full", SEP, "separate")):
            for a, b in ((1, 2), (2, 3), (3, 5), (1, 5)):
                add("aod_scaling", arch, f"{name} ({pname}): {a} -> {b} AODs", C[name](pl), C[name](pl), a, b)
                add("aod_scaling", arch, f"{name} ({pname}): {a} -> {b} AODs", C[name](pl), C[name](pl), a, b, sizes=(100,), size_label="100")

    # Single-technique ablations (appendix table): one flag toggled, the rest fixed.
    for pl, pname in ((INT, "interleaved"), (SEP, "separate")):
        g = f"ablation_{pname}"
        both(g, "star", "static schedule -> FT-Weave stage compilation", S["static"](pl), S["stage"](pl))
        both(g, "star", "+ routing-aware teleportation assignment", S["stage"](pl), S["stage_ra"](pl))
        both(g, "star", "+ quadratic matching cost", S["stage"](pl), S["stage_quad"](pl))
        both(g, "star", "+ routing-aware refinement", S["stage_quad"](pl), S["stage_ra"](pl))
        both(g, "star", "+ optimized return", S["stage_ra"](pl), S["return_opt"](pl))
        both(g, "star", "+ relay decomposition of return moves", S["return_opt"](pl), S["routing"](pl))
        both(g, "star", "+ resource rematerialization", S["routing"](pl), S["full"](pl))
        both(g, "star", "+ speculative lookahead angles", S["full"](pl), S["lookahead"](pl))
        both(g, "star", "synchronous -> asynchronous policy", S["remat_no_decomp"](pl), S["async"](pl),
             each_size=True)
        # The asynchronous policy against the full synchronous configuration
        # (with relay decomposition), i.e. the outlined bar of figure 8(a).
        both(g, "star", "full configuration -> asynchronous policy", S["full"](pl), S["async"](pl),
             each_size=True)
        both(g, "t", "static schedule -> FT-Weave stage compilation", T["static"](pl), T["stage"](pl))
        both(g, "t", "+ routing-aware teleportation assignment", T["stage"](pl), T["stage_ra"](pl))
        both(g, "t", "+ quadratic matching cost", T["stage"](pl), T["stage_quad"](pl))
        both(g, "t", "+ routing-aware refinement", T["stage_quad"](pl), T["stage_ra"](pl))
        both(g, "t", "+ rebatched return", T["stage_ra"](pl), T["routing"](pl))
        both(g, "t", "+ resource rematerialization", T["routing"](pl), T["remat"](pl))
        both(g, "t", "+ check-stage redistribution", T["remat"](pl), T["full"](pl))

    # Random-coefficient TFIM (figure 13): the cumulative steps, the runtime on a
    # fixed layout and the headline, for every size and averaged over the sizes.
    for arch, C in (("star", S), ("t", T)):
        steps = (["static", "stage", "stage_ra", "routing", "full"] if arch == "star"
                 else ["static", "stage", "stage_ra", "routing", "remat", "full"])
        comparisons = [("nonuniform_headline", "static (separate) -> full configuration (interleaved)",
                        C["static"](SEP), C["full"](INT))]
        for pl, pname in ((SEP, "separate"), (INT, "interleaved")):
            comparisons.append(("nonuniform_runtime_only", f"{pname}: static -> full configuration",
                                C["static"](pl), C["full"](pl)))
            comparisons += [("nonuniform_step", f"{pname}: {a} -> {b}", C[a](pl), C[b](pl))
                            for a, b in zip(steps, steps[1:])]
            if arch == "star":
                comparisons.append(("nonuniform_step", f"{pname}: full configuration -> asynchronous policy",
                                    C["full"](pl), C["async"](pl)))
        for group, label, base, treat in comparisons:
            for a in (1, 3):
                add(group, arch, label, base, treat, a, source=nonuniform)
                for n in SIZES:
                    add(group, arch, label, base, treat, a, sizes=(n,), size_label=str(n), source=nonuniform)

    out = pd.DataFrame(rows)
    path = os.path.join(DATA_DIR, "paper_numbers.csv")
    out.to_csv(path, index=False)
    print(f"{len(out)} rows -> {path}")


if __name__ == "__main__":
    main()
