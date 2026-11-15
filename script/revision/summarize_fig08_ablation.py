"""Summaries, speedup ratios and confidence intervals for the revision sweep.

Reads ``output/evaluation/revision_30seeds/raw_per_trial_qec_cycles.csv``
(written by ``run_fig08_ablation.py``) and writes, next to it:

``summary_per_config.csv``
    One row per (architecture, configuration, n_qubits, n_aods): mean QEC
    cycles over the trials, sample std, standard error, Student-t 95% CI of
    the mean, min/median/max, and the mean runtime components.

``summary_improvement_ratios.csv``
    One row per named comparison (baseline configuration -> treatment
    configuration) per n_qubits, plus one row aggregated over problem sizes.

How the numbers are computed
----------------------------
* Metric: ``total_qec_cycles`` = sum of ``total_time`` over the Rz rounds of
  one second-order Trotter step (the quantity plotted in figure 8).
* ``speedup`` = mean_trials(baseline) / mean_trials(treatment)  (ratio of means).
* ``reduction_pct`` = 100 * (1 - 1 / speedup).
* 95% CIs of both: percentile bootstrap, 10,000 resamples, trials resampled
  with replacement independently in the two configurations (the trials share
  seeds, but the configurations consume the random stream differently, so
  they are treated as independent samples).
* ``welch_p_value``: two-sided Welch t-test on the per-trial totals.
* Rows with ``n_qubits = all``: ``speedup`` is the geometric mean of the
  per-size speedups over 16/36/64/100 logical qubits, ``reduction_pct`` is the
  arithmetic mean of the per-size reductions (the convention printed by
  ``plot_fig08_09_execution_time.py``); CIs bootstrap all sizes jointly.
* ``significant_95`` is True when the speedup CI excludes 1.

Run from the repository root::

    uv run script/revision/summarize_fig08_ablation.py
"""

from __future__ import annotations

import os
import zlib

import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = "output/evaluation/revision_30seeds"
N_BOOT = 10_000
SIZES = [16, 36, 64, 100]
AODS = [1, 2, 3, 5]

SEP, COL = "seperate_region_row", "col_based"
LAYOUT_NAME = {SEP: "separate-region", COL: "interleaved"}


def S(pl, lookahead, tr, skip, dm, par, method="matching", alloc="dynamic"):
    """STAR configuration key."""
    return ("star", pl, "asynchronous" if par else "synchronous",
            str(lookahead), str(skip), str(tr), str(dm), method, alloc, "")  # fmt: skip


def T(pl, tr, dm, rs):
    """T-cultivation configuration key."""
    return ("t_cultivation", pl, "synchronous", "", "", str(tr), str(dm), "", "", str(rs))


KEY_COLS = [
    "architecture", "placement", "execution_policy", "prepare_lookahead_angles",
    "consider_skip_rus", "trivial_return", "decompose_move",
    "tmr_assignment_method", "factory_allocation", "redistribute_stage1_success",
]  # fmt: skip

FIG8_LABEL = {
    S(SEP, False, True, 0, False, False): "Fig8 STAR: Baseline",
    S(SEP, False, False, 0, True, False): "Fig8 STAR: + Routing opt.",
    S(COL, True, False, 2, False, True): "Fig8 STAR: Greedy exec. w. microarch. opt.",
    S(COL, False, False, 2, True, False): "Fig8 STAR: High parallelism exec. w. microarch. opt.",
    S(COL, True, False, 2, True, False): "Fig9 STAR: runtime-profile setting",
    T(SEP, True, False, False): "Fig8 T: Synchronous baseline",
    T(SEP, False, True, False): "Fig8 T: + Routing opt.",
    T(COL, False, True, False): "Fig8 T: + Microarch. opt.",
    T(COL, False, True, True): "Fig8 T: + Check-stage patch redist.",
}


def _routing(tr, dm):
    if tr == "True":
        return "trivial-return"
    return "opt-return+decomposed-move" if dm == "True" else "opt-return"


def describe(key) -> str:
    arch, pl, pol, la, skip, tr, dm, method, alloc, rs = key
    parts = [LAYOUT_NAME[pl], pol, _routing(tr, dm)]
    if arch == "star":
        parts += [
            f"remat={'on' if skip == '2' else 'off'}",
            f"factory-allocation={alloc}",
            f"lookahead-angles={'on' if la == 'True' else 'off'}",
            f"assignment={'routing-aware' if method == 'matching' else 'naive'}",
        ]
    else:
        parts.append(f"check-stage-redist={'on' if rs == 'True' else 'off'}")
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Comparisons: (group, technique isolated, held fixed, baseline, treatment)
# ---------------------------------------------------------------------------
def comparisons() -> list[tuple]:
    c: list[tuple] = []

    # --- Figure 8 as plotted -------------------------------------------------
    b0, b1 = S(SEP, False, True, 0, False, False), S(SEP, False, False, 0, True, False)
    gr, hp = S(COL, True, False, 2, False, True), S(COL, False, False, 2, True, False)
    g = "A_fig8_star_as_plotted"
    c += [
        (g, "routing opt. (return route + decomposed moves)", "separate-region layout; sync", b0, b1),
        (g, "bundle: layout + rematerialization + lookahead angles + async policy", "(bundled, as in Fig. 8)", b1, gr),
        (g, "bundle: layout + rematerialization", "(bundled, as in Fig. 8)", b1, hp),
        (g, "greedy(async) vs high-parallelism(sync) as plotted (also differs in lookahead angles and move decomposition)", "interleaved layout; remat on", gr, hp),
        (g, "all techniques, baseline -> greedy", "(end to end)", b0, gr),
        (g, "all techniques, baseline -> high parallelism", "(end to end)", b0, hp),
    ]  # fmt: skip
    t0, t1 = T(SEP, True, False, False), T(SEP, False, True, False)
    t2, t3 = T(COL, False, True, False), T(COL, False, True, True)
    g = "A_fig8_t_as_plotted"
    c += [
        (g, "routing opt.", "separate-region layout", t0, t1),
        (g, "microarchitecture", "routing opt. on; redist. off", t1, t2),
        (g, "check-stage patch redistribution", "interleaved layout; routing opt. on", t2, t3),
        (g, "all techniques, baseline -> best", "(end to end)", t0, t3),
    ]  # fmt: skip

    # --- STAR: microarchitecture alone ---------------------------------------
    g = "B_star_microarchitecture_only"
    for name, flags in [
        ("no runtime techniques", (False, True, 0, False, False)),
        ("routing opt. only", (False, False, 0, True, False)),
        ("all runtime techniques, sync", (True, False, 2, True, False)),
        ("all runtime techniques, async", (True, False, 2, False, True)),
    ]:
        c.append((g, "microarchitecture (separate-region -> interleaved)",
                  f"same flags: {name}", S(SEP, *flags), S(COL, *flags)))  # fmt: skip

    # --- STAR: runtime techniques, layout + policy fixed ----------------------
    for pl in (COL, SEP):
        lay = LAYOUT_NAME[pl]
        a0 = S(pl, False, True, 0, False, False)
        a1 = S(pl, False, False, 0, True, False)
        a2 = S(pl, False, False, 2, True, False)
        a3 = S(pl, True, False, 2, True, False)
        g = f"C_star_cumulative_{lay}_sync"
        fixed = f"{lay} layout; synchronous policy; same hardware"
        c += [
            (g, "step 1: + routing opt.", fixed, a0, a1),
            (g, "step 2: + resource rematerialization", fixed, a1, a2),
            (g, "step 3: + lookahead angles", fixed, a2, a3),
            (g, "total runtime coordination (steps 1-3)", fixed, a0, a3),
            (g, "total without lookahead angles (steps 1-2)", fixed, a0, a2),
        ]
        g = f"D_star_add_one_{lay}_sync"
        c += [
            (g, "only optimized return route", fixed, a0, S(pl, False, False, 0, False, False)),
            (g, "only routing opt. (return route + decomposed moves)", fixed, a0, a1),
            (g, "only resource rematerialization", fixed, a0, S(pl, False, True, 2, False, False)),
            (g, "only lookahead angles", fixed, a0, S(pl, True, True, 0, False, False)),
        ]  # fmt: skip
        g = f"E_star_leave_one_out_{lay}_sync"
        # baseline = technique removed, treatment = full -> speedup is the
        # marginal gain of the technique on top of all the others.
        c += [
            (g, "routing opt. (vs trivial return)", fixed, S(pl, True, True, 2, False, False), a3),
            (g, "move decomposition (vs opt. return only)", fixed, S(pl, True, False, 2, False, False), a3),
            (g, "resource rematerialization", fixed, S(pl, True, False, 0, True, False), a3),
            (g, "lookahead angles", fixed, a2, a3),
        ]  # fmt: skip
        # asynchronous policy held fixed (move decomposition unsupported there)
        f0 = S(pl, False, True, 0, False, True)
        f3 = S(pl, True, False, 2, False, True)
        fixed_a = f"{lay} layout; asynchronous policy; same hardware"
        g = f"F_star_async_{lay}"
        c += [
            (g, "add-one: only optimized return route", fixed_a, f0, S(pl, False, False, 0, False, True)),
            (g, "add-one: only resource rematerialization", fixed_a, f0, S(pl, False, True, 2, False, True)),
            (g, "add-one: only lookahead angles", fixed_a, f0, S(pl, True, True, 0, False, True)),
            (g, "total runtime coordination", fixed_a, f0, f3),
            (g, "leave-one-out: optimized return route", fixed_a, S(pl, True, True, 2, False, True), f3),
            (g, "leave-one-out: resource rematerialization", fixed_a, S(pl, True, False, 0, False, True), f3),
            (g, "leave-one-out: lookahead angles", fixed_a, S(pl, False, False, 2, False, True), f3),
        ]  # fmt: skip

    # --- STAR: dynamic angle collection against a static-allocation baseline ---
    # static: factories divided among the qubits once per layer and kept.
    # dynamic: idle factories re-divided among the remaining qubits each round.
    # dynamic + lookahead: additionally prepares the next correction angle.
    for pl in (COL, SEP):
        lay = LAYOUT_NAME[pl]
        for rname, (tr, dm) in [("trivial return", (True, False)),
                                ("routing opt.", (False, True))]:  # fmt: skip
            st = S(pl, False, tr, 0, dm, False, alloc="static")
            dy = S(pl, False, tr, 0, dm, False)
            dl = S(pl, True, tr, 0, dm, False)
            fixed = f"{lay} layout; synchronous policy; {rname}; no rematerialization"
            g = f"L_star_angle_collection_{lay}"
            c += [
                (g, "step 1: static allocation -> dynamic reallocation", fixed, st, dy),
                (g, "step 2: dynamic reallocation -> + lookahead angles", fixed, dy, dl),
                (g, "dynamic angle collection total (static -> dynamic + lookahead)", fixed, st, dl),
            ]
        st0 = S(pl, False, True, 0, False, False, alloc="static")
        fixed = f"{lay} layout; synchronous policy; same hardware"
        g = f"M_star_runtime_vs_static_baseline_{lay}"
        c += [
            (g, "all runtime techniques except lookahead (dynamic allocation + routing opt. + remat)", fixed, st0, S(pl, False, False, 2, True, False)),
            (g, "all runtime techniques (dynamic allocation + lookahead + routing opt. + remat)", fixed, st0, S(pl, True, False, 2, True, False)),
            (g, "routing opt. only, allocation kept static", fixed, st0, S(pl, False, False, 0, True, False, alloc="static")),
        ]  # fmt: skip

    # --- STAR: execution policy alone (all other flags identical) -------------
    g = "G_star_execution_policy_only"
    for pl in (COL, SEP):
        for name, (la, tr, skip) in [
            ("no runtime techniques", (False, True, 0)),
            ("opt. return + remat", (False, False, 2)),
            ("opt. return + remat + lookahead angles", (True, False, 2)),
        ]:
            c.append((g, "execution policy (synchronous -> asynchronous)",
                      f"{LAYOUT_NAME[pl]} layout; {name}; no move decomposition",
                      S(pl, la, tr, skip, False, False), S(pl, la, tr, skip, False, True)))  # fmt: skip

    # --- STAR: factory assignment ---------------------------------------------
    g = "H_star_factory_assignment"
    for name, flags in [
        ("no other runtime technique; sync", (False, True, 0, False, False)),
        ("routing opt. + remat; sync (Fig8 high parallelism)", (False, False, 2, True, False)),
        ("all runtime techniques; sync", (True, False, 2, True, False)),
        ("all runtime techniques; async (Fig8 greedy)", (True, False, 2, False, True)),
    ]:
        c.append((g, "routing-aware factory assignment (naive -> matching)",
                  f"interleaved layout; {name}", S(COL, *flags, "naive"), S(COL, *flags)))  # fmt: skip

    # --- T-cultivation ---------------------------------------------------------
    g = "I_t_microarchitecture_only"
    for name, flags in [
        ("no runtime techniques", (True, False, False)),
        ("routing opt. only", (False, True, False)),
        ("routing opt. + check-stage redist.", (False, True, True)),
    ]:
        c.append((g, "microarchitecture (separate-region -> interleaved)",
                  f"same flags: {name}", T(SEP, *flags), T(COL, *flags)))  # fmt: skip
    for pl in (COL, SEP):
        lay = LAYOUT_NAME[pl]
        fixed = f"{lay} layout; same hardware"
        u0, u1 = T(pl, True, False, False), T(pl, False, True, False)
        u2 = T(pl, False, True, True)
        g = f"J_t_runtime_{lay}"
        c += [
            (g, "step 1: + routing opt.", fixed, u0, u1),
            (g, "step 2: + check-stage patch redistribution", fixed, u1, u2),
            (g, "total runtime coordination (steps 1-2)", fixed, u0, u2),
            (g, "add-one: only optimized return route", fixed, u0, T(pl, False, False, False)),
            (g, "add-one: only check-stage patch redistribution", fixed, u0, T(pl, True, False, True)),
            (g, "leave-one-out: routing opt. (vs trivial return)", fixed, T(pl, True, False, True), u2),
            (g, "leave-one-out: move decomposition (vs opt. return only)", fixed, T(pl, False, False, True), u2),
        ]  # fmt: skip
    return c


AOD_SCALING_CONFIGS = list(FIG8_LABEL)


def _ci_t(x: np.ndarray) -> tuple[float, float]:
    n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return (x.mean() - h, x.mean() + h)


def main() -> None:
    raw = pd.read_csv(os.path.join(OUT_DIR, "raw_per_trial_qec_cycles.csv"),
                      dtype={c: str for c in KEY_COLS}, keep_default_na=False)  # fmt: skip
    assert (raw["status"] == "ok").all(), "raw CSV contains failed compiles"
    cells: dict[tuple, np.ndarray] = {}
    boot: dict[tuple, np.ndarray] = {}
    per_cfg_rows = []
    comp_cols = ["forward_move_cycles", "return_move_cycles", "preparation_cycles",
                 "teleportation_cnot_cycles", "n_teleportation_cnot", "n_preparation_attempts"]  # fmt: skip
    for gkey, g in raw.groupby(KEY_COLS + ["n_qubits", "n_aods"], sort=False):
        key, n, aod = tuple(gkey[:-2]), int(gkey[-2]), int(gkey[-1])
        x = g.sort_values("trial")["total_qec_cycles"].to_numpy(float)
        cells[(key, n, aod)] = x
        rng = np.random.default_rng(zlib.crc32(repr((key, n, aod)).encode()))
        boot[(key, n, aod)] = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(axis=1)
        lo, hi = _ci_t(x)
        row = dict(zip(KEY_COLS, key))
        row.update(
            figure_label=FIG8_LABEL.get(key, ""),
            configuration=describe(key),
            code_distance=9, n_qubits=n, n_aods=aod, n_trials=len(x),
            mean_qec_cycles=x.mean(), std_qec_cycles=x.std(ddof=1),
            sem_qec_cycles=x.std(ddof=1) / np.sqrt(len(x)),
            ci95_lo_qec_cycles=lo, ci95_hi_qec_cycles=hi,
            min_qec_cycles=x.min(), median_qec_cycles=np.median(x),
            max_qec_cycles=x.max(),
        )  # fmt: skip
        for cc in comp_cols:
            row[f"mean_{cc}"] = g[cc].astype(float).mean()
        per_cfg_rows.append(row)
    per_cfg = pd.DataFrame(per_cfg_rows)
    front = ["architecture", "figure_label", "configuration", "code_distance", "n_qubits", "n_aods"]
    per_cfg = per_cfg[front + [c for c in per_cfg.columns if c not in front]]
    per_cfg.to_csv(os.path.join(OUT_DIR, "summary_per_config.csv"), index=False)

    def ratio_rows(group, technique, fixed, base, treat, aod_b, aod_t):
        out = []
        common = dict(
            group=group, architecture=base[0], technique_isolated=technique,
            held_fixed=fixed,
            baseline_config=describe(base), baseline_figure_label=FIG8_LABEL.get(base, ""),
            treatment_config=describe(treat), treatment_figure_label=FIG8_LABEL.get(treat, ""),
            baseline_n_aods=aod_b, treatment_n_aods=aod_t,
        )  # fmt: skip
        ratios, boots = [], []
        for n in SIZES:
            a, b = cells[(base, n, aod_b)], cells[(treat, n, aod_t)]
            ba, bb = boot[(base, n, aod_b)], boot[(treat, n, aod_t)]
            r, rb = a.mean() / b.mean(), ba / bb
            ratios.append(r)
            boots.append(rb)
            lo, hi = np.percentile(rb, [2.5, 97.5])
            ta, tb = _ci_t(a), _ci_t(b)
            out.append(dict(
                common, n_qubits=n, n_trials=min(len(a), len(b)),
                baseline_mean_qec_cycles=a.mean(), baseline_ci95_lo=ta[0], baseline_ci95_hi=ta[1],
                treatment_mean_qec_cycles=b.mean(), treatment_ci95_lo=tb[0], treatment_ci95_hi=tb[1],
                speedup=r, speedup_ci95_lo=lo, speedup_ci95_hi=hi,
                reduction_pct=100 * (1 - 1 / r),
                reduction_pct_ci95_lo=100 * (1 - 1 / lo), reduction_pct_ci95_hi=100 * (1 - 1 / hi),
                welch_p_value=stats.ttest_ind(a, b, equal_var=False).pvalue,
                significant_95=bool(lo > 1 or hi < 1),
            ))  # fmt: skip
        rb = np.vstack(boots)
        gm = float(np.exp(np.mean(np.log(ratios))))
        gmb = np.exp(np.log(rb).mean(axis=0))
        red = float(np.mean([100 * (1 - 1 / r) for r in ratios]))
        redb = (100 * (1 - 1 / rb)).mean(axis=0)
        lo, hi = np.percentile(gmb, [2.5, 97.5])
        rlo, rhi = np.percentile(redb, [2.5, 97.5])
        out.append(dict(
            common, n_qubits="all", n_trials=out[0]["n_trials"],
            speedup=gm, speedup_ci95_lo=lo, speedup_ci95_hi=hi,
            reduction_pct=red, reduction_pct_ci95_lo=rlo, reduction_pct_ci95_hi=rhi,
            significant_95=bool(lo > 1 or hi < 1),
        ))  # fmt: skip
        return out

    rows = []
    for group, technique, fixed, base, treat in comparisons():
        for aod in AODS:
            rows += ratio_rows(group, technique, fixed, base, treat, aod, aod)
    for key in AOD_SCALING_CONFIGS:
        for a0, a1 in [(1, 2), (2, 3), (3, 5), (1, 5)]:
            rows += ratio_rows("K_aod_scaling", f"AOD count {a0} -> {a1}",
                               "same configuration", key, key, a0, a1)  # fmt: skip
    ratios = pd.DataFrame(rows)
    ratios.to_csv(os.path.join(OUT_DIR, "summary_improvement_ratios.csv"), index=False)
    print(f"{len(per_cfg)} config rows, {len(ratios)} ratio rows -> {OUT_DIR}")


if __name__ == "__main__":
    main()
