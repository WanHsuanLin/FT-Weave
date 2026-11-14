"""Export every plotted data point of figures 8, 9 and 10 to CSV.

The rows are selected with the plotting modules' own filters
(``script/figures/plot_fig08_09_execution_time.py`` and
``plot_fig10_overall_infidelity.py``) from the same evaluation CSVs the
figures read, so each row is a marker / bar in the figure. Besides the plotted
value and error bar, each row carries the number of trials, the standard error
and a Student-t 95% confidence interval of the mean.

Writes to ``output/evaluation/revision_30seeds/figure_data_points/``:

``fig08_data_points.csv``   mean QEC cycles per strategy x n_qubits x n_aods
                            (error bar in the figure: +/- 1 sample std).
``fig09_data_points.csv``   mean runtime components (stacked bars), AOD 1 and 5.
``fig10_data_points.csv``   mean infidelity per architecture x d x n_qubits
                            (band in the figure: min..max over trials).
``supplementary_infidelity_breakdown_data_points.csv``
                            mean per-error-source infidelity (supplementary).

    uv run script/revision/export_figure_data_points.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "script")):
    if p not in sys.path:
        sys.path.insert(0, p)

import script.figures.plot_fig08_09_execution_time as f8  # noqa: E402
import script.figures.plot_fig10_overall_infidelity as f10  # noqa: E402

DATA = "output/evaluation/fidelity"
OUT = "output/evaluation/revision_30seeds/figure_data_points"
CD = f8.STAR_T_GRID_COMPARISON_CODE_DISTANCE


def _stats(x: pd.Series, prefix: str = "") -> dict:
    x = pd.to_numeric(x, errors="coerce").dropna().to_numpy(float)
    n = len(x)
    sd = x.std(ddof=1) if n > 1 else 0.0
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return {
        "n_trials": n,
        f"{prefix}mean": x.mean(),
        f"{prefix}std": sd,
        f"{prefix}sem": sd / np.sqrt(n),
        f"{prefix}ci95_lo": x.mean() - h,
        f"{prefix}ci95_hi": x.mean() + h,
        f"{prefix}min": x.min(),
        f"{prefix}max": x.max(),
    }


def _load_profiling():
    star = pd.read_csv(os.path.join(DATA, "star_full_trotter_profiling_results.csv"))
    t = pd.read_csv(os.path.join(DATA, "t_cultivation_fidelity_profiling_results.csv"))
    star = f8._normalize_config_types(f8._coerce_result_cols_numeric(star))
    t = f8._normalize_config_types(f8._coerce_result_cols_numeric(t))
    dfs_star = f8._star_full_trotter_dict(star)
    t_layers = f8._build_layer_frames(f8._filter_t_cultivation_d13_for_plots(t))
    return dfs_star, t_layers


def _star_trials(dfs_star, setting) -> pd.DataFrame:
    df = dfs_star["full_trotter"]
    df = df.loc[f8._setting_filter(df, setting)]
    return df[df["code_distance"].astype(int) == CD]


def _t_trials(t_layers, triple, setting) -> pd.DataFrame:
    placement, tr, dm, rs = setting
    df = t_layers["full_trotter"]
    df = df[df["placement"].astype(str).str.strip() == placement]
    return df.loc[
        f8._mask_t_cultivation_triple(df, *triple)
        & f8._mask_t_cultivation_compile(df, tr, dm, rs)
    ]


def export_fig08(dfs_star, t_layers) -> pd.DataFrame:
    rows = []
    triple = f8._primary_t_triple_for_star_t_grid(CD)
    star_entries = f8._star_setting_study_entries()
    t_entries = f8._t_setting_study_entries()
    star_best = f8._pick_best_star_setting_index(dfs_star, CD, star_entries)
    t_best = f8._pick_best_t_setting_key(t_layers["full_trotter"], triple, CD, t_entries)
    bar_aods = set(f8.SETTING_STUDY_DUAL_AODS)

    def emit(arch, idx, label, setting, trials, sweep_role):
        for (aod, n), g in trials.groupby(["n_aods", "n_qubits"]):
            if int(aod) not in f8.AOD_COMPARISON_AODS:
                continue
            rows.append({
                "figure": "8",
                "architecture": arch,
                "strategy_index": idx,
                "strategy": label.strip(),
                "setting": str(setting),
                "code_distance": CD,
                "n_qubits": int(n),
                "n_aods": int(aod),
                "in_strategy_bar_panel": int(aod) in bar_aods,
                "in_aod_sweep_panel": bool(sweep_role),
                "aod_sweep_role": sweep_role,
                **_stats(g["total_time"], "qec_cycles_"),
            })  # fmt: skip

    for idx, label in star_entries:
        role = "baseline" if idx == f8.STAR_AOD_SYNC_SETTING_INDEX else (
            "best strategy" if idx == star_best else "")  # fmt: skip
        emit("STAR", idx, label, f8.SETTINGS[idx],
             _star_trials(dfs_star, f8.SETTINGS[idx]), role)  # fmt: skip
    for idx, label in t_entries:
        # Panel (d) draws only the best T-cultivation strategy.
        role = "best strategy" if idx == t_best else ""
        s = f8._T_SETTING_ABLATION_GRID[idx]
        emit("T-cultivation", idx, label, s, _t_trials(t_layers, triple, s), role)
    out = pd.DataFrame(rows).sort_values(
        ["architecture", "strategy_index", "n_aods", "n_qubits"]
    )
    # Cross-check against the frames the figure code plots.
    for idx, _ in star_entries:
        g = f8._star_grouped_aod_at_distance(dfs_star, f8.SETTINGS[idx], CD)
        m = out[(out.architecture == "STAR") & (out.strategy_index == idx)].merge(
            g, on=["n_aods", "n_qubits"])  # fmt: skip
        assert np.allclose(m.qec_cycles_mean, m.total_time_mean)
        assert np.allclose(m.qec_cycles_std, m.total_time_std)
    return out


def export_fig09(dfs_star, t_layers) -> pd.DataFrame:
    rows = []
    triple = f8._primary_t_triple_for_star_t_grid(CD)
    t_setting = f8._runtime_profile_t_setting()
    star_setting = f8.RUNTIME_PROFILE_STAR_SETTING
    for aod in f8.RUNTIME_PROFILE_AODS:
        star_prof = f8._star_runtime_profile_frame(dfs_star, CD, aod, setting=star_setting)
        t_prof = f8._t_runtime_profile_frame(
            t_layers["full_trotter"], triple, t_setting, CD, aod)  # fmt: skip
        st = _star_trials(dfs_star, star_setting)
        tt = _t_trials(t_layers, triple, t_setting)
        for arch, prof, comps, setting, trials in (
            ("STAR", star_prof, f8._RUNTIME_PROFILE_STAR_COMPONENTS, star_setting, st),
            ("T-cultivation", t_prof, f8._RUNTIME_PROFILE_T_COMPONENTS, t_setting, tt),
        ):
            trials = trials[trials["n_aods"].astype(int) == int(aod)]
            for _, r in prof.iterrows():
                n = int(r["n_qubits"])
                tot = _stats(trials[trials["n_qubits"] == n]["total_time"], "total_")
                for col, label, _color in comps:
                    rows.append({
                        "figure": "9",
                        "architecture": arch,
                        "setting": str(setting),
                        "code_distance": CD,
                        "n_qubits": n,
                        "n_aods": int(aod),
                        "component": label,
                        "mean_qec_cycles": float(r[col]),
                        "fraction_of_total": float(r[col]) / float(r["total_mean"]),
                        "n_trials": tot["n_trials"],
                        "total_mean_qec_cycles": float(r["total_mean"]),
                        "total_std_qec_cycles": tot["total_std"],
                        "total_ci95_lo": tot["total_ci95_lo"],
                        "total_ci95_hi": tot["total_ci95_hi"],
                    })  # fmt: skip
    return pd.DataFrame(rows)


def export_fig10() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_df, star_df, t_df = f10.load_data()
    rows, brk = [], []

    def add(arch, d, n, fid: pd.Series, setting):
        s = _stats(fid, "fidelity_")
        rows.append({
            "figure": "10",
            "architecture": arch,
            "code_distance": d,
            "setting": setting,
            "n_aods": f10._COMPARISON_N_AODS if arch != "Physical" else "",
            "n_qubits": int(n),
            "n_trials": s["n_trials"],
            "infidelity_mean": 1 - s["fidelity_mean"],
            "infidelity_band_lo": 1 - s["fidelity_max"],
            "infidelity_band_hi": 1 - s["fidelity_min"],
            "infidelity_std": s["fidelity_std"],
            "infidelity_sem": s["fidelity_sem"],
            "infidelity_ci95_lo": 1 - s["fidelity_ci95_hi"],
            "infidelity_ci95_hi": 1 - s["fidelity_ci95_lo"],
            "fidelity_mean": s["fidelity_mean"],
        })  # fmt: skip

    def add_breakdown(arch, d, n, g: pd.DataFrame, total_col):
        for col in [c for c in g.columns if c.startswith("fidelity") and c != total_col]:
            v = pd.to_numeric(g[col], errors="coerce").dropna()
            if v.empty:
                continue
            brk.append({
                "architecture": arch, "code_distance": d, "n_qubits": int(n),
                "component": col, "n_trials": len(v),
                "infidelity_mean": float((1 - v).clip(0, 1).mean()),
                "infidelity_std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            })  # fmt: skip

    for n, g in raw_df.groupby("n_qubit"):
        add("Physical", "", n, g["fidelity"], "uncorrected physical circuit")
        add_breakdown("Physical", "", n, g, "fidelity")
    star = f10._select_star_comparison_setting(star_df)
    star["n_qubit"] = star["qubit_layout"].apply(f10.get_n_qubit)
    for (d, n), g in star.groupby(["code_distance", "n_qubit"]):
        add("STAR", int(d), n, g["fidelity"], str(f10._STAR_COMPARISON_SETTING))
        add_breakdown("STAR", int(d), n, g, "fidelity")
    t = f10._select_t_cultivation_comparison_data(t_df)
    t["n_qubit"] = t["qubit_layout"].apply(f10.get_n_qubit)
    for (d, n), g in t.groupby(["code_distance", "n_qubit"]):
        add("T-cultivation", int(d), n, g["fidelity_total"],
            str((f10._COMPARISON_PLACEMENT, *f10._T_MAIN_COMPILE_SETTING)))  # fmt: skip
        add_breakdown("T-cultivation", int(d), n, g, "fidelity_total")
    return pd.DataFrame(rows), pd.DataFrame(brk)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    dfs_star, t_layers = _load_profiling()
    outs = {
        "fig08_data_points.csv": export_fig08(dfs_star, t_layers),
        "fig09_data_points.csv": export_fig09(dfs_star, t_layers),
    }
    outs["fig10_data_points.csv"], outs[
        "supplementary_infidelity_breakdown_data_points.csv"
    ] = export_fig10()
    for name, df in outs.items():
        df.to_csv(os.path.join(OUT, name), index=False)
        print(f"{name}: {len(df)} rows")


if __name__ == "__main__":
    main()
