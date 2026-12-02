import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np

_FIG_FONT_SIZE = 22

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": _FIG_FONT_SIZE,
        "axes.titlesize": _FIG_FONT_SIZE,
        "axes.labelsize": _FIG_FONT_SIZE,
        "xtick.labelsize": _FIG_FONT_SIZE,
        "ytick.labelsize": _FIG_FONT_SIZE,
        "legend.fontsize": _FIG_FONT_SIZE,
    }
)

# Fidelity comparisons use the STAR main compile setting from evaluation_fidelity_star.py.
# ``script/`` makes that module importable by its bare name; the repo root makes
# ``src`` importable when this file is run directly.
_SCRIPT_ROOT = Path(__file__).resolve().parent.parent
_REPO_ROOT = _SCRIPT_ROOT.parent
for _path in (str(_REPO_ROOT), str(_SCRIPT_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from evaluation_fidelity_star import MAIN_SETTINGS, SETTINGS  # noqa: E402

# (placement, prepare_lookahead_angles, trivial_return, consider_skip_rus,
#  decompose_move, parallel_execution)
_STAR_COMPARISON_SETTING = MAIN_SETTINGS[0]
_STAR_COMPARISON_SETTING_INDEX = SETTINGS.index(_STAR_COMPARISON_SETTING)
_COMPARISON_N_AODS = 1
_COMPARISON_PLACEMENT = str(_STAR_COMPARISON_SETTING[0])
# Must match ``MAIN_COMPILE_SETTING`` in ``evaluation_fidelity_t_cultivation.py``:
# (trivial_return, decompose_move, redistribute_stage1_success).
_T_MAIN_COMPILE_SETTING = (False, True, True)
_T_COMPARISON_SETTINGS = [
    (7, 1e-8, 2),
    (9, 1e-8, 2),
    (13, 1e-8, 4),
]
_EXCLUDED_STAR_DISTANCES: set[int] = set()
_EXCLUDE_T_CULTIVATION_D13 = False
_EXCLUDED_T_CULTIVATION_TARGETS = {1e-9}
_STAR_DISTANCE_COLORS = [
    "#F1CE63",
    "#F28E2B",
    "#D55E00",
    "#A63603",
]
_T_DISTANCE_COLORS = [
    "#B2DF8A",
    "#59A14F",
    "#1B7837",
    "#00441B",
]
_METHOD_STYLES = {
    "Physical": {"marker": "s", "linestyle": "-", "color": "black"},
    "STAR": {"marker": "o", "linestyle": "-"},
    "T-cultivation": {"marker": "^", "linestyle": "--"},
}
_METHOD_LEGEND_COLORS = {
    "STAR": "#F28E2B",
    "T-cultivation": "#59A14F",
}


def get_n_qubit(layout_str):
    if isinstance(layout_str, str):
        rows, cols = eval(layout_str)
        return rows * cols
    return layout_str[0] * layout_str[1]


def _resolve_t_cultivation_fidelity_csv_path() -> str | None:
    required = {
        "fidelity_total",
        "code_distance",
        "fidelity_target",
    }
    candidates = [
        os.path.join("output", "evaluation", "evaluation_results.csv"),
        os.path.join(
            "output", "evaluation", "fidelity", "t_cultivation_fidelity_results.csv"
        ),
    ]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            header = pd.read_csv(path, nrows=0)
        except (OSError, ValueError, pd.errors.EmptyDataError):
            continue
        if required.issubset(set(header.columns)):
            return path
    return None


def _filter_comparison_architecture(df):
    out = df.copy()
    if "placement" in out.columns:
        out = out[
            out["placement"].astype(str).str.strip() == _COMPARISON_PLACEMENT
        ].copy()
    if "n_aods" in out.columns:
        n_aods = pd.to_numeric(out["n_aods"], errors="coerce")
        out = out[n_aods == _COMPARISON_N_AODS].copy()
    return out


def _mask_star_setting(df: pd.DataFrame, setting: tuple) -> pd.Series:
    """Match the filters in ``evaluation_fidelity_star.SETTINGS``."""
    (
        placement,
        prepare_lookahead,
        trivial_return,
        skip_rus,
        decompose_move,
        parallel_execution,
    ) = setting
    mask = df["placement"].astype(str).str.strip() == str(placement).strip()
    mask &= df["trivial_return"] == trivial_return
    if "consider_skip_rus" in df.columns:
        mask &= pd.to_numeric(df["consider_skip_rus"], errors="coerce") == int(skip_rus)
    elif "skip_rus" in df.columns:
        mask &= pd.to_numeric(df["skip_rus"], errors="coerce") == int(skip_rus)
    mask &= df["decompose_move"] == decompose_move
    mask &= df["parallel_execution"] == parallel_execution
    if "prepare_lookahead_angles" in df.columns:
        mask &= df["prepare_lookahead_angles"] == prepare_lookahead
    else:
        mask &= prepare_lookahead is True
    return mask


def _select_star_comparison_setting(star_df):
    out = _filter_comparison_architecture(star_df.copy())
    if out.empty:
        return out
    return out.loc[_mask_star_setting(out, _STAR_COMPARISON_SETTING)].copy()


def _select_t_cultivation_comparison_data(t_df):
    if t_df is None:
        return None
    out = _filter_comparison_architecture(t_df)
    compile_cols = {
        "trivial_return",
        "decompose_move",
        "redistribute_stage1_success",
    }
    # The main setting is the full FT-Weave configuration: check-stage
    # redistribution with resource rematerialization, not the static baseline.
    for mode_col, wanted in (("static_schedule", False), ("rematerialize", True)):
        if mode_col in out.columns:
            flagged = out[mode_col].astype(str).str.strip().str.lower() == "true"
            out = out[flagged == wanted]
    if compile_cols.issubset(out.columns):
        tr, dm, rs = _T_MAIN_COMPILE_SETTING
        out = out[
            (out["trivial_return"] == tr)
            & (out["decompose_move"] == dm)
            & (out["redistribute_stage1_success"] == rs)
        ].copy()
    required = {"code_distance", "fidelity_target", "factory_physical_size"}
    if required.issubset(out.columns):
        cd = pd.to_numeric(out["code_distance"], errors="coerce")
        target = pd.to_numeric(out["fidelity_target"], errors="coerce")
        size = pd.to_numeric(out["factory_physical_size"], errors="coerce")
        selected = pd.Series(False, index=out.index)
        for setting_cd, setting_target, setting_size in _T_COMPARISON_SETTINGS:
            target_match = pd.Series(
                np.isclose(
                    target.to_numpy(dtype=float),
                    float(setting_target),
                    rtol=0.0,
                    atol=1e-20,
                ),
                index=out.index,
            )
            selected |= (
                (cd == int(setting_cd)) & target_match & (size == int(setting_size))
            )
        out = out[selected].copy()
    return out


def _exclude_star_d13(df):
    if "code_distance" not in df.columns:
        return df
    out = df.copy()
    cd = pd.to_numeric(out["code_distance"], errors="coerce")
    return out[~cd.isin(_EXCLUDED_STAR_DISTANCES)].copy()


def _exclude_t_cultivation_targets(df):
    if df is None or "fidelity_target" not in df.columns:
        return df
    out = df.copy()
    target = pd.to_numeric(out["fidelity_target"], errors="coerce")
    return out[~target.isin(_EXCLUDED_T_CULTIVATION_TARGETS)].copy()


def _exclude_t_cultivation_d13(df):
    if (
        not _EXCLUDE_T_CULTIVATION_D13
        or df is None
        or "code_distance" not in df.columns
    ):
        return df
    out = df.copy()
    cd = pd.to_numeric(out["code_distance"], errors="coerce")
    return out[cd != 13].copy()


def _plotted_code_distances(df: pd.DataFrame | None) -> list[int]:
    if df is None or df.empty or "code_distance" not in df.columns:
        return []
    return sorted(
        pd.to_numeric(df["code_distance"], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )


def _build_architecture_distance_colors(star_df, t_df):
    star_distances = _plotted_code_distances(star_df)
    t_distances = _plotted_code_distances(t_df)
    return {
        "STAR": {
            d: _STAR_DISTANCE_COLORS[i % len(_STAR_DISTANCE_COLORS)]
            for i, d in enumerate(star_distances)
        },
        "T-cultivation": {
            d: _T_DISTANCE_COLORS[i % len(_T_DISTANCE_COLORS)]
            for i, d in enumerate(t_distances)
        },
    }


def _add_overall_legends(
    ax,
    *,
    include_raw: bool,
    architecture_distance_colors: dict[str, dict[int, str]],
):
    method_handles = []
    if include_raw:
        method_handles.append(
            Line2D(
                [0],
                [0],
                label="Physical",
                linewidth=3,
                markersize=9,
                **_METHOD_STYLES["Physical"],
            )
        )
    method_handles.extend(
        [
            Line2D(
                [0],
                [0],
                label="STAR",
                color=_METHOD_LEGEND_COLORS["STAR"],
                linewidth=2.5,
                markersize=9,
                **_METHOD_STYLES["STAR"],
            ),
            Line2D(
                [0],
                [0],
                label="T-cultivation",
                color=_METHOD_LEGEND_COLORS["T-cultivation"],
                linewidth=2.5,
                markersize=9,
                **_METHOD_STYLES["T-cultivation"],
            ),
        ]
    )
    method_legend = ax.legend(
        handles=method_handles,
        loc="upper left",
        frameon=True,
        fontsize=_FIG_FONT_SIZE,
    )
    ax.add_artist(method_legend)

    star_colors = architecture_distance_colors.get("STAR", {})
    t_colors = architecture_distance_colors.get("T-cultivation", {})
    distances = sorted(set(star_colors) | set(t_colors))
    if distances:
        distance_handles = []
        for d in distances:
            markers = []
            if d in star_colors:
                markers.append(
                    Line2D(
                        [0],
                        [0],
                        color=star_colors[d],
                        linewidth=2.5,
                        markersize=9,
                        **_METHOD_STYLES["STAR"],
                    )
                )
            if d in t_colors:
                markers.append(
                    Line2D(
                        [0],
                        [0],
                        color=t_colors[d],
                        linewidth=2.5,
                        markersize=9,
                        **_METHOD_STYLES["T-cultivation"],
                    )
                )
            distance_handles.append(
                markers[0] if len(markers) == 1 else tuple(markers)
            )
        ax.legend(
            handles=distance_handles,
            labels=[str(d) for d in distances],
            title="d",
            loc="lower right",
            frameon=True,
            fontsize=_FIG_FONT_SIZE,
            title_fontsize=_FIG_FONT_SIZE,
            handler_map={tuple: HandlerTuple(ndivide=None)},
        )


def load_data():
    raw_df = pd.read_csv("output/evaluation/fidelity/raw_fidelity_results.csv")
    star_df = pd.read_csv("output/evaluation/fidelity/star_fidelity_results.csv")
    star_df = _exclude_star_d13(star_df)
    star_df = _select_star_comparison_setting(star_df)
    t_path = _resolve_t_cultivation_fidelity_csv_path()
    t_df = pd.read_csv(t_path) if t_path else None
    t_df = _exclude_t_cultivation_targets(t_df)
    t_df = _exclude_t_cultivation_d13(t_df)
    t_df = _select_t_cultivation_comparison_data(t_df)
    return raw_df, star_df, t_df


def _collect_overall_infidelity_series(raw_df, star_df, t_cultivation_df):
    """Return plotted overall curves as infidelity series indexed by n_qubit."""
    series: dict[str, pd.Series] = {}

    raw_mean = (
        raw_df.groupby("n_qubit", as_index=False)["fidelity"]
        .mean()
        .sort_values("n_qubit")
    )
    if not raw_mean.empty:
        values = pd.to_numeric(raw_mean["fidelity"], errors="coerce")
        series["Physical"] = pd.Series(
            1.0 - values.to_numpy(dtype=float),
            index=raw_mean["n_qubit"].astype(int),
        ).dropna()

    star_data = _select_star_comparison_setting(star_df)
    if not star_data.empty and "code_distance" in star_data.columns:
        star_data = star_data.copy()
        star_data["n_qubit"] = star_data["qubit_layout"].apply(get_n_qubit)
        star_data["fidelity"] = pd.to_numeric(star_data["fidelity"], errors="coerce")
        star_data = star_data.dropna(subset=["n_qubit", "fidelity"])
        for d in sorted(star_data["code_distance"].dropna().astype(int).unique()):
            sd = star_data[star_data["code_distance"] == d]
            means = sd.groupby("n_qubit")["fidelity"].mean().sort_index()
            series[f"STAR d={d}"] = (1.0 - means).dropna()

    if t_cultivation_df is not None and not t_cultivation_df.empty:
        t_df = _select_t_cultivation_comparison_data(t_cultivation_df)
        if t_df is None:
            return series
        t_df["n_qubit"] = t_df["qubit_layout"].apply(get_n_qubit)
        t_df["fidelity_total"] = pd.to_numeric(t_df["fidelity_total"], errors="coerce")
        t_df = t_df.dropna(subset=["n_qubit", "fidelity_total"])
        for d in sorted(t_df["code_distance"].dropna().astype(int).unique()):
            sd = t_df[t_df["code_distance"] == d]
            means = sd.groupby("n_qubit")["fidelity_total"].mean().sort_index()
            series[f"T-cultivation d={d}"] = (1.0 - means).dropna()

    return series


def _fidelity_to_infidelity(value: float) -> float:
    return max(0.0, min(1.0, 1.0 - float(value)))


def _format_log10_infidelity(infidelity: float) -> str:
    if infidelity <= 0:
        return "n/a"
    return f"{np.log10(infidelity):.3f}"


def _fidelity_stats_to_infidelity(stats: pd.DataFrame) -> pd.DataFrame:
    """Map fidelity mean/min/max to infidelity mean/min/max."""
    out = stats.copy()
    out["mean"] = 1.0 - stats["mean"]
    out["min"] = 1.0 - stats["max"]
    out["max"] = 1.0 - stats["min"]
    return out


def _print_per_case_overall_infidelity(raw_df, star_df, t_cultivation_df):
    """Log mean/min/max infidelity and log10(mean) for each plotted overall case."""
    print("\nPer-case overall infidelity (1 - fidelity):")

    raw_stats = (
        raw_df.groupby("n_qubit", as_index=True)["fidelity"]
        .agg(["mean", "min", "max"])
        .sort_index()
    )
    if not raw_stats.empty:
        inf = _fidelity_stats_to_infidelity(raw_stats)
        print("  [Physical]")
        for n_qubit, row in inf.iterrows():
            print(
                f"    n_qubit={int(n_qubit)}: "
                f"mean={row['mean']:.6e}, "
                f"min={row['min']:.6e}, "
                f"max={row['max']:.6e}, "
                f"log10(mean)={_format_log10_infidelity(row['mean'])}"
            )

    star_data = _select_star_comparison_setting(star_df)
    if not star_data.empty and "code_distance" in star_data.columns:
        star_data = star_data.copy()
        star_data["n_qubit"] = star_data["qubit_layout"].apply(get_n_qubit)
        star_data["fidelity"] = pd.to_numeric(star_data["fidelity"], errors="coerce")
        star_data = star_data.dropna(subset=["n_qubit", "fidelity"])
        for d in sorted(star_data["code_distance"].dropna().astype(int).unique()):
            sd = star_data[star_data["code_distance"] == d]
            stats = (
                sd.groupby("n_qubit", as_index=True)["fidelity"]
                .agg(["mean", "min", "max"])
                .sort_index()
            )
            if stats.empty:
                continue
            inf = _fidelity_stats_to_infidelity(stats)
            print(f"  [STAR d={d}]")
            for n_qubit, row in inf.iterrows():
                print(
                    f"    n_qubit={int(n_qubit)}: "
                    f"mean={row['mean']:.6e}, "
                    f"min={row['min']:.6e}, "
                    f"max={row['max']:.6e}, "
                    f"log10(mean)={_format_log10_infidelity(row['mean'])}"
                )

    if t_cultivation_df is not None and not t_cultivation_df.empty:
        t_df = _select_t_cultivation_comparison_data(t_cultivation_df)
        if t_df is not None and not t_df.empty:
            t_df = t_df.copy()
            t_df["n_qubit"] = t_df["qubit_layout"].apply(get_n_qubit)
            t_df["fidelity_total"] = pd.to_numeric(
                t_df["fidelity_total"], errors="coerce"
            )
            t_df = t_df.dropna(subset=["n_qubit", "fidelity_total"])
            for d in sorted(t_df["code_distance"].dropna().astype(int).unique()):
                sd = t_df[t_df["code_distance"] == d]
                stats = (
                    sd.groupby("n_qubit", as_index=True)["fidelity_total"]
                    .agg(["mean", "min", "max"])
                    .sort_index()
                )
                if stats.empty:
                    continue
                inf = _fidelity_stats_to_infidelity(stats)
                print(f"  [T-cultivation d={d}]")
                for n_qubit, row in inf.iterrows():
                    print(
                        f"    n_qubit={int(n_qubit)}: "
                        f"mean={row['mean']:.6e}, "
                        f"min={row['min']:.6e}, "
                        f"max={row['max']:.6e}, "
                        f"log10(mean)={_format_log10_infidelity(row['mean'])}"
                    )


def _mean_component_infidelities(
    df: pd.DataFrame,
    components: list[tuple[str, str, str]],
) -> list[tuple[str, float]]:
    parts: list[tuple[str, float]] = []
    for col, label, _color in components:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if vals.empty:
            continue
        mean_inf = float(np.mean([_fidelity_to_infidelity(v) for v in vals]))
        parts.append((label, mean_inf))
    return parts


def _print_per_case_breakdown_infidelity(raw_df, star_df, t_cultivation_df):
    """Log stacked-bar component infidelities for each plotted breakdown case."""
    print("\nPer-case infidelity breakdown (stacked-bar components):")

    raw_components = [
        ("fidelity_cz", "CZ", "#4C78A8"),
        ("fidelity_1q", "1Q", "#F58518"),
        ("fidelity_move", "Move", "#54A24B"),
        ("fidelity_init", "Init", "#E45756"),
        ("fidelity_measurement", "Measurement", "#72B7B2"),
        ("fidelity_idle", "Idle", "#9467BD"),
    ]
    print("  [Raw]")
    for n_qubit in sorted(raw_df["n_qubit"].dropna().astype(int).unique()):
        sdf = raw_df[raw_df["n_qubit"] == n_qubit]
        parts = _mean_component_infidelities(sdf, raw_components)
        total = sum(v for _, v in parts)
        detail = ", ".join(f"{label}={val:.6e}" for label, val in parts)
        print(
            f"    n_qubit={int(n_qubit)}: {detail}, "
            f"total={total:.6e}, log10(total)={_format_log10_infidelity(total)}"
        )

    star_components = [
        ("fidelity_cnot", "CNOT", "#4C78A8"),
        ("fidelity_1q", "H", "#8C564B"),
        ("fidelity_of_rz_injection", "Rz(theta)", "#C44E52"),
        ("fidelity_of_rz_teleportaion", "Teleportation-CNOT", "#F28E2B"),
        ("fidelity_of_rz_s", "Rz-S", "#59A14F"),
        ("fidelity_idle", "Idle", "#4DBBD5"),
    ]
    star_data = _select_star_comparison_setting(star_df)
    if not star_data.empty and "code_distance" in star_data.columns:
        star_data = star_data.copy()
        star_data["n_qubit"] = star_data["qubit_layout"].apply(get_n_qubit)
        print("  [STAR]")
        for n_qubit in sorted(star_data["n_qubit"].dropna().astype(int).unique()):
            for d in sorted(star_data["code_distance"].dropna().astype(int).unique()):
                sdf = star_data[
                    (star_data["n_qubit"] == n_qubit)
                    & (star_data["code_distance"] == d)
                ]
                if sdf.empty:
                    continue
                parts = _mean_component_infidelities(sdf, star_components)
                total = sum(v for _, v in parts)
                detail = ", ".join(f"{label}={val:.6e}" for label, val in parts)
                print(
                    f"    d={int(d)}, n_qubit={int(n_qubit)}: {detail}, "
                    f"total={total:.6e}, log10(total)={_format_log10_infidelity(total)}"
                )

    if t_cultivation_df is not None and not t_cultivation_df.empty:
        t_df = _select_t_cultivation_comparison_data(t_cultivation_df)
        if t_df is not None and not t_df.empty:
            t_components = [
                ("fidelity_cnot", "CNOT", "#4C78A8"),
                ("fidelity_h", "H", "#8C564B"),
                ("fidelity_of_rz_teleportaion", "Teleportation-CNOT", "#F58518"),
                ("fidelity_of_rz_s", "Rz-S", "#54A24B"),
                ("fidelity_of_rz_h", "Rz-H", "#BCBD22"),
                ("fidelity_of_t_gate", "T state", "#E45756"),
                ("fidelity_synthesis", "Rz approx.", "#9467BD"),
                ("fidelity_idle", "Idle", "#4DBBD5"),
            ]
            t_df = t_df.copy()
            t_df["n_qubit"] = t_df["qubit_layout"].apply(get_n_qubit)
            print("  [T-cultivation]")
            for n_qubit in sorted(t_df["n_qubit"].dropna().astype(int).unique()):
                for d in sorted(t_df["code_distance"].dropna().astype(int).unique()):
                    sdf = t_df[
                        (t_df["n_qubit"] == n_qubit) & (t_df["code_distance"] == d)
                    ]
                    if sdf.empty:
                        continue
                    parts = _mean_component_infidelities(sdf, t_components)
                    total = sum(v for _, v in parts)
                    detail = ", ".join(f"{label}={val:.6e}" for label, val in parts)
                    print(
                        f"    d={int(d)}, n_qubit={int(n_qubit)}: {detail}, "
                        f"total={total:.6e}, "
                        f"log10(total)={_format_log10_infidelity(total)}"
                    )


def _print_infidelity_report(raw_df, star_df, t_cultivation_df):
    """Log per-case infidelity values used by the comparison figures."""
    _print_per_case_overall_infidelity(raw_df, star_df, t_cultivation_df)
    _print_per_case_breakdown_infidelity(raw_df, star_df, t_cultivation_df)


def _print_pairwise_infidelity_improvements(raw_df, star_df, t_cultivation_df):
    """Print pairwise lower-infidelity factors between every overall curve."""
    series = _collect_overall_infidelity_series(raw_df, star_df, t_cultivation_df)
    labels = sorted(series)
    if len(labels) < 2:
        return

    print("\nPairwise infidelity improvement between overall curves:")
    for i, left in enumerate(labels):
        for right in labels[i + 1 :]:
            joined = pd.concat([series[left], series[right]], axis=1, join="inner")
            joined.columns = [left, right]
            joined = joined.dropna()
            joined = joined[(joined[left] > 0) & (joined[right] > 0)]
            if joined.empty:
                continue
            # Geometric mean is less dominated by the largest system size on a
            # log-scale infidelity plot.
            left_mean = float(np.exp(np.log(joined[left]).mean()))
            right_mean = float(np.exp(np.log(joined[right]).mean()))
            if left_mean <= right_mean:
                better, worse = left, right
                factor = right_mean / left_mean
            else:
                better, worse = right, left
                factor = left_mean / right_mean
            qubits = ", ".join(str(int(q)) for q in joined.index)
            print(
                f"  {better} is {factor:.2f}x lower infidelity than {worse} "
                f"(common n={qubits})"
            )


def _populate_overall_ax(
    ax,
    raw_df,
    star_df,
    t_cultivation_df,
    *,
    include_raw: bool,
    as_infidelity: bool = False,
    architecture_distance_colors: dict[str, dict[int, str]] | None = None,
):
    """Render STAR / T-cultivation / (optionally) raw curves on ``ax``.

    All fidelities here already include the SE_q-based idle term: the STAR
    simulator returns ``fidelity`` and the T-cultivation simulator returns
    ``fidelity_total`` with idle (and gridsynth synthesis for T) folded in.

    When ``as_infidelity`` is True, ``1 - fidelity`` is plotted instead, with
    the y-axis flipped to log scale by the caller.
    """

    def _to_y(series):
        return (1.0 - series) if as_infidelity else series

    if architecture_distance_colors is None:
        architecture_distance_colors = _build_architecture_distance_colors(
            star_df, t_cultivation_df
        )

    if include_raw:
        raw_mean = (
            raw_df.groupby("n_qubit", as_index=False)["fidelity"]
            .mean()
            .sort_values("n_qubit")
        )
        ax.plot(
            raw_mean["n_qubit"],
            _to_y(raw_mean["fidelity"]),
            linewidth=3,
            markersize=10,
            label="Physical",
            alpha=0.7,
            **_METHOD_STYLES["Physical"],
        )

    star_data = _select_star_comparison_setting(star_df)
    if not star_data.empty:
        star_data["n_qubit"] = star_data["qubit_layout"].apply(get_n_qubit)
        star_data["fidelity"] = pd.to_numeric(star_data["fidelity"], errors="coerce")
        star_data = star_data.dropna(subset=["n_qubit", "fidelity"])

        for d in sorted(star_data["code_distance"].dropna().astype(int).unique()):
            sd = star_data[star_data["code_distance"] == d].copy()
            if sd.empty:
                continue
            grouped = sd.groupby("n_qubit")["fidelity"]
            means = grouped.mean().sort_index()
            mins = grouped.min().reindex(means.index)
            maxs = grouped.max().reindex(means.index)
            # When plotting infidelity, ``1 - fidelity`` flips min/max ordering.
            y_means = _to_y(means)
            y_lo = _to_y(maxs) if as_infidelity else mins
            y_hi = _to_y(mins) if as_infidelity else maxs
            color = architecture_distance_colors["STAR"].get(d)
            line = ax.plot(
                means.index,
                y_means.values,
                color=color,
                linewidth=2,
                markersize=8,
                label=f"STAR d={d}",
                alpha=0.85,
                **_METHOD_STYLES["STAR"],
            )[0]
            ax.fill_between(
                means.index,
                y_lo.values,
                y_hi.values,
                color=line.get_color(),
                alpha=0.15,
            )

    if t_cultivation_df is not None and not t_cultivation_df.empty:
        t_df = _select_t_cultivation_comparison_data(t_cultivation_df)
        if t_df is None or t_df.empty:
            return
        t_df["n_qubit"] = t_df["qubit_layout"].apply(get_n_qubit)
        t_df["fidelity_total"] = pd.to_numeric(t_df["fidelity_total"], errors="coerce")
        t_df = t_df.dropna(subset=["n_qubit", "fidelity_total"])

        for code_distance, sdf in t_df.groupby("code_distance"):
            grouped = sdf.groupby("n_qubit")["fidelity_total"]
            means = grouped.mean().sort_index()
            mins = grouped.min().reindex(means.index)
            maxs = grouped.max().reindex(means.index)
            y_means = _to_y(means)
            y_lo = _to_y(maxs) if as_infidelity else mins
            y_hi = _to_y(mins) if as_infidelity else maxs
            d = int(code_distance)
            color = architecture_distance_colors["T-cultivation"].get(d)
            line = ax.plot(
                means.index,
                y_means.values,
                color=color,
                linewidth=2,
                markersize=8,
                label=f"T-cultivation d={d}",
                alpha=0.9,
                **_METHOD_STYLES["T-cultivation"],
            )[0]
            ax.fill_between(
                means.index,
                y_lo.values,
                y_hi.values,
                color=line.get_color(),
                alpha=0.12,
            )

    ax.set_xlabel("Number of Qubits", fontsize=_FIG_FONT_SIZE)
    ax.tick_params(axis="both", labelsize=_FIG_FONT_SIZE)
    ax.grid(True, alpha=0.3, which="both" if as_infidelity else "major")


def _plot_overall_infidelity(
    raw_df,
    star_df,
    output_dir,
    t_cultivation_df=None,
    *,
    include_raw: bool = True,
    filename=None,
):
    """Overall infidelity (``1 - fidelity``) on a log y-axis."""
    fig, ax = plt.subplots(figsize=(10, 6.4))
    architecture_distance_colors = _build_architecture_distance_colors(
        star_df, t_cultivation_df
    )
    _populate_overall_ax(
        ax,
        raw_df,
        star_df,
        t_cultivation_df,
        include_raw=include_raw,
        as_infidelity=True,
        architecture_distance_colors=architecture_distance_colors,
    )
    ax.set_yscale("log")
    ax.set_ylabel("Mean Infidelity", fontsize=_FIG_FONT_SIZE)
    ax.set_title("Overall Infidelity Comparison", fontsize=_FIG_FONT_SIZE)
    _add_overall_legends(
        ax,
        include_raw=include_raw,
        architecture_distance_colors=architecture_distance_colors,
    )
    fig.subplots_adjust(right=0.96)

    if filename is None:
        filename = (
            "overall_infidelity_comparison.pdf"
            if include_raw
            else "overall_infidelity_comparison_no_raw.pdf"
        )
    output_path = os.path.join(output_dir, filename)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def main():
    print("=" * 80)
    print("FIDELITY COMPARISON PLOTTING")
    print("=" * 80)

    output_dir = "output/figures"
    # Only the overall infidelity curve (figure 12) is plotted; the
    # per-error-source breakdowns are printed by ``_print_infidelity_report``.
    os.makedirs(output_dir, exist_ok=True)

    print(
        "Using comparison filters: "
        f"placement={_COMPARISON_PLACEMENT}, "
        f"n_aods={_COMPARISON_N_AODS}, "
        f"STAR SETTINGS[{_STAR_COMPARISON_SETTING_INDEX}]={_STAR_COMPARISON_SETTING}, "
        f"T settings={_T_COMPARISON_SETTINGS}"
    )

    print("Loading data...")
    raw_df, star_df, t_df = load_data()
    print(
        f"Loaded raw={len(raw_df)}, star={len(star_df)}, "
        f"t_cultivation={0 if t_df is None else len(t_df)}"
    )
    _print_infidelity_report(raw_df, star_df, t_df)
    _print_pairwise_infidelity_improvements(raw_df, star_df, t_df)

    print("\n1. Plot figure 12: overall execution infidelity (log y)...")
    _plot_overall_infidelity(
        raw_df,
        star_df,
        output_dir,
        t_cultivation_df=t_df,
        filename="fig12_overall_infidelity.pdf",
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
