"""Paper figure 9: runtime decomposition for STAR and T-state cultivation.

Stacked bars split the end-to-end execution time at d = 9 into resource
preparation and movement components, for one and five AODs.

Reads the profiling CSVs written by the evaluation sweeps in ``script/``
(``evaluation_fidelity_star.py``, ``evaluation_fidelity_t_cultivation.py``),
so run those first.
"""

import os
import sys

# Repo root (two levels up from script/figures/) so ``src`` is importable when
# this file is run directly, e.g. ``uv run script/figures/<name>.py``.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import (
    FuncFormatter,
)

_FIG_FONT_SIZE = 28
_FIG_AXIS_DARK = "0.12"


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
        "figure.titlesize": _FIG_FONT_SIZE,
    }
)

# (placement, prepare_lookahead_angles, trivial_return, consider_skip_rus,
#  decompose_move, parallel_execution) — keep in sync with evaluation_fidelity_star.py
# The static baseline (``static_schedule`` column of the sweep CSVs) is selected
# with the sentinel ``STATIC_SCHEDULE`` in the ``trivial_return`` slot; see
# ``_normalize_config_types``.
STATIC_SCHEDULE = "static_schedule"
# T-cultivation rows with resource rematerialization (``rematerialize`` column)
# are selected with this sentinel in the ``redistribute_stage1_success`` slot.
REDIST_AND_REMATERIALIZE = "redist+rematerialize"

RESULT_COLS = ["total_time", "movement_time", "return_movement_time"]

STAR_T_GRID_COMPARISON_CODE_DISTANCE: int = 9


# T setting-study: configure placement per ablation entry (like STAR `SETTINGS`).

# Full FT-Weave configuration for T cultivation: interleaved layout, rebatched
# return, check-stage redistribution and resource rematerialization.
T_CULTIVATION_MAIN_COMPILE_SETTING: tuple[str, bool, bool, bool] = (
    "col_based",
    False,
    True,
    REDIST_AND_REMATERIALIZE,
)

# Runtime stacked-bar profile: col_based, compare AOD = 1 vs 5 at best compile setting.
RUNTIME_PROFILE_AODS: tuple[int, ...] = (1, 5)
RUNTIME_PROFILE_AOD_HATCH: dict[int, str | None] = {1: None, 5: "///"}
# STAR runtime profile: the full FT-Weave configuration (interleaved layout,
# optimized return with move decomposition, rematerialization, synchronous,
# no lookahead angles).
RUNTIME_PROFILE_STAR_SETTING: tuple = (
    "col_based",
    False,
    False,
    2,
    True,
    False,
)


_RUNTIME_PROFILE_MOVE_COMPONENTS: list[tuple[str, str, str]] = [
    ("forward_move_mean", "Forward move", "#4C78A8"),
    ("return_move_mean", "Return move", "#9ECAE9"),
]
_RUNTIME_PROFILE_T_COMPONENTS: list[tuple[str, str, str]] = [
    *_RUNTIME_PROFILE_MOVE_COMPONENTS,
    ("stage1_mean", "Check Stage", "#F5B318BD"),
    ("stage2_mean", "Escape Stage", "#B1BC1B"),
    ("rus_mean", "CNOT", "#54A24B"),
    ("clifford_mean", "Clifford", "#B279A2"),
]
_RUNTIME_PROFILE_STAR_COMPONENTS: list[tuple[str, str, str]] = [
    *_RUNTIME_PROFILE_MOVE_COMPONENTS,
    ("tmr_mean", "TMR", "#F58518"),
    ("rus_mean", "CNOT", "#54A24B"),
]

# The cultivation panel stacks the exclusive times of a rotation layer: every
# instant is counted once, for the first activity in progress in the order
# check stage, escape stage, forward move, return move, CNOT, Clifford gate
# (``_T_PROFILE_PRIORITY`` in ``src/t_cultivation/general_circuit_t.py``), so
# the stack sums to the execution time of figure 8.
_T_PROFILING_REQUIRED_COLS: tuple[str, ...] = (
    "total_time",
    "exclusive_movement_time",
    "exclusive_return_movement_time",
    "exclusive_stage1_time",
    "exclusive_stage2_time",
    "exclusive_cnot_time",
    "exclusive_clifford_time",
    "exclusive_other_time",
)

_RUNTIME_PROFILE_STACK_RTOL: float = 0.01
_RUNTIME_PROFILE_STACK_ATOL: float = 1.0
# Ideal per-leg movement time: half of measured CNOT circuit time per leg.
_MOVEMENT_OPTIMAL_CNOT_LEG_FRACTION: float = 0.5

SHOW_T_CULTIVATION_D13 = False
T_CULTIVATION_RUNTIME_LINE_SETTINGS: list[tuple[int, float, int]] = [
    (9, 1e-8, 2),
    (13, 1e-8, 4),
]

_T_SETTING_ABLATION_GRID: list[tuple[str, bool, bool, bool]] = [
    # (placement, trivial_return, decompose_move, redistribute_stage1_success)
    ("seperate_region_row", STATIC_SCHEDULE, False, False),  # Static baseline
    ("seperate_region_row", True, False, False),  # + dynamic state assignment
    ("seperate_region_row", False, True, False),  # + Opt. move (same placement)
    # ("col_based", True, False, False),  # Opt. microarch. (microarchitecture comparison)
    ("col_based", False, True, False),  # + Opt. move
    ("col_based", False, True, True),  # + Opt. patch redist.
    ("col_based", False, True, REDIST_AND_REMATERIALIZE),  # + rematerialization
]


_XLABEL_N_LOGICAL_QUBITS = "Number of logical qubits (= number of factories)."
_YLABEL_QEC_CYCLES = "QEC cycles"


def _setting_filter(df: pd.DataFrame, setting: tuple) -> pd.Series:
    placement, prepare_lookahead, trivial_return, skip_rus, decompose_move, parallel = (
        setting
    )
    mask = (df["placement"].astype(str).str.strip() == str(placement).strip()) & (
        df["trivial_return"] == trivial_return
    )
    mask &= df["consider_skip_rus"] == skip_rus
    mask &= df["decompose_move"] == decompose_move
    mask &= df["parallel_execution"] == parallel
    if "prepare_lookahead_angles" in df.columns:
        mask &= df["prepare_lookahead_angles"] == prepare_lookahead
    else:
        mask &= prepare_lookahead is True
    return mask


def aggregate_full_trotter(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate consecutive Rz rounds into one full-trotter-step row."""
    if "round" not in df.columns:
        raise ValueError(
            "Input dataframe must contain 'round' column for full trotter."
        )

    config_cols = [
        "n_qubits",
        "qubit_cols",
        "qubit_rows",
        "code_distance",
        "placement",
        "n_aods",
        "consider_skip_rus",
        "trivial_return",
        "decompose_move",
        "parallel_execution",
        "prepare_lookahead_angles",
    ]
    for optional in (
        "trial",
        "fidelity_target",
        "factory_physical_size",
        "redistribute_stage1_success",
    ):
        if optional in df.columns and optional not in config_cols:
            config_cols.append(optional)

    work = df.copy().reset_index(drop=False).rename(columns={"index": "_row_order"})
    work["trotter_id"] = work.groupby(config_cols)["round"].transform(
        lambda s: (s == 0).cumsum() - 1
    )

    value_cols_sum = [
        "total_time",
        "movement_time",
        "return_movement_time",
        "stage1_time",
        "stage2_time",
        "TMR_round",
        "RUS_round",
        "n_cnot",
        "exclusive_movement_time",
        "exclusive_return_movement_time",
        "exclusive_stage1_time",
        "exclusive_stage2_time",
        "exclusive_cnot_time",
        "exclusive_clifford_time",
        "exclusive_other_time",
    ]
    value_cols_avg = ["max_rus_per_qubit", "avg_rus_per_qubit"]
    agg_spec = {col: "sum" for col in value_cols_sum if col in work.columns}
    agg_spec.update({col: "mean" for col in value_cols_avg if col in work.columns})

    full = (
        work.groupby(config_cols + ["trotter_id"], as_index=False)
        .agg(agg_spec)
        .sort_values(config_cols + ["trotter_id"])
    )
    full["round"] = "full"
    return full


def _star_full_trotter_dict(star_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"full_trotter": aggregate_full_trotter(star_df)}


def _format_y_tick_thousands(value: float, _pos: float) -> str:
    scaled = value / 1000.0
    if abs(scaled) < 1e-9:
        return "0"
    if abs(scaled - round(scaled)) < 1e-6:
        return str(int(round(scaled)))
    return f"{scaled:g}"


def _apply_y_axis_thousands(axes: list) -> None:
    formatter = FuncFormatter(_format_y_tick_thousands)
    for ax in axes:
        ax.yaxis.set_major_formatter(formatter)


def _coerce_result_cols_numeric(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = RESULT_COLS + [
        "stage1_time",
        "stage2_time",
        "TMR_round",
        "RUS_round",
        "n_cnot",
        "exclusive_movement_time",
        "exclusive_return_movement_time",
        "exclusive_stage1_time",
        "exclusive_stage2_time",
        "exclusive_cnot_time",
        "exclusive_clifford_time",
        "exclusive_other_time",
        "max_rus_per_qubit",
        "avg_rus_per_qubit",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _normalize_config_types(df: pd.DataFrame) -> pd.DataFrame:
    bool_cols = [
        "trivial_return",
        "decompose_move",
        "parallel_execution",
        "prepare_lookahead_angles",
        "redistribute_stage1_success",
    ]
    for col in bool_cols:
        if col in df.columns:
            if df[col].dtype == object:
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .map({"true": True, "false": False})
                )
            else:
                df[col] = df[col].astype(bool)

    if "static_schedule" in df.columns:
        # Fold the static-schedule flag into ``trivial_return`` so a setting
        # tuple can select it with the ``STATIC_SCHEDULE`` sentinel.
        static = df["static_schedule"].astype(str).str.strip().str.lower() == "true"
        if static.any():
            df["trivial_return"] = df["trivial_return"].astype(object)
            df.loc[static, "trivial_return"] = STATIC_SCHEDULE

    if "rematerialize" in df.columns and "redistribute_stage1_success" in df.columns:
        remat = df["rematerialize"].astype(str).str.strip().str.lower() == "true"
        if remat.any():
            df["redistribute_stage1_success"] = df["redistribute_stage1_success"].astype(
                object
            )
            df.loc[remat, "redistribute_stage1_success"] = REDIST_AND_REMATERIALIZE

    int_cols = [
        "n_qubits",
        "qubit_cols",
        "qubit_rows",
        "n_aods",
        "consider_skip_rus",
        "round",
        "code_distance",
    ]
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _build_layer_frames(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    work = df.copy()
    default_cols = {
        "consider_skip_rus": 0,
        "trivial_return": False,
        "decompose_move": False,
        "parallel_execution": False,
        "prepare_lookahead_angles": True,
    }
    for col, default_val in default_cols.items():
        if col not in work.columns:
            work[col] = default_val
    return {"full_trotter": aggregate_full_trotter(work)}


def _dedupe_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.columns.duplicated().any():
        return df.loc[:, ~df.columns.duplicated()].copy()
    return df


def _t_cultivation_runtime_line_settings() -> list[tuple[int, float, int]]:
    if SHOW_T_CULTIVATION_D13:
        return T_CULTIVATION_RUNTIME_LINE_SETTINGS
    return [
        setting
        for setting in T_CULTIVATION_RUNTIME_LINE_SETTINGS
        if int(setting[0]) != 13
    ]


def _filter_t_cultivation_d13_for_plots(df: pd.DataFrame) -> pd.DataFrame:
    if SHOW_T_CULTIVATION_D13 or "code_distance" not in df.columns:
        return df
    out = df.copy()
    cd = pd.to_numeric(out["code_distance"], errors="coerce")
    return out[cd != 13].copy()


def _mask_t_cultivation_triple(
    df: pd.DataFrame, cd: int, ft: float, fps: int
) -> pd.Series:
    cd_m = pd.to_numeric(df["code_distance"], errors="coerce").astype(int) == int(cd)
    ft_series = pd.to_numeric(df["fidelity_target"], errors="coerce")
    ft_m = np.isclose(ft_series, float(ft), rtol=1e-12, atol=1e-20)
    return cd_m & ft_m & (df["factory_physical_size"] == fps)


def _mask_t_cultivation_compile(
    df: pd.DataFrame,
    trivial_return: bool,
    decompose_move: bool,
    redistribute_stage1_success: bool,
) -> pd.Series:
    return (
        (df["trivial_return"] == trivial_return)
        & (df["decompose_move"] == decompose_move)
        & (df["redistribute_stage1_success"] == redistribute_stage1_success)
    )


def _t_setting_ablation_index(setting: tuple[str, bool, bool, bool]) -> int | None:
    """Return index in ``_T_SETTING_ABLATION_GRID`` for *setting*, or None."""
    for idx, entry in enumerate(_T_SETTING_ABLATION_GRID):
        if entry == setting:
            return int(idx)
    return None


def _runtime_profile_t_setting() -> tuple[str, bool, bool, bool]:
    """Setting used for the T-cultivation runtime-profile panel."""
    idx = _t_setting_ablation_index(T_CULTIVATION_MAIN_COMPILE_SETTING)
    if idx is not None:
        return _T_SETTING_ABLATION_GRID[idx]
    placement, tr, dm, rs = T_CULTIVATION_MAIN_COMPILE_SETTING
    return (str(placement).strip(), tr, dm, rs)


def _primary_t_triple_for_star_t_grid(
    code_distance: int,
) -> tuple[int, float, int] | None:
    for triple in _t_cultivation_runtime_line_settings():
        if int(triple[0]) == int(code_distance):
            return triple
    return None


def _normalize_placement_name(placement: str) -> str:
    return str(placement).strip()


def _validate_t_profiling_workframe(
    df: pd.DataFrame, *, context: str = ""
) -> pd.DataFrame:
    """Require measured stage/CNOT profiling columns from the evaluation CSV."""
    suffix = f" ({context})" if context else ""
    if df.empty:
        raise ValueError(f"T-cultivation profiling data is empty{suffix}.")

    _validate_t_profiling_csv_columns(df)

    work = df.copy()
    for col in _T_PROFILING_REQUIRED_COLS:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    invalid_mask = work[list(_T_PROFILING_REQUIRED_COLS)].isna().any(axis=1)
    if invalid_mask.any():
        raise ValueError(
            "T-cultivation profiling CSV has non-numeric values in required columns"
            f"{suffix} ({int(invalid_mask.sum())} row(s))."
        )

    work = work.fillna(0.0)
    if (work["exclusive_stage1_time"] + work["exclusive_stage2_time"] <= 0.0).all():
        raise ValueError(
            "T-cultivation profiling CSV has no stage-1/stage-2 time recorded"
            f"{suffix}. "
            "Re-run script/evaluation_fidelity_t_cultivation.py."
        )

    return work


def _validate_t_profiling_csv_columns(
    df: pd.DataFrame, csv_path: str | None = None
) -> None:
    """Fail fast if the T-cultivation profiling CSV lacks required columns."""
    missing = [c for c in _T_PROFILING_REQUIRED_COLS if c not in df.columns]
    if not missing:
        return
    path_hint = f" ({csv_path})" if csv_path else ""
    raise ValueError(
        "T-cultivation profiling CSV is missing required columns"
        f"{path_hint}: {missing}. "
        "Re-run script/evaluation_fidelity_t_cultivation.py to regenerate "
        "t_cultivation_fidelity_profiling_results.csv."
    )


def _runtime_profile_stack_sum(
    grouped: pd.DataFrame, component_cols: list[str]
) -> np.ndarray:
    out = np.zeros(len(grouped), dtype=float)
    for col in component_cols:
        out += grouped[col].to_numpy(dtype=float)
    return out


def _assert_runtime_profile_stack_matches_total(
    grouped: pd.DataFrame,
    component_cols: list[str],
    *,
    context: str = "",
    total_col: str = "total_mean",
) -> None:
    """Raise when stacked bar components do not sum to mean wall-clock ``total_time``."""
    stack = _runtime_profile_stack_sum(grouped, component_cols)
    total = grouped[total_col].to_numpy(dtype=float)
    if np.allclose(
        stack, total, rtol=_RUNTIME_PROFILE_STACK_RTOL, atol=_RUNTIME_PROFILE_STACK_ATOL
    ):
        return
    diff = stack - total
    bad = ~np.isclose(
        stack, total, rtol=_RUNTIME_PROFILE_STACK_RTOL, atol=_RUNTIME_PROFILE_STACK_ATOL
    )
    if not bad.any():
        return
    details = "; ".join(
        f"n={int(grouped.loc[idx, 'n_qubits'])}: stack={stack[idx]:.1f} "
        f"vs total={grouped.loc[idx, total_col]:.1f} (diff={diff[idx]:+.1f})"
        for idx in grouped.index[bad]
    )
    suffix = f" ({context})" if context else ""
    raise ValueError(
        "Runtime profile stack does not match total execution time"
        f"{suffix}: {details}"
    )


def _finalize_runtime_profile_grouped(
    grouped: pd.DataFrame,
    components: list[tuple[str, str, str]],
    *,
    context: str = "",
) -> pd.DataFrame:
    component_cols = [col for col, _label, _color in components]
    _assert_runtime_profile_stack_matches_total(
        grouped, component_cols, context=context
    )
    return grouped


def _ideal_movement_leg_time(cnot_time: float) -> float:
    """Ideal forward or return movement time given measured CNOT circuit time."""
    return float(cnot_time) * _MOVEMENT_OPTIMAL_CNOT_LEG_FRACTION


def _movement_optimality_gap(
    forward_actual: float,
    return_actual: float,
    cnot_time: float,
) -> dict[str, float]:
    """Ratio of measured movement legs to ideal 0.5 × CNOT circuit time."""
    cnot_time = float(cnot_time)
    forward_actual = float(forward_actual)
    return_actual = float(return_actual)
    ideal_leg = _ideal_movement_leg_time(cnot_time)
    actual_total = forward_actual + return_actual

    def _leg_gap(actual: float) -> float:
        if ideal_leg <= 0.0:
            return float("nan")
        return actual / ideal_leg

    movement_gap = float("nan") if cnot_time <= 0.0 else actual_total / cnot_time

    return {
        "cnot_time": cnot_time,
        "forward_actual": forward_actual,
        "forward_ideal": ideal_leg,
        "forward_gap": _leg_gap(forward_actual),
        "return_actual": return_actual,
        "return_ideal": ideal_leg,
        "return_gap": _leg_gap(return_actual),
        "movement_actual": actual_total,
        "movement_ideal": cnot_time,
        "movement_gap": movement_gap,
    }


def _aggregate_star_runtime_profile_by_qubits(
    df: pd.DataFrame, *, context: str = ""
) -> pd.DataFrame | None:
    """Mean forward/return move, TMR, and RUS time per ``n_qubits`` (STAR panel)."""
    if df.empty or "n_qubits" not in df.columns:
        return None
    work = df.copy()
    work["forward_move"] = pd.to_numeric(
        work.get("movement_time"), errors="coerce"
    ).fillna(0.0)
    work["return_move"] = pd.to_numeric(
        work.get("return_movement_time"), errors="coerce"
    ).fillna(0.0)
    work["tmr_time"] = 6 * pd.to_numeric(work.get("TMR_round"), errors="coerce").fillna(
        0.0
    )
    work["rus_time"] = pd.to_numeric(work.get("RUS_round"), errors="coerce").fillna(0.0)
    grouped = (
        work.groupby("n_qubits", as_index=False)
        .agg(
            forward_move_mean=("forward_move", "mean"),
            return_move_mean=("return_move", "mean"),
            tmr_mean=("tmr_time", "mean"),
            rus_mean=("rus_time", "mean"),
            total_mean=("total_time", "mean"),
        )
        .sort_values("n_qubits")
    )
    if grouped.empty:
        return None
    star_ctx = context or "STAR runtime profile"
    return _finalize_runtime_profile_grouped(
        grouped, _RUNTIME_PROFILE_STAR_COMPONENTS, context=star_ctx
    )


def _aggregate_t_runtime_profile_by_qubits(
    df: pd.DataFrame, *, context: str = ""
) -> pd.DataFrame | None:
    """Mean movement, stage-1/2, CNOT time, and ``n_cnot`` per ``n_qubits`` (T panel)."""
    if "n_qubits" not in df.columns:
        raise ValueError(
            "T-cultivation profiling data has no n_qubits column"
            f"{f' ({context})' if context else ''}."
        )
    work = _validate_t_profiling_workframe(df, context=context)
    # Time with no listed activity in progress (idle syndrome extraction only)
    # is drawn with the Clifford gates; it is zero in the evaluated runs.
    work["clifford_and_other"] = work["exclusive_clifford_time"] + work["exclusive_other_time"]
    grouped = (
        work.groupby("n_qubits", as_index=False)
        .agg(
            forward_move_mean=("exclusive_movement_time", "mean"),
            return_move_mean=("exclusive_return_movement_time", "mean"),
            stage1_mean=("exclusive_stage1_time", "mean"),
            stage2_mean=("exclusive_stage2_time", "mean"),
            rus_mean=("exclusive_cnot_time", "mean"),
            clifford_mean=("clifford_and_other", "mean"),
            other_mean=("exclusive_other_time", "mean"),
            total_mean=("total_time", "mean"),
        )
        .sort_values("n_qubits")
    )
    if grouped.empty:
        return None
    t_ctx = context or "T-cultivation runtime profile"
    return _finalize_runtime_profile_grouped(
        grouped, _RUNTIME_PROFILE_T_COMPONENTS, context=t_ctx
    )


def _star_runtime_profile_frame(
    dfs_dict_micro: dict[str, pd.DataFrame],
    code_distance: int,
    aod: int,
    *,
    setting: tuple = RUNTIME_PROFILE_STAR_SETTING,
) -> pd.DataFrame | None:
    round_name = "full_trotter"
    if round_name not in dfs_dict_micro:
        return None
    df = (
        dfs_dict_micro[round_name]
        .loc[_setting_filter(dfs_dict_micro[round_name], setting)]
        .copy()
    )
    if df.empty:
        raise ValueError(
            "No STAR profiling rows for runtime profile setting "
            f"{setting} (code_distance={code_distance}, AOD={aod})."
        )
    if "code_distance" in df.columns:
        df = df[
            pd.to_numeric(df["code_distance"], errors="coerce").astype(int)
            == int(code_distance)
        ].copy()
    if df.empty:
        raise ValueError(
            f"No STAR profiling rows at code_distance={code_distance} for setting "
            f"{setting}, AOD={aod}."
        )
    df["n_aods"] = pd.to_numeric(df["n_aods"], errors="coerce").astype(int)
    df = df[df["n_aods"] == int(aod)].copy()
    if df.empty:
        raise ValueError(
            f"No STAR profiling rows at AOD={aod} for setting {setting}, "
            f"code_distance={code_distance}."
        )
    ctx = f"STAR setting={setting}, code_distance={code_distance}, AOD={aod}"
    return _aggregate_star_runtime_profile_by_qubits(df, context=ctx)


def _t_runtime_profile_frame(
    layer_df: pd.DataFrame,
    triple: tuple[int, float, int],
    setting: tuple[str, bool, bool, bool],
    code_distance: int,
    aod: int,
) -> pd.DataFrame | None:
    work = layer_df.copy()
    if work.empty or "placement" not in work.columns:
        return None
    placement, tr, dm, rs = setting
    work["placement"] = work["placement"].astype(str).map(_normalize_placement_name)
    work = work[work["placement"] == _normalize_placement_name(placement)].copy()
    if work.empty:
        return None
    cd_t, ft, fps = triple
    mask = _mask_t_cultivation_triple(
        work, cd_t, ft, fps
    ) & _mask_t_cultivation_compile(work, tr, dm, rs)
    work = work.loc[mask].copy()
    if work.empty:
        return None
    work = work[
        pd.to_numeric(work["code_distance"], errors="coerce").astype(int)
        == int(code_distance)
    ].copy()
    work["n_aods"] = pd.to_numeric(work["n_aods"], errors="coerce").astype(int)
    work = work[work["n_aods"] == int(aod)].copy()
    if work.empty:
        return None
    ctx = f"code_distance={code_distance}, AOD={aod}, " f"setting={setting}"
    return _aggregate_t_runtime_profile_by_qubits(work, context=ctx)


def _profile_values_for_x(
    profile: pd.DataFrame, x_vals: list[int], col: str
) -> np.ndarray:
    by_qubit = profile.set_index("n_qubits")
    out = np.zeros(len(x_vals), dtype=float)
    for i, nq in enumerate(x_vals):
        if int(nq) in by_qubit.index:
            out[i] = float(by_qubit.loc[int(nq), col])
    return out


def _draw_runtime_profile_grouped_aod_bars(
    ax,
    profiles_by_aod: dict[int, pd.DataFrame | None],
    components: list[tuple[str, str, str]],
    *,
    aods: tuple[int, ...] = RUNTIME_PROFILE_AODS,
    y_axis_thousands: bool = False,
) -> None:
    """Grouped stacked bars: AOD = 1 (solid) and AOD = 5 (diagonal hatch) per qubit count."""
    available = {
        int(aod): prof
        for aod in aods
        if (prof := profiles_by_aod.get(int(aod))) is not None and not prof.empty
    }
    if not available:
        ax.axis("off")
        return

    x_vals = sorted(
        {
            int(nq)
            for prof in available.values()
            for nq in prof["n_qubits"].dropna().astype(int).unique()
        }
    )
    x_centers = np.arange(len(x_vals), dtype=float)
    n_aod = len(available)
    bar_width = 0.8 / max(n_aod, 1)
    aod_list = [int(a) for a in aods if int(a) in available]

    for aod_idx, aod in enumerate(aod_list):
        prof = available[aod]
        offset = (aod_idx - (n_aod - 1) / 2.0) * bar_width
        positions = x_centers + offset
        bottom = np.zeros(len(x_vals), dtype=float)
        hatch = RUNTIME_PROFILE_AOD_HATCH.get(int(aod))
        label_components = aod_idx == 0
        for col, label, color in components:
            values = _profile_values_for_x(prof, x_vals, col)
            ax.bar(
                positions,
                values,
                width=bar_width,
                bottom=bottom,
                label=label if label_components else None,
                color=color,
                alpha=0.92,
                hatch=hatch,
                edgecolor="white",
                linewidth=0.4,
            )
            bottom += values

    ax.set_xticks(x_centers)
    ax.set_xticklabels([str(int(v)) for v in x_vals], rotation=0)
    ax.set_ylim(bottom=0.0)
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", alpha=0.3)
    if y_axis_thousands:
        _apply_y_axis_thousands([ax])


def _runtime_profile_aod_legend_handles() -> list:
    handles: list = []
    for aod in RUNTIME_PROFILE_AODS:
        hatch = RUNTIME_PROFILE_AOD_HATCH.get(int(aod))
        if int(aod) == 1:
            label = "1 AOD"
        else:
            label = f"{int(aod)} AODs"
        handles.append(
            Patch(
                facecolor="0.75",
                edgecolor="0.35",
                hatch=hatch,
                label=label,
            )
        )
    return handles


def _print_runtime_profile_values(
    panel: str,
    profiles_by_aod: dict[int, pd.DataFrame | None],
    components: list[tuple[str, str, str]],
    *,
    code_distance: int,
    aods: tuple[int, ...] = RUNTIME_PROFILE_AODS,
    y_axis_thousands: bool = False,
) -> None:
    """Log mean execution-time components used in the runtime-profile stacked bars."""
    available = {
        int(aod): prof
        for aod in aods
        if (prof := profiles_by_aod.get(int(aod))) is not None and not prof.empty
    }
    if not available:
        return

    scale_note = " (y-axis ticks shown as ×10³)" if y_axis_thousands else ""
    print(f"\n  [Runtime profile — {panel}, d={int(code_distance)}{scale_note}]")
    for aod in aods:
        prof = available.get(int(aod))
        if prof is None:
            continue
        print(f"    AOD={int(aod)}:")
        for _, row in prof.sort_values("n_qubits").iterrows():
            nq = int(row["n_qubits"])
            parts = [
                f"{label}={float(row[col]):.6g}"
                for col, label, _color in components
                if col in row.index
            ]
            total = float(row["total_mean"])
            parts.append(f"total={total:.6g}")
            print(f"      n_qubits={nq}: " + ", ".join(parts))


def _print_movement_optimality_gap(
    panel: str,
    profiles_by_aod: dict[int, pd.DataFrame | None],
    *,
    code_distance: int,
    aods: tuple[int, ...] = RUNTIME_PROFILE_AODS,
) -> None:
    """Log movement ratio vs ideal 0.5 × measured CNOT circuit time per leg."""
    available = {
        int(aod): prof
        for aod in aods
        if (prof := profiles_by_aod.get(int(aod))) is not None and not prof.empty
    }
    if not available:
        return

    frac = _MOVEMENT_OPTIMAL_CNOT_LEG_FRACTION
    print(
        f"\n  [Movement optimality gap — {panel}, d={int(code_distance)}] "
        f"(ideal leg = {frac:g} × CNOT time; "
        f"gap = actual / ({frac:g} × CNOT time); 1.0 = optimal)"
    )
    for aod in aods:
        prof = available.get(int(aod))
        if prof is None or "rus_mean" not in prof.columns:
            continue
        print(f"    AOD={int(aod)}:")
        for _, row in prof.sort_values("n_qubits").iterrows():
            nq = int(row["n_qubits"])
            metrics = _movement_optimality_gap(
                float(row["forward_move_mean"]),
                float(row["return_move_mean"]),
                float(row["rus_mean"]),
            )
            cnot = metrics["cnot_time"]
            print(
                f"      n_qubits={nq}, CNOT={cnot:.6g}: "
                f"forward={metrics['forward_actual']:.6g}, "
                f"gap={metrics['forward_gap']:.4g} "
                f"({metrics['forward_actual']:.6g}/({cnot:.6g}×{frac:g})); "
                f"return={metrics['return_actual']:.6g}, "
                f"gap={metrics['return_gap']:.4g} "
                f"({metrics['return_actual']:.6g}/({cnot:.6g}×{frac:g})); "
                f"total movement={metrics['movement_actual']:.6g}, "
                f"gap={metrics['movement_gap']:.4g} "
                f"({metrics['movement_actual']:.6g}/{cnot:.6g})"
            )


def _plot_star_t_runtime_profile_figure(
    dfs_dict_micro: dict[str, pd.DataFrame],
    t_layers_ablation: dict[str, pd.DataFrame],
    output_dir: str,
    *,
    code_distance: int = STAR_T_GRID_COMPARISON_CODE_DISTANCE,
    aods: tuple[int, ...] = RUNTIME_PROFILE_AODS,
    t_setting_idx: int | None = None,
    verbose: bool = True,
) -> None:
    """Stacked runtime bars: STAR (top) vs T-cultivation (bottom), AOD 1 vs 5 grouped."""

    def _has_profile(profiles: dict[int, pd.DataFrame | None]) -> bool:
        return any(prof is not None and not prof.empty for prof in profiles.values())

    os.makedirs(output_dir, exist_ok=True)
    cd = int(code_distance)
    round_name = "full_trotter"
    star_profiles = {
        int(aod): _star_runtime_profile_frame(
            dfs_dict_micro, cd, int(aod), setting=RUNTIME_PROFILE_STAR_SETTING
        )
        for aod in aods
    }
    triple = _primary_t_triple_for_star_t_grid(cd)
    t_profiles: dict[int, pd.DataFrame | None] = {int(aod): None for aod in aods}
    t_profile_setting = _runtime_profile_t_setting()
    if t_setting_idx is not None and 0 <= int(t_setting_idx) < len(
        _T_SETTING_ABLATION_GRID
    ):
        t_profile_setting = _T_SETTING_ABLATION_GRID[int(t_setting_idx)]
    if triple is not None and round_name in t_layers_ablation:
        for aod in aods:
            t_profiles[int(aod)] = _t_runtime_profile_frame(
                t_layers_ablation[round_name],
                triple,
                t_profile_setting,
                cd,
                int(aod),
            )
        if verbose and not _has_profile(t_profiles):
            print(
                "Runtime profile: no T-cultivation rows for "
                f"setting={t_profile_setting}, d={cd}, AOD in {aods}."
            )

    if not _has_profile(star_profiles) and not _has_profile(t_profiles):
        if verbose:
            print(f"Skipping runtime profile: no data at d={cd}, AOD in {aods}.")
        return

    if verbose:
        if _has_profile(star_profiles):
            _print_runtime_profile_values(
                "STAR",
                star_profiles,
                _RUNTIME_PROFILE_STAR_COMPONENTS,
                code_distance=cd,
                aods=aods,
            )
        if _has_profile(t_profiles):
            _print_runtime_profile_values(
                "T-cultivation",
                t_profiles,
                _RUNTIME_PROFILE_T_COMPONENTS,
                code_distance=cd,
                aods=aods,
                y_axis_thousands=True,
            )
        if _has_profile(star_profiles):
            _print_movement_optimality_gap(
                "STAR", star_profiles, code_distance=cd, aods=aods
            )
        if _has_profile(t_profiles):
            _print_movement_optimality_gap(
                "T-cultivation", t_profiles, code_distance=cd, aods=aods
            )

    fig, axes = plt.subplots(2, 1, figsize=(10.2, 9.6), squeeze=False)
    legend_fs = _FIG_FONT_SIZE - 4
    panel_title_fs = _FIG_FONT_SIZE - 1

    if _has_profile(star_profiles):
        _draw_runtime_profile_grouped_aod_bars(
            axes[0, 0], star_profiles, _RUNTIME_PROFILE_STAR_COMPONENTS, aods=aods
        )
        axes[0, 0].set_title("STAR", loc="left", fontsize=panel_title_fs, pad=8)
    else:
        axes[0, 0].set_title(
            "STAR (no data)", loc="left", fontsize=panel_title_fs, pad=8
        )
        axes[0, 0].axis("off")

    if _has_profile(t_profiles):
        _draw_runtime_profile_grouped_aod_bars(
            axes[1, 0],
            t_profiles,
            _RUNTIME_PROFILE_T_COMPONENTS,
            aods=aods,
            y_axis_thousands=True,
        )
        axes[1, 0].set_title(
            r"$T$-state cultivation.",
            loc="left",
            fontsize=panel_title_fs,
            pad=8,
        )
    else:
        axes[1, 0].set_title(
            r"$T$-state cultivation. (no data)",
            loc="left",
            fontsize=panel_title_fs,
            pad=8,
        )
        axes[1, 0].axis("off")

    axes[0, 0].set_ylabel(_YLABEL_QEC_CYCLES, fontsize=_FIG_FONT_SIZE, labelpad=2)
    axes[1, 0].set_ylabel(_YLABEL_QEC_CYCLES, fontsize=_FIG_FONT_SIZE, labelpad=2)
    if _has_profile(t_profiles):
        # Place ×10³ inside the axes so it stays clear of the left title / (b) tag.
        axes[1, 0].text(
            0.01,
            0.98,
            r"$\times 10^{3}$",
            transform=axes[1, 0].transAxes,
            ha="left",
            va="top",
            fontsize=_FIG_FONT_SIZE - 4,
            color=_FIG_AXIS_DARK,
            clip_on=False,
        )
    for row in range(2):
        axes[row, 0].tick_params(axis="both", which="major", pad=1)
    axes[1, 0].set_xlabel(
        _XLABEL_N_LOGICAL_QUBITS, fontsize=_FIG_FONT_SIZE, labelpad=2
    )

    # Full-width column; leave a short footer for the shared legend.
    fig.tight_layout(pad=0.30, h_pad=0.65)
    fig.subplots_adjust(top=0.94, bottom=0.11, left=0.13, right=0.98, hspace=0.40)

    # (a)/(b) centered above each y-axis label (left of the axes frame).
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, letter in ((axes[0, 0], "a"), (axes[1, 0], "b")):
        ylabel_bb = ax.yaxis.label.get_window_extent(renderer).transformed(
            ax.transAxes.inverted()
        )
        ax.text(
            0.5 * (ylabel_bb.x0 + ylabel_bb.x1),
            1.02,
            f"({letter})",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=_FIG_FONT_SIZE,
            fontweight="bold",
            color=_FIG_AXIS_DARK,
            clip_on=False,
            zorder=40,
        )

    seen_labels: set[str] = set()
    legend_handles: list = []
    for _components in (
        _RUNTIME_PROFILE_STAR_COMPONENTS,
        _RUNTIME_PROFILE_T_COMPONENTS,
    ):
        for _col, label, color in _components:
            if label in seen_labels:
                continue
            seen_labels.add(label)
            legend_handles.append(
                Line2D([0], [0], color=color, linewidth=4, label=label)
            )
    legend_handles.extend(_runtime_profile_aod_legend_handles())

    # Park the legend just under the x-axis label (measured after layout).
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bot = axes[1, 0].get_position()
    xlabel_bb = (
        axes[1, 0]
        .xaxis.label.get_window_extent(renderer)
        .transformed(fig.transFigure.inverted())
    )
    legend_top = float(xlabel_bb.y0) - 0.008
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5 * (bot.x0 + bot.x1) - 0.03, legend_top),
        ncol=4,
        fontsize=legend_fs,
        frameon=True,
        handlelength=1.0,
        handleheight=0.65,
        columnspacing=1.0,
        handletextpad=0.4,
        labelspacing=0.28,
        borderpad=0.28,
    )

    out_path = os.path.join(output_dir, f"fig09_runtime_profiles_d{cd}.pdf")
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    if verbose:
        print(f"Saved: {out_path}")


def process_runtime_profile_figure(
    star_csv_file: str,
    t_cultivation_csv_file: str,
    output_dir: str,
    *,
    include_t_cultivation_d13: bool = False,
    code_distance: int = STAR_T_GRID_COMPARISON_CODE_DISTANCE,
    verbose: bool = True,
) -> None:
    """Load the profiling CSVs and write the figure 9 runtime-profile PDF."""
    os.makedirs(output_dir, exist_ok=True)

    star_df = pd.read_csv(star_csv_file, engine="python", on_bad_lines="skip")
    t_df = pd.read_csv(t_cultivation_csv_file, engine="python", on_bad_lines="skip")
    t_df = _dedupe_duplicate_columns(t_df)
    _validate_t_profiling_csv_columns(t_df, t_cultivation_csv_file)
    star_df = _normalize_config_types(_coerce_result_cols_numeric(star_df))
    t_df = _normalize_config_types(_coerce_result_cols_numeric(t_df))

    global SHOW_T_CULTIVATION_D13
    previous_show_d13 = SHOW_T_CULTIVATION_D13
    SHOW_T_CULTIVATION_D13 = bool(include_t_cultivation_d13)
    try:
        dfs_star = _star_full_trotter_dict(star_df)
        t_layers_ablation = _build_layer_frames(_filter_t_cultivation_d13_for_plots(t_df))
        _plot_star_t_runtime_profile_figure(
            dfs_star,
            t_layers_ablation,
            output_dir,
            code_distance=code_distance,
            verbose=verbose,
        )
    finally:
        SHOW_T_CULTIVATION_D13 = previous_show_d13


if __name__ == "__main__":
    star_csv = "output/evaluation/fidelity/star_full_trotter_profiling_results.csv"
    t_csv = "output/evaluation/fidelity/t_cultivation_fidelity_profiling_results.csv"
    out_dir = "output/figures"

    if os.path.exists(star_csv) and os.path.exists(t_csv):
        process_runtime_profile_figure(star_csv, t_csv, out_dir, verbose=True)
    else:
        print("Missing profiling CSV(s); expected:")
        print(f"  {star_csv}")
        print(f"  {t_csv}")
