"""Figure 8, split by microarchitecture. d = 9, linear transport.

Top row: cumulative compilation strategies with three AODs. In each bar slot the
separate-region bar (dark) stands behind the interleaved bar (light, hatched).
Bottom row: execution time on the interleaved layout over the number of qubits
for 1, 2, 3 and 5 AODs, for two strategies, FT-Weave basic (stage compilation)
and the full strategy, in the colors they have in the top row. The legend has
one line per strategy with its four AOD markers side by side.

Reads ``output/evaluation/ablation/raw_per_trial_qec_cycles.csv``
(``script/evaluation_ablation.py``). Bars/points are means over trials; error bars are
one standard deviation.

    uv run script/figures/plot_fig08_split_microarchitecture.py
"""

from __future__ import annotations

import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

OUT_PATH = "output/figures/fig08_split_microarchitecture_d9"
POINTS_PATH = "output/figures/data_points/fig08_split_data_points.csv"
FONT = 24
AXIS_DARK = "0.12"
BAR_AOD = 3
HATCH = "///"
LINE_QUBITS = 100
LINE_AODS = (1, 2, 3, 5)

# The last (full) strategy is orange in both architectures, as are its AOD lines.
_COLORS = ["#31A354", "#3182BD", "#DE2D26", "#756BB1", "#8C564B"]
ORANGE = "#F16913"


def strategy_colors(n: int) -> list[str]:
    return _COLORS[: n - 1] + [ORANGE]
LAYOUTS = [("seperate_region_row", "Separate-region"), ("col_based", "Interleaved")]

# Cumulative strategies. STAR keys:
# (execution_policy, lookahead, skip_rus, trivial_return, decompose_move, allocation)
FTWEAVE = "FT-Weave basic"
ASYNC = "Async. execution"
# Strategies drawn as an outlined bar after a gap (alternatives, not steps).
ALTERNATIVES = {ASYNC}
ALT_GAP = 0.45  # in bar widths
STAR_KEYS = [
    "execution_policy",
    "prepare_lookahead_angles",
    "consider_skip_rus",
    "trivial_return",
    "decompose_move",
    "factory_allocation",
]
STAR_CONFIGS = {
    # compile-time factory ownership, masked row-by-row routing, replayed return
    "Static baseline": ("synchronous", False, 0, True, False, "static_schedule"),
    # FT-Weave stage compilation, common to every protocol: runtime allocation,
    # minimum-distance teleportation matching, runtime batching of the forward
    # moves, reversed return. The strategies after it add the compilation
    # techniques of Sec. IV one at a time.
    FTWEAVE: ("synchronous", False, 0, True, False, "dynamic_distance_matching"),
    # routing-aware teleportation assignment: quadratic-penalty matching cost
    # followed by the refinement against the estimated forward AOD time
    " + Routing-aware assignment": ("synchronous", False, 0, True, False, "dynamic"),
    # optimized return with move decomposition
    " + Routing opt.": ("synchronous", False, 0, False, True, "dynamic"),
    " + Resource rematerialization": ("synchronous", False, 2, False, True, "dynamic"),
    # Alternative to the last bar, not a further step: the same strategy under
    # the asynchronous policy, which does not support move decomposition.
    ASYNC: ("asynchronous", False, 2, False, False, "dynamic"),
}
# T keys: (trivial_return, decompose_move, redistribute_stage1_success, variant)
T_KEYS = ["trivial_return", "decompose_move", "redistribute_stage1_success", "factory_allocation"]
T_CONFIGS = {
    "Static baseline": (True, False, False, "static_schedule"),
    FTWEAVE: (True, False, False, "distance_matching"),
    " + Routing-aware assignment": (True, False, False, ""),
    " + Routing opt.": (False, True, False, ""),
    " + Resource rematerialization": (False, True, False, "rematerialize"),
    " + Check-stage patch redist.": (False, True, True, "rematerialize"),
}
CONFIGS = {"star": STAR_CONFIGS, "t_cultivation": T_CONFIGS}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": FONT,
        "axes.labelsize": FONT,
        "xtick.labelsize": FONT,
        "ytick.labelsize": FONT,
        "legend.fontsize": FONT - 4,
        # Math text in the same Times face as the labels.
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "pdf.fonttype": 42,
    }
)


def _shade(color: str, light: bool) -> tuple:
    rgb = np.array(mcolors.to_rgb(color))
    return tuple(rgb + (1 - rgb) * 0.6) if light else tuple(rgb)


RAW_PATH = "output/evaluation/ablation/raw_per_trial_qec_cycles.csv"


def load(path: str = RAW_PATH, archs: tuple = ("star", "t_cultivation")) -> pd.DataFrame:
    """One row per (architecture, layout, strategy, n_qubits, n_aods, trial)."""
    raw = pd.read_csv(path, low_memory=False)
    raw = raw[(raw["status"] == "ok") & (raw["code_distance"] == 9)].copy()
    raw["factory_allocation"] = raw["factory_allocation"].fillna("")
    out = []
    for arch, keys, configs in (
        ("star", STAR_KEYS, STAR_CONFIGS),
        ("t_cultivation", T_KEYS, T_CONFIGS),
    ):
        if arch not in archs:
            continue
        sub = raw[raw["architecture"] == arch]
        if arch == "star":
            sub = sub[sub["tmr_assignment_method"].isin(["matching", "fixed"])]
        for strategy, cfg in configs.items():
            mask = np.ones(len(sub), dtype=bool)
            for key, value in zip(keys, cfg):
                mask &= (sub[key] == value).to_numpy()
            sel = sub[mask]
            for placement, layout in LAYOUTS:
                rows = sel[sel["placement"] == placement]
                if rows.empty:
                    raise SystemExit(f"no data: {arch} {strategy} {placement}")
                out.append(
                    rows[["n_qubits", "n_aods", "trial", "total_qec_cycles"]].assign(
                        architecture=arch, layout=layout, strategy=strategy
                    )
                )
    return pd.concat(out, ignore_index=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["architecture", "layout", "strategy", "n_qubits", "n_aods"])
    s = g["total_qec_cycles"].agg(n_trials="count", qec_cycles_mean="mean", qec_cycles_std="std")
    s["qec_cycles_sem"] = s["qec_cycles_std"] / np.sqrt(s["n_trials"])
    s["qec_cycles_ci95_lo"] = s["qec_cycles_mean"] - 1.96 * s["qec_cycles_sem"]
    s["qec_cycles_ci95_hi"] = s["qec_cycles_mean"] + 1.96 * s["qec_cycles_sem"]
    return s.reset_index()


def _fmt_axis(ax, thousands: bool) -> None:
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=AXIS_DARK)
    if thousands:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}"))


def draw_bars(ax, s: pd.DataFrame, strategies: list[str], thousands: bool) -> None:
    """One bar slot per strategy: the separate-region bar (dark) stands behind
    the interleaved bar (light, hatched); the shorter of the two is in front.
    Alternatives follow the cumulative strategies after a gap, outlined."""
    steps = [st for st in strategies if st not in ALTERNATIVES]
    colors = strategy_colors(len(steps))
    s = s[s["n_aods"] == BAR_AOD]
    sizes = sorted(s["n_qubits"].unique())
    slots = len(strategies) + (ALT_GAP if len(steps) < len(strategies) else 0)
    width = 0.84 / slots
    for si, strategy in enumerate(strategies):
        alt = strategy in ALTERNATIVES
        offset = (si + (ALT_GAP if alt else 0) - (slots - 1) / 2) * width
        rows = {
            layout: s[(s["layout"] == layout) & (s["strategy"] == strategy)].set_index("n_qubits").loc[sizes]
            for _, layout in LAYOUTS
        }
        tops = {layout: r["qec_cycles_mean"].to_numpy() for layout, r in rows.items()}
        # The separate-region bar normally stands behind the interleaved one.
        # Where it is the shorter of the two it is drawn in front instead, so
        # that neither bar is hidden.
        sep_shorter = tops["Separate-region"] < tops["Interleaved"]
        x = np.arange(len(sizes)) + offset
        for li, (_, layout) in enumerate(LAYOUTS):
            style = (
                dict(color="white", edgecolor=ORANGE, linewidth=1.6)
                if alt
                else dict(color=_shade(colors[si], light=li == 1), edgecolor=AXIS_DARK, linewidth=0.6)
            )
            for swapped in (False, True):
                sel = sep_shorter == swapped
                if not sel.any():
                    continue
                front = (li == 1) != swapped
                ax.bar(
                    x[sel],
                    tops[layout][sel],
                    width,
                    yerr=rows[layout]["qec_cycles_std"].to_numpy()[sel],
                    hatch=HATCH if li == 1 else None,
                    zorder=3 if front else 2,
                    error_kw={"elinewidth": 1.0, "ecolor": AXIS_DARK, "zorder": 5},
                    **style,
                )
    ax.set_xticks(np.arange(len(sizes)), [str(n) for n in sizes])
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_ylim(bottom=0)
    _fmt_axis(ax, thousands)


def _aod_shade(color: str, ai: int) -> tuple:
    rgb = np.array(mcolors.to_rgb(color))
    return tuple(rgb + (1 - rgb) * (0.7 - 0.7 * ai / (len(LINE_AODS) - 1)))


def draw_aod_lines(ax, s: pd.DataFrame, layout: str, strategy: str, color: str, thousands: bool) -> None:
    """Execution time of one strategy over the number of qubits; darker = more AODs."""
    rows = s[(s["layout"] == layout) & (s["strategy"] == strategy)]
    sizes = sorted(rows["n_qubits"].unique())
    for ai, n_aods in enumerate(LINE_AODS):
        r = rows[rows["n_aods"] == n_aods].set_index("n_qubits").loc[sizes]
        ax.errorbar(
            np.arange(len(sizes)),
            r["qec_cycles_mean"],
            yerr=r["qec_cycles_std"],
            color=_aod_shade(color, ai),
            linestyle="--",
            marker="o",
            markersize=10,
            markeredgecolor=color,
            markeredgewidth=1.2,
            linewidth=2.0,
        )
    ax.set_xticks(np.arange(len(sizes)), [str(n) for n in sizes])
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_ylim(bottom=0)
    _fmt_axis(ax, thousands)


def main() -> None:
    summary = summarize(load())
    os.makedirs(os.path.dirname(POINTS_PATH), exist_ok=True)
    summary.assign(code_distance=9).to_csv(POINTS_PATH, index=False)

    fig, axes = plt.subplots(2, 2, figsize=(17, 12.5))
    for col, (arch, title, thousands) in enumerate(
        (("star", "STAR architecture", False), ("t_cultivation", "T-state cultivation", True))
    ):
        s = summary[summary["architecture"] == arch]
        strategies = list(CONFIGS[arch])
        steps = [st for st in strategies if st not in ALTERNATIVES]
        COLORS = strategy_colors(len(steps))
        # Plain text, so that the factor is set in the font of the label.
        unit = "QEC cycles (\u00d710\u00b3)" if thousands else "QEC cycles"
        top, bottom = axes[0, col], axes[1, col]
        draw_bars(top, s, strategies, thousands)
        top.set_title(
            f"{title}\nCompilation strategies ({BAR_AOD} AOD{'s' if BAR_AOD > 1 else ''})",
            fontsize=FONT,
        )
        top.set_ylabel(unit, color=AXIS_DARK)
        layout_legend = top.legend(
            handles=[
                Patch(facecolor="black", edgecolor=AXIS_DARK, linewidth=0.6),
                Patch(facecolor="0.75", edgecolor=AXIS_DARK, linewidth=0.6, hatch=HATCH),
            ],
            labels=[layout for _, layout in LAYOUTS],
            loc="upper left",
            handlelength=1.4,
        )
        top.add_artist(layout_legend)
        top.legend(
            handles=[Patch(facecolor=COLORS[i], edgecolor=AXIS_DARK, linewidth=0.6) for i in range(len(steps))]
            + [Patch(facecolor="white", edgecolor=ORANGE, linewidth=1.6) for _ in strategies[len(steps):]],
            labels=strategies,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.1),
            ncol=2,
            handlelength=1.2,
            columnspacing=0.8,
            handletextpad=0.4,
            fontsize=FONT - 6,
        )
        # The full strategy on the interleaved layout, for both architectures.
        full_color = COLORS[len(steps) - 1]
        draw_aod_lines(bottom, s, "Interleaved", steps[1], COLORS[1], thousands)
        draw_aod_lines(bottom, s, "Interleaved", steps[-1], full_color, thousands)
        bottom.set_title("AOD comparison (interleaved)", fontsize=FONT)
        bottom.set_xlabel("Number of logical qubits (= number of factories)", color=AXIS_DARK)
        bottom.set_ylabel(unit, color=AXIS_DARK)

        def aod_handles(color):
            return [
                Line2D([], [], color=_aod_shade(color, ai), marker="o", markersize=10,
                       linestyle="--", linewidth=2.0, markeredgecolor=color, markeredgewidth=1.2)
                for ai in range(len(LINE_AODS))
            ]

        # One line per strategy: its four AOD markers side by side.
        bottom.legend(
            [tuple(aod_handles(COLORS[1])), tuple(aod_handles(full_color))],
            [steps[1], "All techniques"],
            handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
            title=", ".join(str(n) for n in LINE_AODS) + " AODs (light to dark)",
            title_fontsize=FONT - 4,
            loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
            handlelength=7.0, columnspacing=1.5, handletextpad=0.6,
        )
    for ax, tag in zip(axes.ravel(), "abcd"):
        ax.text(-0.16, 1.06, f"({tag})", transform=ax.transAxes, fontsize=FONT, fontweight="bold")
    fig.tight_layout(h_pad=1.5)
    fig.savefig(f"{OUT_PATH}.pdf", bbox_inches="tight")
    print(f"Saved: {OUT_PATH}.pdf")
    print(f"Saved: {POINTS_PATH} ({len(summary)} rows)")

    order = list(dict.fromkeys([*STAR_CONFIGS, *T_CONFIGS]))
    t = summary[summary["n_qubits"].isin([16, LINE_QUBITS]) & (summary["n_aods"] == BAR_AOD)]
    print(
        t.pivot_table(
            index=["architecture", "strategy"], columns=["layout", "n_qubits"], values="qec_cycles_mean"
        ).round(0).reindex(order, level=1).to_string()
    )
    print(summary["n_trials"].unique())


if __name__ == "__main__":
    main()
