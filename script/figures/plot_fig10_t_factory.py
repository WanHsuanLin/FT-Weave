"""Figure 10: 15-to-1 T factories, in the style of figure 8. d = 9, one AOD.

(a) Compilation strategies. One group of bars per number of factories ``n``
    (with ``5 n`` resource patches). In each bar slot the separate-region bar
    (dark) stands behind the interleaved bar (light, hatched). The cumulative
    strategies are followed, after a gap, by asynchronous factories as an
    outlined bar. The height is the average T production time: the time a
    factory takes per T state it delivers (its last delivery divided by its
    number of deliveries), averaged over the ``n`` factories.
(b) Factory architectures. One group of bars per footprint (total number of
    patches), one bar per way of spending it: one 16-patch factory, or one,
    two or three 5-patch factories, the remaining patches preparing noisy T
    states. The bar is the space-time cost per distilled T state that FT-Weave
    reaches (footprint x average T production time of the machine); the
    hatched part below is the theoretical bound, and the number on top is
    their ratio.

Bars are means over trials; error bars are one standard deviation.

Reads ``output/evaluation/distillation/star_15_to_1_raw.csv``
(``script/evaluation_distillation_star.py --factories 1 2 4 8 --n-aods 1 --attempts 4``) and
``footprint_raw.csv`` / ``footprint_summary.csv``
(``script/evaluation_distillation_footprint.py --n-aods 1 --executions sync
--footprints 20 25 30 32``).

    uv run script/figures/plot_fig10_t_factory.py
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

DATA_DIR = "output/evaluation/distillation"
ABLATION_RAW = os.path.join(DATA_DIR, "star_15_to_1_raw.csv")
FOOTPRINT_RAW = os.path.join(DATA_DIR, "footprint_raw.csv")
FOOTPRINT_SUMMARY = os.path.join(DATA_DIR, "footprint_summary.csv")
OUT_PATH = "output/figures/fig10_t_factory_d9"
POINTS_DIR = "output/figures/data_points"
# Figure 8 is saved 16.52 in wide with 24 pt text and panels 3.25 in tall. The
# same canvas width, font and panel height here make both print alike at
# \linewidth, so this canvas is fixed (no tight bounding box).
FONT = 24
CANVAS_WIDTH = 16.52
PANEL_HEIGHT = 3.25
PANEL_WIDTH = 6.45
# Margins in inches: left of (a), between the panels, above and below them.
LEFT, GAP, TOP, BOTTOM = 1.6, 1.85, 0.62, 1.9
AXIS_DARK = "0.12"
HATCH = "///"
# As in figure 8: the last cumulative strategy is orange, and so is the outline
# of the alternative drawn after the gap.
_COLORS = ["#31A354", "#3182BD", "#DE2D26", "#756BB1", "#8C564B"]
ORANGE = "#F16913"
LAYOUTS = [("split", "Separate-region"), ("alternating", "Interleaved")]
# (label in the figure, setting in the CSV); the last one is the alternative.
STRATEGIES = [
    ("Static baseline", "Static schedule"),
    ("FT-Weave basic", "FT-Weave"),
    (" + SE merging", "+ SE merging"),
    (" + Routing opt.", "+ Routing opt."),
    ("Async. execution", "+ Async factories"),
]
ALTERNATIVES = {"Async. execution"}
ALT_GAP = 0.45  # in bar widths
HEADROOM = 1.0
# (variant in the CSV, label): drawn with the colors of the strategies in (a).
MACHINES = [
    ("16patch x1", "16-qubit"),
    ("5patch x1", r"5-qubit $\times$1"),
    ("5patch x2", r"5-qubit $\times$2"),
    ("5patch x3", r"5-qubit $\times$3"),
]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": FONT,
        "axes.labelsize": FONT,
        "xtick.labelsize": FONT,
        "ytick.labelsize": FONT,
        "legend.fontsize": FONT - 4,
        "pdf.fonttype": 42,
    }
)


def strategy_colors(n: int) -> list[str]:
    return _COLORS[: n - 1] + [ORANGE]


def _shade(color: str, light: bool) -> tuple:
    rgb = np.array(mcolors.to_rgb(color))
    return tuple(rgb + (1 - rgb) * 0.6) if light else tuple(rgb)


def _fmt_axis(ax) -> None:
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=AXIS_DARK)


def _legend_below(ax, handles, labels, ncol: int) -> None:
    ax.legend(
        handles=handles,
        labels=labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.27),
        ncol=ncol,
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.4,
        fontsize=FONT - 6,
    )


# ------------------------------------------------------- (a) strategies
def summarize_strategies(n_aods: int, attempts: int) -> pd.DataFrame:
    df = pd.read_csv(ABLATION_RAW)
    df = df[(df["n_aods"] == n_aods) & (df["n_outputs"] == attempts * df["n_factories"])]
    if df.empty:
        raise SystemExit(f"no rows for {n_aods} AOD and {attempts} attempts in {ABLATION_RAW}")
    s = (
        df.groupby(["layout", "setting", "n_factories", "n_outputs"])["mean_production_time"]
        .agg(production_time_mean="mean", production_time_std="std", n_trials="count")
        .reset_index()
    )
    s["production_time_sem"] = s["production_time_std"] / np.sqrt(s["n_trials"])
    return s


def draw_strategies(ax, s: pd.DataFrame) -> None:
    labels = [label for label, _ in STRATEGIES]
    steps = [label for label in labels if label not in ALTERNATIVES]
    colors = strategy_colors(len(steps))
    sizes = sorted(s["n_factories"].unique())
    slots = len(labels) + (ALT_GAP if len(steps) < len(labels) else 0)
    width = 0.84 / slots
    for si, (label, setting) in enumerate(STRATEGIES):
        alt = label in ALTERNATIVES
        offset = (si + (ALT_GAP if alt else 0) - (slots - 1) / 2) * width
        tops = {}
        for li, (layout, name) in enumerate(LAYOUTS):
            rows = s[(s["layout"] == layout) & (s["setting"] == setting)].set_index(
                "n_factories"
            )
            tops[name] = rows.loc[sizes, "production_time_mean"].to_numpy()
            style = (
                dict(color="white", edgecolor=ORANGE, linewidth=1.6)
                if alt
                else dict(
                    color=_shade(colors[si], light=li == 1),
                    edgecolor=AXIS_DARK,
                    linewidth=0.6,
                )
            )
            ax.bar(
                np.arange(len(sizes)) + offset,
                tops[name],
                width,
                yerr=rows.loc[sizes, "production_time_std"],
                hatch=HATCH if li == 1 else None,
                zorder=2 + li,
                error_kw={"elinewidth": 1.0, "ecolor": AXIS_DARK, "zorder": 5},
                **style,
            )
        # The separate-region bar stands behind: it must not be the shorter one.
        # A deficit below 1% (statistical noise) is tolerated and reported.
        deficit = 1 - tops["Separate-region"] / tops["Interleaved"]
        if (deficit > 0.01).any():
            raise SystemExit(
                f"{label}: separate-region bar hidden at n = {np.array(sizes)[deficit > 0.01]}"
            )
        for n, d in zip(sizes, deficit):
            if d > 1e-9:
                print(f"note: {label.strip()}, n = {n}: separate-region is {100 * d:.2f}% "
                      "below interleaved and is covered by it")  # fmt: skip
    ax.set_xticks(np.arange(len(sizes)), [str(n) for n in sizes])
    # Headroom for the layout legend above the first groups.
    ax.set_ylim(0, ax.get_ylim()[1] * HEADROOM)
    _fmt_axis(ax)

    layout_legend = ax.legend(
        handles=[
            Patch(facecolor="black", edgecolor=AXIS_DARK, linewidth=0.6),
            Patch(facecolor="0.75", edgecolor=AXIS_DARK, linewidth=0.6, hatch=HATCH),
        ],
        labels=[name for _, name in LAYOUTS],
        loc="upper left",
        handlelength=1.4,
    )
    ax.add_artist(layout_legend)
    _legend_below(
        ax,
        [Patch(facecolor=c, edgecolor=AXIS_DARK, linewidth=0.6) for c in colors]
        + [Patch(facecolor="white", edgecolor=ORANGE, linewidth=1.6) for _ in labels[len(steps):]],
        labels,
        ncol=3,
    )  # fmt: skip


# ---------------------------------------------------- (b) architectures
def summarize_machines(n_aods: int, execution: str, footprints: list[int]) -> pd.DataFrame:
    keys = ["footprint", "variant", "n_factories", "n_resource_patches"]
    raw = pd.read_csv(FOOTPRINT_RAW)
    raw = raw[(raw["n_aods"] == n_aods) & (raw["execution"] == execution)]
    s = (
        raw.groupby(keys)["spacetime_per_output"]
        .agg(spacetime_mean="mean", spacetime_std="std", n_trials="count")
        .reset_index()
    )
    bound = pd.read_csv(FOOTPRINT_SUMMARY)
    bound = bound[(bound["n_aods"] == n_aods) & (bound["execution"] == execution)]
    s = s.merge(bound[keys + ["bound_spacetime_per_output"]], on=keys)
    s["gap"] = s["spacetime_mean"] / s["bound_spacetime_per_output"]
    s = s[s["footprint"].isin(footprints) & s["variant"].isin([m[0] for m in MACHINES])]
    if s.empty:
        raise SystemExit(f"no rows for {n_aods} AOD, {execution} in {FOOTPRINT_RAW}")
    return s


def draw_machines(ax, s: pd.DataFrame, footprints: list[int]) -> None:
    colors = strategy_colors(len(MACHINES))
    width = 0.84 / len(MACHINES)
    for mi, (variant, _) in enumerate(MACHINES):
        rows = s[s["variant"] == variant].set_index("footprint").reindex(footprints)
        x = np.arange(len(footprints)) + (mi - (len(MACHINES) - 1) / 2) * width
        ax.bar(x, rows["spacetime_mean"], width, yerr=rows["spacetime_std"],
               color=colors[mi], edgecolor=AXIS_DARK, linewidth=0.6, zorder=2,
               error_kw={"elinewidth": 1.0, "ecolor": AXIS_DARK, "zorder": 5})  # fmt: skip
        ax.bar(x, rows["bound_spacetime_per_output"], width,
               color=_shade(colors[mi], light=True), edgecolor=AXIS_DARK, linewidth=0.6,
               hatch=HATCH, zorder=3)  # fmt: skip
        for xi, top, err, gap in zip(
            x, rows["spacetime_mean"], rows["spacetime_std"], rows["gap"]
        ):
            if np.isfinite(top):
                # Upright, the labels of neighbouring bars would collide.
                ax.annotate(f"{gap:.1f}$\\times$", (xi, top + err), xytext=(0, 4),
                            textcoords="offset points", ha="center", va="bottom",
                            rotation=90, fontsize=FONT - 8, color=AXIS_DARK)  # fmt: skip
    ax.set_xticks(np.arange(len(footprints)), [str(f) for f in footprints])
    ax.set_ylim(0, (s["spacetime_mean"] + s["spacetime_std"]).max() * 1.5)
    _fmt_axis(ax)

    kind_legend = ax.legend(
        handles=[
            Patch(facecolor="black", edgecolor=AXIS_DARK, linewidth=0.6),
            Patch(facecolor="0.75", edgecolor=AXIS_DARK, linewidth=0.6, hatch=HATCH),
        ],
        labels=["FT-Weave", "Theoretical bound"],
        loc="upper left",
        ncol=2,
        handlelength=1.4,
        columnspacing=1.0,
    )
    ax.add_artist(kind_legend)
    _legend_below(
        ax,
        [Patch(facecolor=c, edgecolor=AXIS_DARK, linewidth=0.6) for c in colors],
        [label for _, label in MACHINES],
        ncol=2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-aods", type=int, default=1)
    parser.add_argument(
        "--attempts", type=int, default=4,
        help="panel (a): attempts per factory, the workload is attempts x n T states",
    )  # fmt: skip
    parser.add_argument("--footprints", type=int, nargs="+", default=[20, 25, 30, 32])
    args = parser.parse_args()

    strategies = summarize_strategies(args.n_aods, args.attempts)
    machines = summarize_machines(args.n_aods, "sync", args.footprints)
    os.makedirs(POINTS_DIR, exist_ok=True)
    points = {
        "fig10a_compilation_strategies_data_points.csv": strategies,
        "fig10b_factory_architectures_data_points.csv": machines,
    }
    for name, table in points.items():
        table.assign(code_distance=9, n_aods=args.n_aods).to_csv(
            os.path.join(POINTS_DIR, name), index=False
        )

    # Two panels of the same width and height; the AOD count and the workload
    # go in the caption.
    height = TOP + PANEL_HEIGHT + BOTTOM
    fig = plt.figure(figsize=(CANVAS_WIDTH, height))
    left, right = (
        fig.add_axes((x / CANVAS_WIDTH, BOTTOM / height,
                      PANEL_WIDTH / CANVAS_WIDTH, PANEL_HEIGHT / height))
        for x in (LEFT, LEFT + PANEL_WIDTH + GAP)
    )  # fmt: skip
    draw_strategies(left, strategies)
    left.set_title("Compilation strategies", fontsize=FONT)
    left.set_ylabel("Avg. T production time\n(QEC cycles)", color=AXIS_DARK)
    left.set_xlabel("Number of factories", color=AXIS_DARK)
    draw_machines(right, machines, args.footprints)
    right.set_title("Factory architectures", fontsize=FONT)
    right.set_ylabel("Space-time per T state", color=AXIS_DARK)
    right.set_xlabel("Footprint (logical qubits)", color=AXIS_DARK)
    for ax, tag in zip((left, right), "ab"):
        ax.text(-0.19, 1.06, f"({tag})", transform=ax.transAxes, fontsize=FONT,
                fontweight="bold")  # fmt: skip
    fig.canvas.draw()
    box = fig.get_tightbbox()
    if box.x0 < 0 or box.y0 < 0 or box.x1 > CANVAS_WIDTH or box.y1 > height:
        raise SystemExit(f"figure content {box.extents.round(2)} leaves the canvas")
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(f"{OUT_PATH}.pdf")
    plt.close(fig)
    print(f"Saved: {OUT_PATH}.pdf")
    for name, table in points.items():
        print(f"Saved: {os.path.join(POINTS_DIR, name)} ({len(table)} rows)")

    print("\n(a) average T production time, QEC cycles per T state")
    table = strategies.pivot_table(
        index="setting", columns=["layout", "n_factories"], values="production_time_mean"
    ).reindex([setting for _, setting in STRATEGIES])
    print(table.round(1).to_string())
    # Ratio to the theoretical bound of (a): n factories with 5 n resource
    # patches; the bound per T state does not depend on n.
    import sys

    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from src.distillation.protocol import load_protocol
    from src.distillation.scheduler import theoretical_bound

    bound = theoretical_bound(load_protocol(), 1, 5, preparation_success=0.5,
                              teleportation_success=0.5)["cycles_per_attempt"]
    print(f"\n(a) ratio to the theoretical bound ({bound:.2f} QEC cycles per T state)")
    print((table / bound).round(2).to_string())
    for column in ("spacetime_mean", "bound_spacetime_per_output", "gap"):
        table = machines.pivot_table(index="variant", columns="footprint", values=column)
        print(f"\n(b) {column}")
        print(table.reindex([m[0] for m in MACHINES]).round(2).to_string())


if __name__ == "__main__":
    main()
