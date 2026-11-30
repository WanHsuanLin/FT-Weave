"""Figure 14: latency of the real-time compiler per controller decision.

One group of bars per problem size (16 to 512 logical qubits), one bar per
controller decision, stacked by the subroutines of the decision:

* Preparation dispatch (STAR): angle collection, angle assignment.
* Teleportation, forward: rematerialization, forward routing, assignment
  refinement, assignment matching.
* Teleportation, return: return routing.
* Check-stage redistribution (T-state cultivation).

The two teleportation decisions are common to STAR and T-state cultivation and
are shown as the average of the two architectures. AOD scheduling of the
movement batches is counted in the routing step that it follows.

Bars are the mean over all decisions of a kind, projected from the benchmark
machine (Apple M5 Pro) to an Arm Cortex-A78AE at 2.2 GHz, the application
core of current FPGA system-on-chips, by the single-thread performance ratio
``PROJECTION`` (Geekbench 6 single-core: about 4270 against 950 to 1000 for
this core at 2.2 GHz in a Jetson AGX Orin, a ratio of 4.3 to 4.5). The tick above a bar is the slowest decision. The
horizontal lines are the QEC cycle of a neutral-atom processor (1 ms) and of a
superconducting processor (1 us).

Reads ``output/evaluation/runtime/decision_runtime_summary.csv``
(``script/evaluation_runtime_summary.py``).

    uv run script/figures/plot_fig14_compiler_runtime.py
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SUMMARY = "output/evaluation/runtime/decision_runtime_summary.csv"
OUT_PATH = "output/figures/fig14_compiler_runtime"
POINTS_PATH = "output/figures/data_points/fig14_compiler_runtime_data_points.csv"
SIZES = [16, 36, 64, 100, 256, 512]
PROJECTION = 4.5  # Apple M5 Pro -> Cortex-A78AE, 2.2 GHz
FONT = 24
AXIS_DARK = "0.12"
Y_MIN = 0.1  # microseconds

# Decision -> stacked segments, bottom to top (smallest first, so that every
# segment is visible on the logarithmic axis). A segment is
# (label, color, [(policy, decision kind, component), ...]); the entries of one
# architecture are summed and the architectures are averaged.
STAR, CULT = "sync", "tcult"
DECISIONS = [
    ("Preparation dispatch", [
        ("Angle collection", "#6BAED6", [(STAR, "prepare", "angle_collection")]),
        ("Angle assignment", "#2171B5", [(STAR, "prepare", "angle_assignment")]),
    ]),
    ("Teleportation, forward", [
        ("Rematerialization", "#FDD0A2", [(STAR, "teleport", "rematerialization"),
                                          (CULT, "teleport", "rematerialization")]),
        ("Forward routing", "#FDAE6B", [(STAR, "teleport", "forward_routing"),
                                        (STAR, "teleport", "aod_scheduling"),
                                        (CULT, "teleport", "forward_routing"),
                                        (CULT, "teleport", "aod_scheduling")]),
        ("Assignment: refinement", "#F16913", [(STAR, "teleport", "refinement"),
                                               (CULT, "teleport", "refinement")]),
        ("Assignment: matching", "#A63603", [(STAR, "teleport", "matching"),
                                             (CULT, "teleport", "matching")]),
    ]),
    ("Teleportation, return", [
        ("Return routing", "#41AB5D", [(STAR, "return", "total"), (CULT, "return", "total")]),
    ]),
    ("Check-stage redistribution", [
        ("Patch redistribution", "#807DBA", [(CULT, "redistribute", "total")]),
    ]),
]
# Whole decision per architecture, for the slowest instance.
TOTALS = {
    "Preparation dispatch": [(STAR, "prepare")],
    "Teleportation, forward": [(STAR, "teleport"), (CULT, "teleport")],
    "Teleportation, return": [(STAR, "return"), (CULT, "return")],
    "Check-stage redistribution": [(CULT, "redistribute")],
}
# For the shared decisions the slower of the two architectures is shown.

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": FONT,
        "axes.labelsize": FONT,
        "xtick.labelsize": FONT,
        "ytick.labelsize": FONT,
        "legend.fontsize": FONT - 6,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "pdf.fonttype": 42,
    }
)


def collect(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (decision, segment, n_qubits): projected mean in microseconds,
    and per decision the projected slowest instance."""
    cell = {(r.policy, r.decision, r.component, r.n_qubits): r for r in df.itertuples()}
    rows = []
    for decision, segments in DECISIONS:
        for n in SIZES:
            for label, _, parts in segments:
                per_arch: dict[str, float] = {}
                for policy, kind, component in parts:
                    r = cell.get((policy, kind, component, n))
                    per_arch[policy] = per_arch.get(policy, 0.0) + (0.0 if r is None else r.mean_us)
                rows.append(dict(decision=decision, segment=label, n_qubits=n,
                                 mean_us=PROJECTION * float(np.mean(list(per_arch.values())))))
            slowest = [cell[(policy, kind, "total", n)].max_us for policy, kind in TOTALS[decision]]
            rows.append(dict(decision=decision, segment="slowest decision", n_qubits=n,
                             mean_us=PROJECTION * max(slowest)))
    return pd.DataFrame(rows)


def main() -> None:
    data = collect(pd.read_csv(SUMMARY))
    os.makedirs(os.path.dirname(POINTS_PATH), exist_ok=True)
    data.rename(columns={"mean_us": "projected_us"}).assign(projection_factor=PROJECTION).to_csv(
        POINTS_PATH, index=False, float_format="%.3f")
    value = data.set_index(["decision", "segment", "n_qubits"])["mean_us"]

    fig, ax = plt.subplots(figsize=(17, 5.4))
    width = 0.8 / len(DECISIONS)
    x = np.arange(len(SIZES))
    for di, (decision, segments) in enumerate(DECISIONS):
        pos = x + (di - (len(DECISIONS) - 1) / 2) * width
        bottom = np.full(len(SIZES), Y_MIN)
        total = np.zeros(len(SIZES))
        for label, color, _ in segments:
            total += np.array([value[(decision, label, n)] for n in SIZES])
            top = np.maximum(total, Y_MIN)
            ax.bar(pos, top - bottom, width * 0.92, bottom=bottom, color=color,
                   edgecolor=AXIS_DARK, linewidth=0.6, zorder=3)
            bottom = top
        slowest = np.array([value[(decision, "slowest decision", n)] for n in SIZES])
        ax.vlines(pos, total, slowest, color=AXIS_DARK, linewidth=1.0, zorder=4)
        ax.scatter(pos, slowest, marker="_", s=160, color=AXIS_DARK, linewidth=1.6, zorder=4)

    # QEC cycle durations, labelled in the right margin.
    for y, name in ((1e3, "QEC cycle,\nneutral atoms"), (1.0, "QEC cycle,\nsuperconducting")):
        ax.axhline(y, color="0.25", linestyle="--", linewidth=1.6, zorder=2)
        ax.text(1.01, y, name, transform=ax.get_yaxis_transform(), fontsize=FONT - 6,
                color="0.25", va="center", ha="left")

    ax.set_yscale("log")
    ax.set_ylim(Y_MIN, 1e5)
    ax.set_yticks([0.1, 1, 10, 100, 1e3, 1e4, 1e5],
                  ["0.1 μs", "1 μs", "10 μs", "100 μs", "1 ms", "10 ms", "100 ms"])
    ax.set_xlim(-0.5, len(SIZES) - 0.5)
    ax.set_xticks(x, [str(n) for n in SIZES])
    ax.set_xlabel("Number of logical qubits (= number of factories)", color=AXIS_DARK)
    ax.set_ylabel("Latency per decision", color=AXIS_DARK)
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=AXIS_DARK)

    # One legend column per decision (bar order), its segments from top to bottom.
    rows = max(len(segments) for _, segments in DECISIONS)
    handles, labels = [], []
    for decision, segments in DECISIONS:
        handles.append(Patch(facecolor="none", edgecolor="none"))
        labels.append(decision + ":")
        for label, color, _ in reversed(segments):
            handles.append(Patch(facecolor=color, edgecolor=AXIS_DARK, linewidth=0.6))
            labels.append(label)
        for _ in range(rows - len(segments)):
            handles.append(Patch(facecolor="none", edgecolor="none"))
            labels.append("")
    handles[-1] = Line2D([], [], color=AXIS_DARK, marker="_", markersize=14, markeredgewidth=1.6,
                         linewidth=0)
    labels[-1] = "Slowest decision"
    legend = ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.24),
                       ncol=len(DECISIONS), handlelength=1.2, columnspacing=1.6, handletextpad=0.5)
    for text in legend.get_texts():
        if text.get_text().endswith(":"):
            text.set_fontweight("bold")
    fig.savefig(f"{OUT_PATH}.pdf", bbox_inches="tight")
    print(f"Saved: {OUT_PATH}.pdf")
    print(f"Saved: {POINTS_PATH} ({len(data)} rows)")
    print(data.pivot_table(index=["decision", "segment"], columns="n_qubits", values="mean_us",
                           sort=False).round(1).to_string())


if __name__ == "__main__":
    main()
