"""Figure 13: the compilation strategies on a nonuniform Hamiltonian.

The cumulative strategies of figure 8 on a TFIM with random couplings and
fields, every rotation angle uniform in 0.5e-4 to 3e-3
(``script/evaluation_nonuniform.py``), where every rotation angle is distinct.
(a) STAR: a prepared state can only serve the rotation it was prepared for.
(b) T-state cultivation: T states stay interchangeable, but every rotation has
its own Clifford+T sequence, so the T gates of different qubits are not aligned
in layers. The uniform TFIM is figure 8 and is not repeated. d = 9, three AODs
(as figure 8); in each bar slot the separate-region bar (dark) stands behind the
interleaved bar (light, hatched).

Reads ``output/evaluation/nonuniform/raw_per_trial_qec_cycles.csv`` and
``t_cultivation_raw_per_trial_qec_cycles.csv`` (``script/evaluation_nonuniform.py``,
without and with ``--arch t_cultivation``). Bars are means over 30 trials; error
bars are one standard deviation.

    uv run script/figures/plot_fig13_nonuniform_hamiltonian.py
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import plot_fig08_split_microarchitecture as fig8  # noqa: E402

NONUNIFORM_PATH = "output/evaluation/nonuniform/raw_per_trial_qec_cycles.csv"
T_NONUNIFORM_PATH = "output/evaluation/nonuniform/t_cultivation_raw_per_trial_qec_cycles.csv"
OUT_PATH = "output/figures/fig13_nonuniform_hamiltonian_d9"
POINTS_PATH = "output/figures/data_points/fig13_nonuniform_data_points.csv"


def main() -> None:
    panels = [
        ("star", "STAR architecture", NONUNIFORM_PATH, fig8.STAR_CONFIGS, False),
        ("t_cultivation", "T-state cultivation", T_NONUNIFORM_PATH, fig8.T_CONFIGS, True),
    ]
    summaries = []
    # Twice the single-panel width, so that the fonts match those of figure 8.
    # The legends below the axes are added to the height by bbox_inches="tight".
    fig, axes = plt.subplots(1, 2, figsize=(17, 3.6))
    for ax, tag, (arch, title, path, configs, thousands) in zip(axes, "ab", panels):
        summary = fig8.summarize(fig8.load(path, archs=(arch,))).assign(workload="nonuniform")
        summary = summary[summary["n_aods"] == fig8.BAR_AOD]
        summaries.append(summary)
        strategies = list(configs)
        steps = [st for st in strategies if st not in fig8.ALTERNATIVES]
        colors = fig8.strategy_colors(len(steps))
        fig8.draw_bars(ax, summary, strategies, thousands)
        ax.set_title(title, fontsize=fig8.FONT)
        ax.set_xlabel("Number of logical qubits (= number of factories)", color=fig8.AXIS_DARK)
        ax.set_ylabel("QEC cycles (\u00d710\u00b3)" if thousands else "QEC cycles", color=fig8.AXIS_DARK)
        ax.text(-0.16, 1.06, f"({tag})", transform=ax.transAxes, fontsize=fig8.FONT, fontweight="bold")
        layout_legend = ax.legend(
            handles=[
                Patch(facecolor="black", edgecolor=fig8.AXIS_DARK, linewidth=0.6),
                Patch(facecolor="0.75", edgecolor=fig8.AXIS_DARK, linewidth=0.6, hatch=fig8.HATCH),
            ],
            labels=[layout for _, layout in fig8.LAYOUTS],
            loc="upper left",
            handlelength=1.4,
        )
        ax.add_artist(layout_legend)
        ax.legend(
            handles=[Patch(facecolor=colors[i], edgecolor=fig8.AXIS_DARK, linewidth=0.6)
                     for i in range(len(steps))]
            + [Patch(facecolor="white", edgecolor=fig8.ORANGE, linewidth=1.6)
               for _ in strategies[len(steps):]],
            labels=strategies,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.32),
            ncol=2,
            handlelength=1.2,
            columnspacing=0.8,
            handletextpad=0.4,
            fontsize=fig8.FONT - 6,
        )
    summary = pd.concat(summaries)
    os.makedirs(os.path.dirname(POINTS_PATH), exist_ok=True)
    summary.assign(code_distance=9).to_csv(POINTS_PATH, index=False)
    fig.savefig(f"{OUT_PATH}.pdf", bbox_inches="tight")
    print(f"Saved: {OUT_PATH}.pdf")
    print(f"Saved: {POINTS_PATH} ({len(summary)} rows)")
    t = summary[summary["n_qubits"].isin([16, 100])]
    print(
        t.pivot_table(index=["architecture", "strategy"], columns=["layout", "n_qubits"],
                      values="qec_cycles_mean").round(0).to_string()
    )
    print(summary["n_trials"].unique())


if __name__ == "__main__":
    main()
