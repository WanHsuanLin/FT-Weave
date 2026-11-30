"""Paper figure 11: per-patch timeline (Gantt) of the surface-code 15-to-1 factories.

One row per patch: the lane patches of every factory (``F0 L0`` ...) on top,
the shared resource patches (``A0`` ...) below, in the style of the lane-based
FT-Weave factory timelines.

Figure 11 of the paper: the FT-Weave, SE-merging and asynchronous timelines of
two five-patch factories with ten shared resource patches and one AOD, stacked
on one time axis::

    uv run script/figures/plot_fig11_distillation_timeline.py

writes ``output/figures/fig11_distillation_timeline_d9.pdf``. ``--variant``,
``--factories``, ``--resource-patches``, ``--n-aods`` and ``--seed`` draw other
machines (written with a configuration suffix).
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

# Repo root and ``script/`` (for ``evaluation_distillation_star``).
_SCRIPT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
for _path in (_REPO_ROOT, _SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from evaluation_distillation_star import SETTINGS, distillation_model, run  # noqa: E402
from src.distillation import PROTOCOL_PATHS, load_protocol  # noqa: E402
from src.animator.circuit_execution_visualization import color_map  # noqa: E402
from src.distillation.protocol import ANGLE_T  # noqa: E402

PAPER_STACK_CONFIG = "5patch_alternating_2x_10res_1aod_seed50_1att"

STYLE = {
    "SE": dict(facecolor="#EFE9FB", edgecolor="black", linewidth=0.6),
    # Moves and CNOT use the colors of the paper's execution timelines.
    "Move": dict(facecolor=color_map["move"], edgecolor="black", linewidth=0.4),
    "Return move": dict(
        facecolor=color_map["return_move"], edgecolor="black", linewidth=0.4
    ),
    "Measure": dict(facecolor="#62808C", edgecolor="black", linewidth=0.4),
    "T injection": dict(
        facecolor="#FF6A13", edgecolor="black", linewidth=0.6, hatch="..."
    ),
    "S injection": dict(
        facecolor="#57BC13", edgecolor="black", linewidth=0.6, hatch="///"
    ),
}
CNOT_COLOR = color_map["CNOT"]
S_COLOR = "#F5B700"
BAR = 0.7
MARK_WIDTH = 0.3  # QEC cycles; a marker for an instantaneous event


def _boxes(layers: list[dict]):
    """Yield ``(row, start, end, style)`` for every drawn interval.

    ``row`` is ``("block", id)`` or ``("patch", id)``; ``style`` is a key of
    ``STYLE`` or ``"CNOT"`` (a gate line followed by its SE round).
    """
    for layer in layers:
        routed = layer["kind"] == "cnot"
        for e in layer["log"]:
            op, t0, t1 = e["operation"], e["start_time"], e["end_time"]
            if op in ("Barrier", "discard"):
                continue
            patches = [("patch", f) for f in (e["factories"] or [])]
            if op == "SE":
                for row in patches:
                    yield row, t0, t1, "SE"
            elif op == "SE_q":
                for block in e["targets"]:
                    yield ("block", block), t0, t1, "SE"
            elif op == "Rz":
                for row, angle in zip(patches, e["targets"]):
                    kind = "T" if abs(abs(angle) - ANGLE_T) < 1e-6 else "S"
                    yield row, t0, t1, f"{kind} injection"
            elif op == "CNOT":
                if routed:
                    rows = [("block", b) for pair in e["targets"] for b in pair]
                else:
                    rows = patches + [("block", b) for b in e["targets"]]
                for row in rows:
                    yield row, t0, t1, "CNOT"
            elif op in ("move", "return_move"):
                rows = [("block", b) for b in e["targets"]] if routed else patches
                for row in rows:
                    yield row, t0, t1, "Move" if op == "move" else "Return move"
            elif op == "Rz_q":  # direct injection on a lane patch
                for block in e["targets"]:
                    yield ("block", block), t0, t1, "T injection"
            elif op == "move_in":  # a held T state arrives and becomes the patch
                for block in e["targets"]:
                    yield ("block", block), t0 - MARK_WIDTH, t0, "Move"
            elif op == "S":
                for block in e["targets"]:
                    # Drawn just after the CNOT it corrects, so both show.
                    yield ("block", block), t0 + 0.12, t0 + 0.12, "S"
            elif op == "measure":
                for block in e["targets"]:
                    yield ("block", block), t0, t1, "Measure"


def draw_gantt(
    ax, layers: list[dict], *, n_lanes: int, n_blocks: int, n_patches: int,
    label_size: float = 8, group_labels: bool = False,
) -> set[str]:  # fmt: skip
    """Draw one timeline on ``ax``; returns the styles that occur in it.

    With ``group_labels`` the rows are not labelled one by one: the five rows
    of a factory share one label (``Distill. 1`` ...) and the resource patches
    are labelled ``STAR``."""
    rows = [("block", b) for b in range(n_lanes * n_blocks)]
    rows += [("patch", f) for f in range(n_patches)]
    y_of = {row: len(rows) - 1 - i for i, row in enumerate(rows)}
    labels = [
        f"F{i // n_blocks} L{i % n_blocks}" if kind == "block" else f"A{i}"
        for kind, i in rows
    ]
    used = set()
    for row, t0, t1, style in _boxes(layers):
        used.add(style)
        y = y_of[row] - BAR / 2
        if style in ("CNOT", "S"):
            color = CNOT_COLOR if style == "CNOT" else S_COLOR
            ax.plot([t0, t0], [y - 0.08, y + BAR + 0.08], color=color, lw=2.2,
                    solid_capstyle="round", zorder=3 if style == "CNOT" else 4)  # fmt: skip
        else:
            ax.add_patch(Rectangle((t0, y), t1 - t0, BAR, **STYLE[style]))

    ax.axhline(n_patches - 0.5, color="#888888", lw=0.6)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    if group_labels:
        for lane in range(1, n_lanes):
            ax.axhline(n_patches + lane * n_blocks - 0.5, color="#888888", lw=0.6)
        centers = [n_patches + (n_lanes - 1 - i) * n_blocks + (n_blocks - 1) / 2
                   for i in range(n_lanes)]  # fmt: skip
        ax.set_yticks(centers + [(n_patches - 1) / 2])
        ax.set_yticklabels([f"Distill. {i + 1}" for i in range(n_lanes)] + ["STAR"],
                           fontsize=label_size)  # fmt: skip
        ax.tick_params(axis="y", length=0)
    else:
        ax.set_yticks([y_of[row] for row in rows])
        ax.set_yticklabels(labels, fontsize=label_size)
    ax.grid(axis="x", color="#DDDDDD", lw=0.6, ls="--")
    ax.set_axisbelow(True)
    return used


def legend_handles(used: set[str]) -> list:
    handles = [Patch(label=name, **style) for name, style in STYLE.items() if name in used]
    handles.insert(1, Line2D([], [], color=CNOT_COLOR, lw=2.2, label="CNOT"))
    handles.insert(2, Line2D([], [], color=S_COLOR, lw=2.2, label="S (transversal)"))
    return handles


#: Panels of the stacked figure: (panel title, label in ``SETTINGS``).
STACK = [
    ("FT-Weave basic", "FT-Weave"),
    ("FT-Weave basic + SE merging", "+ SE merging"),
    ("Asynchronous factories", "+ Async factories"),
]
STACK_FONT = {"family": "serif", "serif": ["Times New Roman", "Times", "DejaVu Serif"]}


def plot_stack(panels: list[tuple[str, list[dict]]], *, n_lanes: int, n_blocks: int,
               n_patches: int, path: str):  # fmt: skip
    """The timelines stacked on one time axis, as in the execution-timeline
    figure. The canvas is 13 in wide for a full-width figure, so 18 pt here
    prints at the size of the 24 pt labels of the 17 in wide bar figures."""
    n_rows = n_lanes * n_blocks + n_patches
    big, small = 18, 16
    with plt.rc_context({"font.family": "serif", "font.serif": STACK_FONT["serif"],
                         "pdf.fonttype": 42}):  # fmt: skip
        height = 1.4 * (len(panels) * (0.085 * n_rows + 0.45) + 1.1)
        fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=(13, height))
        used, end = set(), 0.0
        for ax, (title, layers) in zip(axes, panels):
            used |= draw_gantt(ax, layers, n_lanes=n_lanes, n_blocks=n_blocks,
                               n_patches=n_patches, label_size=small,
                               group_labels=True)  # fmt: skip
            end = max(end, max(layer["end_time"] for layer in layers))
            ax.set_title(title, fontsize=big, pad=3)
            ax.tick_params(axis="x", labelsize=small)
        axes[0].set_xlim(0, end * 1.01)
        axes[-1].set_xlabel("Time (QEC cycles)", fontsize=big)
        fig.legend(handles=legend_handles(used), loc="lower center", ncol=len(used) + 2,
                   fontsize=small - 1, frameon=True, bbox_to_anchor=(0.5, 0.0),
                   handlelength=1.3, columnspacing=1.0, handletextpad=0.4)  # fmt: skip
        fig.tight_layout(rect=(0, 0.53 / height, 1, 1), h_pad=0.4)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path + ".pdf")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--factories", type=int, default=2)
    parser.add_argument("--resource-patches", type=int, default=None)
    parser.add_argument("--variant", choices=list(PROTOCOL_PATHS), default="5patch")
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--n-aods", type=int, default=1)
    parser.add_argument("--code-distance", type=int, default=9)
    parser.add_argument("--layout", choices=["alternating", "split"], default="alternating")
    args = parser.parse_args()

    protocol = load_protocol(PROTOCOL_PATHS[args.variant])
    n_patches = args.resource_patches or args.factories * protocol.n_blocks
    with distillation_model(args.code_distance):
        panels = []
        for title, label in STACK:
            layers, profile = run(
                protocol,
                SETTINGS[label],
                code_distance=args.code_distance,
                n_aods=args.n_aods,
                rng=np.random.default_rng(args.seed),
                n_factories=args.factories,
                n_resource_patches=n_patches,
                layout=args.layout,
                repeats=args.attempts,
            )
            panels.append((title, layers))
            print(f"{title:<24} {profile['total_time']:7.1f} cycles")
    # The paper's configuration is written as ``fig11_distillation_timeline_d9``;
    # any other configuration gets a suffix.
    config = (f"{args.variant}_{args.layout}_{args.factories}x_{n_patches}res_"
              f"{args.n_aods}aod_seed{args.seed}_{args.attempts}att")  # fmt: skip
    suffix = "" if config == PAPER_STACK_CONFIG else f"_{config}"
    path = os.path.join(
        "output/figures", f"fig11_distillation_timeline_d{args.code_distance}{suffix}"
    )
    plot_stack(panels, n_lanes=args.factories, n_blocks=protocol.n_blocks,
               n_patches=n_patches, path=path)  # fmt: skip
    print(f"Saved: {path}.pdf")

if __name__ == "__main__":
    main()
