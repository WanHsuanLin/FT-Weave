"""Summarize the C++ kernel timings produced by ``cpp/ftweave_bench``.

Reads ``output/evaluation/runtime_bench/per_call_timing.csv`` (one row per
recorded kernel call) and writes, next to it:

``kernel_runtime_summary.csv``
    Per (architecture, kernel, n_qubits): number of calls, C++ median / p99 / max, and the
    Python-prototype median, all in microseconds.
``decision_runtime_summary.csv``
    Per (policy, decision kind, n_qubits): the same statistics for the *sum* of
    all kernels executed in one controller decision, i.e. between two
    controller<->hardware interactions.
``runtime_scaling.pdf``
    Median (line) and maximum (marker) latency against problem size.

Run from the repository root::

    uv run script/revision/runtime_bench/summarize_runtime.py
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = "output/evaluation/runtime_bench"
# (architecture, kernel). Forward/return routing and AOD scheduling are shared
# code, but are reported per architecture because the workloads differ.
KERNELS = [
    (("star", "angle_collection"), "STAR: angle collection (Alg. 3)"),
    (("star", "angle_assignment"), "STAR: angle assignment (Alg. 4)"),
    (("star", "teleport_assignment"), "STAR: teleportation assignment (Alg. 4)"),
    (("star", "forward_routing"), "STAR: forward routing (Alg. 5)"),
    (("star", "rematerialization"), "STAR: rematerialization (Alg. 7)"),
    (("star", "movement_scheduling"), "STAR: AOD scheduling, forward"),
    (("star", "return_routing"), "STAR: return routing (Alg. 6)"),
    (("star", "return_scheduling"), "STAR: AOD scheduling, return"),
    (("star", "release"), "STAR: factory release"),
    (("star", "reassign"), "STAR: factory reassignment"),
    (("tcult", "cult_redistribution"), "Cultivation: check-stage redistribution"),
    (("tcult", "cult_teleport_assignment"), "Cultivation: teleportation assignment (Alg. 4)"),
    (("tcult", "forward_routing"), "Cultivation: forward routing (Alg. 5)"),
    (("tcult", "movement_scheduling"), "Cultivation: AOD scheduling, forward"),
    (("tcult", "return_routing"), "Cultivation: return routing (Alg. 6)"),
    (("tcult", "return_scheduling"), "Cultivation: AOD scheduling, return"),
]
# "Forward" is everything needed before the teleportation move can be issued
# (assignment, forward routing, rematerialization, AOD scheduling) and sits on
# the critical path. "Return" (return routing and its AOD scheduling) is only
# needed once the teleportation gate has finished, so it overlaps with the gate.
DECISIONS = [
    ("sync", "prepare", "STAR sync: preparation dispatch"),
    ("sync", "teleport", "STAR sync: teleportation, forward"),
    ("sync", "return", "STAR sync: teleportation, return"),
    ("sync", "update", "STAR sync: round update"),
    ("async", "prepare", "STAR async: preparation dispatch"),
    ("async", "teleport", "STAR async: teleportation, forward"),
    ("async", "return", "STAR async: teleportation, return"),
    ("async", "update", "STAR async: factory release"),
    ("tcult", "redistribute", "Cultivation: check-stage redistribution"),
    ("tcult", "teleport", "Cultivation: teleportation, forward"),
    ("tcult", "return", "Cultivation: teleportation, return"),
]


def _stats(us: pd.Series) -> dict:
    return {
        "calls": int(us.size),
        "median_us": us.median(),
        "p99_us": us.quantile(0.99),
        "max_us": us.max(),
    }


def _table(df: pd.DataFrame, rows: list[tuple], label: str, column: str) -> str:
    """Markdown table: one row per entry of *rows*, one column per size."""
    sizes = sorted(df["n_qubits"].unique())
    lines = [f"| {label} | " + " | ".join(str(s) for s in sizes) + " |",
             "|---|" + "---:|" * len(sizes)]
    for key, name in rows:
        sub = df[df["key"] == key].set_index("n_qubits")[column]
        cells = [f"{sub[s]:.1f}" if s in sub.index else "-" for s in sizes]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", default=OUT_DIR)
    args = parser.parse_args()

    calls = pd.read_csv(os.path.join(args.dir, "per_call_timing.csv"))
    mismatches = int((calls["match"] == 0).sum())
    print(f"{len(calls)} kernel calls, {mismatches} C++/Python output mismatches\n")
    calls["cpp_us"] = calls["cpp_ns"] / 1e3
    calls["py_us"] = calls["py_ns"] / 1e3

    # ---- per kernel ---------------------------------------------------------
    rows = []
    calls["arch"] = calls["policy"].where(calls["policy"] == "tcult", "star")
    for (arch, kernel, n), g in calls.groupby(["arch", "kernel", "n_qubits"]):
        rows.append({"arch": arch, "kernel": kernel, "n_qubits": n, **_stats(g["cpp_us"]),
                     "python_median_us": g["py_us"].median()})
    kernel_df = pd.DataFrame(rows)
    kernel_df.to_csv(os.path.join(args.dir, "kernel_runtime_summary.csv"),
                     index=False, float_format="%.3f")

    # ---- per controller decision ------------------------------------------
    per_decision = (
        calls.groupby(["n_qubits", "policy", "run", "decision", "decision_kind"],
                      as_index=False)[["cpp_us", "py_us"]].sum()
    )
    rows = []
    for (policy, kind, n), g in per_decision.groupby(["policy", "decision_kind", "n_qubits"]):
        rows.append({"policy": policy, "decision": kind, "n_qubits": n,
                     **_stats(g["cpp_us"]), "python_median_us": g["py_us"].median()})
    decision_df = pd.DataFrame(rows)
    decision_df.to_csv(os.path.join(args.dir, "decision_runtime_summary.csv"),
                       index=False, float_format="%.3f")

    kernel_df["key"] = list(zip(kernel_df["arch"], kernel_df["kernel"]))
    decision_df["key"] = list(zip(decision_df["policy"], decision_df["decision"]))
    decision_rows = [((p, k), name) for p, k, name in DECISIONS]
    for title, column in [("median", "median_us"), ("max", "max_us")]:
        print(f"C++ {title} latency per kernel call [us], by number of logical qubits")
        print(_table(kernel_df, KERNELS, "Kernel", column), "\n")
    for title, column in [("median", "median_us"), ("p99", "p99_us"), ("max", "max_us")]:
        print(f"C++ {title} latency per controller decision [us]")
        print(_table(decision_df, decision_rows, "Decision", column), "\n")
    print("Python prototype median latency per controller decision [us]")
    print(_table(decision_df, decision_rows, "Decision", "python_median_us"), "\n")

    # ---- figure ---------------------------------------------------------------
    star_rows = [r for r in decision_rows if r[0][0] != "tcult"]
    cult_rows = [r for r in decision_rows if r[0][0] == "tcult"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), sharey=True)
    for ax, df, entries, title in [
        (axes[0], kernel_df, KERNELS, "Per kernel call"),
        (axes[1], decision_df, star_rows, "Per controller decision, STAR"),
        (axes[2], decision_df, cult_rows, "Per controller decision, T-cultivation"),
    ]:
        for i, (key, name) in enumerate(entries):
            sub = df[df["key"] == key].sort_values("n_qubits")
            color = f"C{i % 10}"
            ax.plot(sub["n_qubits"], sub["median_us"], "-" if i < 10 else "--",
                    color=color, label=name)
            ax.plot(sub["n_qubits"], sub["max_us"], "x", color=color, markersize=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of logical qubits (= number of factories)")
        ax.set_title(title)
        ax.grid(True, which="both", linewidth=0.3, alpha=0.5)
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("C++ latency (µs): median (line), max (×)")
    fig.tight_layout()
    fig_path = os.path.join(args.dir, "runtime_scaling.pdf")
    fig.savefig(fig_path)
    fig.savefig(fig_path.replace(".pdf", ".png"), dpi=160)
    print(f"Wrote {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
