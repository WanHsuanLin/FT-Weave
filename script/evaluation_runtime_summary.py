"""Summarize the C++ kernel timings produced by ``cpp/ftweave_bench``.

Reads ``output/evaluation/runtime/per_call_timing.csv`` (one row per recorded
kernel call) and writes, next to it, ``decision_runtime_summary.csv``: per
(policy, decision kind, component, n_qubits) the number of decisions and the
C++ mean, standard deviation, median, 99th percentile and maximum in
microseconds, per *controller decision*, i.e. for everything executed between
two controller<->hardware interactions. Component ``total`` is the whole
decision; the other components split it (a decision that does not run a
component counts as zero for it). The per-kernel statistics are printed.

Each call is timed as the median of seven repeated executions (``measure`` in
``cpp/bench.cpp``), so the maximum over calls is the slowest *input*, not an
operating-system outlier.

Run from the repository root (``--dir output/evaluation/runtime/async`` for the
asynchronous traces of the control-latency study)::

    uv run script/evaluation_runtime_summary.py
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

OUT_DIR = "output/evaluation/runtime"
# (architecture, kernel). Forward/return routing and AOD scheduling are shared
# code, but are reported per architecture because the workloads differ.
KERNELS = [
    (("star", "angle_collection"), "STAR: angle collection (Alg. 3)"),
    (("star", "angle_assignment"), "STAR: angle assignment (Alg. 4)"),
    (("star", "teleport_assignment"), "STAR: teleportation assignment (Alg. 4)"),
    (("star", "teleport_matching"), "STAR: of which matching"),
    (("star", "forward_routing"), "STAR: forward routing (Alg. 5)"),
    (("star", "rematerialization"), "STAR: rematerialization (Alg. 7)"),
    (("star", "movement_scheduling"), "STAR: AOD scheduling, forward"),
    (("star", "return_routing"), "STAR: return routing (Alg. 6)"),
    (("star", "return_scheduling"), "STAR: AOD scheduling, return"),
    (("star", "release"), "STAR: factory release"),
    (("star", "reassign"), "STAR: factory reassignment"),
    (("tcult", "cult_redistribution"), "Cultivation: check-stage redistribution"),
    (("tcult", "cult_teleport_assignment"), "Cultivation: teleportation assignment (Alg. 4)"),
    (("tcult", "cult_teleport_matching"), "Cultivation: of which matching"),
    (("tcult", "forward_routing"), "Cultivation: forward routing (Alg. 5)"),
    (("tcult", "cult_rematerialization"), "Cultivation: rematerialization (Alg. 7)"),
    (("tcult", "movement_scheduling"), "Cultivation: AOD scheduling, forward"),
    (("tcult", "return_routing"), "Cultivation: return routing (Alg. 6)"),
    (("tcult", "return_scheduling"), "Cultivation: AOD scheduling, return"),
]
# Kernel -> component of its decision. The teleportation assignment is split
# into the matching and the refinement with the separately timed matching
# (decision kind "info" in the per-call CSV).
COMPONENT = {
    "angle_collection": "angle_collection",
    "angle_assignment": "angle_assignment",
    "teleport_assignment": "assignment",
    "cult_teleport_assignment": "assignment",
    "forward_routing": "forward_routing",
    "rematerialization": "rematerialization",
    "cult_rematerialization": "rematerialization",
    "movement_scheduling": "aod_scheduling",
    "return_routing": "return_routing",
    "return_selection": "return_routing",
    "return_scheduling": "aod_scheduling",
    "release": "release",
    "reassign": "reassign",
    "cult_redistribution": "redistribution",
}
MATCHING_INFO = {"teleport_matching", "cult_teleport_matching"}
# "prepare": angle collection and angle assignment before a preparation round.
# "teleport": everything needed before the forward teleportation move can be
# issued (assignment, forward routing, rematerialization, AOD scheduling); the
# only decision on the critical path. "return": return routing and its AOD
# scheduling, needed only once the teleportation gate has finished. "update":
# bookkeeping after the teleportation outcomes (release of resources whose
# angle is no longer needed, re-pointing of unused resources).
DECISIONS = [
    ("sync", "prepare", "STAR: preparation dispatch"),
    ("sync", "teleport", "STAR: teleportation, forward"),
    ("sync", "return", "STAR: teleportation, return"),
    ("sync", "update", "STAR: outcome update"),
    ("tcult", "redistribute", "Cultivation: check-stage redistribution"),
    ("tcult", "teleport", "Cultivation: teleportation, forward"),
    ("tcult", "return", "Cultivation: teleportation, return"),
]


def _stats(us: pd.Series) -> dict:
    return {
        "calls": int(us.size),
        "mean_us": us.mean(),
        "std_us": us.std(ddof=0),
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

    # ---- per controller decision, split into components ---------------------
    info = calls[calls["decision_kind"] == "info"]
    real = calls[calls["decision_kind"] != "info"].copy()
    real["component"] = real["kernel"].map(COMPONENT)
    if real["component"].isna().any():
        raise SystemExit(f"unmapped kernels: {sorted(real[real.component.isna()].kernel.unique())}")
    dkey = ["n_qubits", "policy", "run", "decision"]
    kind = real.groupby(dkey)["decision_kind"].first()
    comp = real.pivot_table(index=dkey, columns="component", values="cpp_us",
                            aggfunc="sum", fill_value=0.0)
    comp["total"] = comp.sum(axis=1)
    matching = (info[info["kernel"].isin(MATCHING_INFO)].groupby(dkey)["cpp_us"].sum()
                .reindex(comp.index, fill_value=0.0))
    if "assignment" in comp:
        # The matching is timed in a separate run of the same input; clip the
        # difference at zero against timer noise.
        comp["matching"] = matching.clip(upper=comp["assignment"])
        comp["refinement"] = comp["assignment"] - comp["matching"]
    comp["decision_kind"] = kind
    py_total = real.groupby(dkey)["py_us"].sum()
    rows = []
    for (n, policy, kind_), g in comp.reset_index().groupby(["n_qubits", "policy", "decision_kind"]):
        for component in [c for c in g.columns if c not in dkey + ["decision_kind"]]:
            if g[component].max() == 0.0:
                continue
            row = {"policy": policy, "decision": kind_, "component": component, "n_qubits": n,
                   **_stats(g[component])}
            if component == "total":
                row["python_median_us"] = py_total.loc[g.set_index(dkey).index].median()
            rows.append(row)
    decision_df = pd.DataFrame(rows)
    decision_df.to_csv(os.path.join(args.dir, "decision_runtime_summary.csv"),
                       index=False, float_format="%.3f")

    kernel_df["key"] = list(zip(kernel_df["arch"], kernel_df["kernel"]))
    total_df = decision_df[decision_df["component"] == "total"].copy()
    total_df["key"] = list(zip(total_df["policy"], total_df["decision"]))
    decision_df = total_df
    decision_rows = [((p, k), name) for p, k, name in DECISIONS]
    for title, column in [("mean", "mean_us"), ("max", "max_us")]:
        print(f"C++ {title} latency per kernel call [us], by number of logical qubits")
        print(_table(kernel_df, KERNELS, "Kernel", column), "\n")
    for title, column in [("mean", "mean_us"), ("std", "std_us"), ("max", "max_us")]:
        print(f"C++ {title} latency per controller decision [us]")
        print(_table(decision_df, decision_rows, "Decision", column), "\n")
    print("Python prototype median latency per controller decision [us]")
    print(_table(decision_df, decision_rows, "Decision", "python_median_us"), "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
