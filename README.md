# FT-Weave

A real-time compilation framework for fault-tolerant quantum architectures.

FT-Weave compiles a logical circuit onto an early fault-tolerant (EFTQC) neutral-atom
architecture by jointly orchestrating **resource preparation**, **teleportation
routing**, and **teleportation-correction handling** — deferring the decisions that
depend on probabilistic hardware outcomes to runtime instead of baking them into a
static schedule. It is instantiated here on two representative EFTQC architectures,
**transversal STAR** and a **T-cultivation-based** architecture, and reports both
end-to-end execution time and logical fidelity.

This repository is the reference implementation for the paper *FT-Weave: Real-Time
Compilation Framework for Fault Tolerant Quantum Architectures* — see
[§3, Reproducing the paper](#3-reproducing-the-paper).

---

## 1. Design and goals

### The problem

Magic-state preparation and consumption are fundamentally probabilistic. A factory
attempt may fail; a teleportation may need correction. Compilers that schedule
execution offline must therefore assume a *fixed* factory throughput — and when the
real throughput deviates, the static schedule stalls and hardware sits idle.

The cost of a non-Clifford gate is consequently an *architectural and runtime*
question, not a gate-count question. It depends on where factories sit relative to
data qubits, how many atoms an AOD (acousto-optic deflector) can move in parallel,
and how the runtime reacts when a preparation fails. FT-Weave exists to make those
decisions at runtime, and to make their consequences measurable.

### The framework

FT-Weave organizes execution around **four recurring stages** — resource
preparation, resource assignment, routing, and correction handling — and partitions
decisions across them into a static and a dynamic phase:

| Phase       | Decisions                                                                                                                  | Determined by                    |
| ----------- | -------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| **Static**  | logical circuit scheduling → microarchitecture design → static routing → initial factory assignment                         | the circuit and the architecture |
| **Dynamic** | teleportation assignment → routing for teleportation → factory-assignment update, closing the loop on hardware feedback     | probabilistic runtime outcomes   |

The stages are *interfaces*, not implementations: each architecture plugs its own
preparation protocol and optimization policy into the same compilation flow. That is
what lets STAR and T-cultivation be compared under one movement model, one error
model, and one scheduler.

### The two architectures

| Architecture      | Non-Clifford primitive           | Preparation                                                                   |
| ----------------- | -------------------------------- | ----------------------------------------------------------------------------- |
| **STAR**          | arbitrary-angle `Rz(θ)` directly | transversal multi-rotation (TMR), 6 QEC cycles per attempt, then RUS teleportation; a failed teleportation creates a *corrective* rotation demand that feeds back into the next round |
| **T-cultivation** | `T` gates (`Rz` via Gridsynth)   | two-stage cultivation: a small-footprint *check* stage (12.5 QEC cycles) feeding an *escape* stage (0.5 cycles at d = 7, 9; 6 at d = 13) |

### Compilation techniques

Each technique targets one stage of the flow. All are independent flags on a single
code path rather than separate implementations, which is what makes the ablation in
figure 8 meaningful — two strategies differ only in the flags named in their setting
tuple.

| Technique                            | Stage        | Where it lives                                     |
| ------------------------------------ | ------------ | -------------------------------------------------- |
| Dynamic angle collection             | preparation  | `src/star/tmr/angle_collection.py`, `factory_angle_assignment/` |
| Check-stage factory redistribution   | preparation  | `complete_stage1_preparation` in `src/t_cultivation/util.py` |
| Routing-aware factory assignment     | assignment   | `src/star/tmr/tmr_assignment.py`, `src/star/rus/rus_assignment/` |
| Movement optimization                | routing      | `src/star/rus/rus_routing/` (forward + return moves) |
| Resource rematerialization           | prep/routing | `consider_skip_rus` in `src/star/analog_rotation_execution.py` |
| Synchronous / asynchronous policy    | execution    | `analog_rotation_execution.py` vs `analog_rotation_execution_parallel.py` |

> Note: the code and figure labels call resource rematerialization *operation
> rematerialization*; the paper uses the former.

### Design principles

**Discrete-event execution, not gate counting.** Compilation produces an *execution
log*: a flat list of timestamped events (`TMR`, `move`, `CNOT`, `return_move`,
`RUS_success`, `SE_q`, …), each annotated with the factories and logical qubits it
touches. The log is the single intermediate representation. Runtime profiling,
fidelity simulation, and every figure in the paper are pure functions of it. Nothing
is estimated by formula after the fact.

**Randomness is first-class.** Preparation, cultivation, and teleportation all
succeed probabilistically, so a compiled circuit is a *sample*, not a fixed schedule.
Every entry point takes an explicit `numpy.random.Generator`, and the evaluations
average over seeded trials (`seed = 42 + trial`).

**The hardware model is configurable.** The reported numbers instantiate one
representative neutral-atom execution model, not a universal hardware configuration.
Error rates live in `src/error_model/`; operation latencies and success rates live in
`src/star/config.py` and `src/t_cultivation/config.py`, each with an `update_config()`
entry point.

### Repository layout

```
src/
  circuit/            OpenQASM loading, gate-set validation, layer partitioning (static stage 1)
  ds/                 device state: factory pools, atom grid, microarchitecture (static stage 2)
  star/               STAR instantiation
    tmr/                angle collection and routing-aware factory assignment
    rus/                RUS teleportation, routing, return-move optimization
  t_cultivation/      T-cultivation instantiation (check stage / escape stage)
  execution_log/      execution-log construction, movement, logical-SE scheduling
  error_model/        physical error rates and the surface-code logical error model
  fidelity_simulation/  execution log -> end-to-end logical fidelity
  animator/           execution timeline and movement-schedule figures
  util.py             execution-log analysis and profiling

script/
  examples/           minimal end-to-end compile examples (start here)
  figures/            paper figure/table generators, one per file:
                      plot_figNN_*.py (figure NN), write_tableNN_*.py (table NN, LaTeX)
  revision/           revision analyses: paper numbers, feedback-latency and
                      nonuniform studies, parallel sweep runner (see "Revision scripts")
  evaluation_fidelity_star.py            STAR evaluation sweep -> CSV (figures 9, 12)
  evaluation_fidelity_t_cultivation.py   T-cultivation evaluation sweep -> CSV (figures 9, 12)
  evaluation_ablation.py        compilation-strategy ablation, d = 9 -> CSV (figure 8, tables VI, VII)
  evaluation_distillation_{star,footprint}.py   15-to-1 factory sweeps -> CSV (figures 10, 11)

test/                 pytest suite

output/
  evaluation/fidelity/          evaluation sweep CSVs
  evaluation/raw_per_trial_qec_cycles.csv  ablation sweep (figure 8, table VI)
  evaluation/revision_30seeds/  paper numbers, table VII sweep, figure 8 data points
  evaluation/distillation/      distillation sweep CSVs
  figures/              paper figures only, PDF only, named after their script (plot_figNN_<name>.py -> figNN_<name>*.pdf)
  examples/             output of the example scripts (not tracked)
```

---

## 2. Usage

### Install

The project uses [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync
```

All commands below are run from the repository root, and all output paths are
relative to it.

Run the test suite with:

```bash
uv run pytest test -q
```

### Compile a circuit

Two minimal, self-contained examples show the full path from a circuit to an
execution log. STAR takes **Clifford+Rz** circuits; T-cultivation takes
**Clifford+T** circuits.

```bash
uv run script/examples/compile_star_circuit.py --plot
```

```bash
uv run script/examples/compile_t_cultivation_circuit.py --no-split-layers --plot
```

Each prints the layered circuit and a per-layer event summary, and with `--plot`
writes a timeline PDF to `output/examples/`. Both accept
`--qasm <file>` for your own OpenQASM 2.0 circuit and `--hand-built` to use the
programmatic IR instead. See [`script/examples/README.md`](script/examples/README.md)
for the circuit input formats and the compile modes.

### Compile from Python

```python
import numpy as np
from src.circuit.circuit_info import count_qubits
from src.circuit.layer_partition import partition_into_layers
from src.circuit.placement import resolve_qubit_layout
from src.circuit.qasm_loader import load_qasm_file
from src.star.general_circuit_star import compile_circuit_star

flat = load_qasm_file("script/examples/minimal_clifford_rz.qasm")
n_qubits = count_qubits(flat)

circuit, execution_logs, profiling = compile_circuit_star(
    partition_into_layers(flat),          # static stage 1: logical circuit scheduling
    n_qubits=n_qubits,
    qubit_layout=resolve_qubit_layout(n_qubits),
    placement="col_based",                # static stage 2: microarchitecture design
    code_distance=7,
    config={
        "n_aods": 2,
        "rng": np.random.default_rng(0),
        "consider_skip_rus": 2,           # resource rematerialization
        "trivial_return": False,          # optimized return movement
        "decompose_move": True,
        "tmr_assignment_method": "matching",   # routing-aware factory assignment
        "prepare_lookahead_angles": True,      # dynamic angle collection
        "save_log": False,
    },
    parallel_execution=False,             # synchronous execution policy
    analyze_result=True,
)
```

`execution_logs` is one timestamped event list per circuit layer; `profiling` breaks
each rotation round into movement, preparation, and teleportation time.

### Compilation strategies

A STAR strategy is the tuple
`(placement, prepare_lookahead_angles, trivial_return, consider_skip_rus, decompose_move, parallel_execution)`:

| Knob                       | Effect                                                                |
| -------------------------- | --------------------------------------------------------------------- |
| `placement`                | microarchitecture: `col_based` is the alternating-column layout that interleaves factories with data qubits; `seperate_region_row` puts factories in a separate region on the opposite side of the lattice |
| `prepare_lookahead_angles` | dynamic angle collection — speculatively allocate factory budget to upcoming rotation demands |
| `trivial_return`           | return magic states along the reverse of the forward path, instead of an optimized return route |
| `consider_skip_rus`        | resource rematerialization: `2` regenerates a resource when that beats routing an existing one; `0` disables it |
| `decompose_move`           | split one transfer into independently scheduled AOD legs               |
| `parallel_execution`       | asynchronous per-factory execution instead of synchronous round boundaries |

A T-cultivation strategy is `(trivial_return, decompose_move, redistribute_stage1_success)`,
where the last flag enables check-stage factory redistribution; an optional
execution mode adds `"rematerialize"` (resource rematerialization) or
`"static_schedule"` (static baseline).

`MAIN_SETTINGS` in
[`script/evaluation_fidelity_star.py`](script/evaluation_fidelity_star.py),
`("col_based", False, False, 2, True, False)`, is the full FT-Weave configuration:
the orange bar of figure 8, used for figure 9 and every fidelity comparison
(figure 12). Its T-cultivation counterpart is the last `ABLATION_GRID` entry of
[`script/evaluation_fidelity_t_cultivation.py`](script/evaluation_fidelity_t_cultivation.py),
`("col_based", False, True, True, "rematerialize")`: optimized return with
decomposition, check-stage redistribution and resource rematerialization.
The cumulative strategies of figure 8 (static baseline, FT-Weave, + routing-aware
assignment, + routing opt., + resource rematerialization, and the asynchronous
alternative) are the `STAR_CONFIGS` / `T_CONFIGS` of
[`script/figures/plot_fig08_split_microarchitecture.py`](script/figures/plot_fig08_split_microarchitecture.py),
selected from the ablation sweep below.

### Run an evaluation sweep

Both evaluation scripts compile a second-order Trotter layer of the 2D
transverse-field Ising model — the paper's workload — across compile strategies ×
AOD count × code distance × problem size, and write CSVs to
`output/evaluation/fidelity/`:

```bash
uv run script/evaluation_fidelity_star.py
```

```bash
uv run script/evaluation_fidelity_t_cultivation.py
```

The sweep covers 4×4 to 10×10 logical qubits with one factory per logical qubit,
1, 2, 3 and 5 AODs, surface-code distances d = 7, 9, 13, and 30 seeded trials per
configuration (trial `t` uses seed `42 + t`). Patch movement takes 0.5 QEC cycles
per row or column (the linear transport model). By default each run **rewrites** its
CSVs, so repeating it reproduces the same data; pass `--append` to stitch several
sweeps into one file and `--trials N` to change the trial count.

The two sweeps run one configuration at a time. To produce the same CSVs faster,
split over CPU cores:

```bash
uv run script/revision/run_official_sweeps_parallel.py
```

### Run the compilation-strategy ablation

```bash
uv run script/evaluation_ablation.py
```

Runs the figure 8 workload (one Trotter step, d = 9) for every combination of the
compile flags on both layouts, 1, 2, 3 and 5 AODs and 30 trials, and writes one row
per trial to `output/evaluation/raw_per_trial_qec_cycles.csv`.
Figure 8 and table VI read it, and table VII (`write_table07_lookahead.py`)
reuses its compile setup for its own sweep. Its full-configuration rows are
identical, trial for trial, to the d = 9 rows of the evaluation sweeps above.
`--resume` keeps the trials already in the CSV and runs only the missing ones.

### Evaluate distillation factories

`src/distillation/` executes surface-code 15-to-1 factories with the STAR
backend. Only these factory sweeps use the kinematic transport model
(`src.ds.set_transport_model("kinematic", code_distance=...)`: acceleration-limited
legs plus pickup and drop-off overheads); every TFIM evaluation uses the linear one. The protocol files are the ones of the lane-based FT-Weave factory
model, read with one logical qubit per block:

| Variant | File | Circuit |
| --- | --- | --- |
| `5patch` | `15-to-1-5patch.json` | five patches; 15 `Rz(π/4)` in three T layers, ten CNOT layers with the routing written in the file |
| `16patch` | `15-to-1-16patch.json` | fifteen measured patches plus the output; four CNOT layers, then all 15 `Rz(π/4)` in one T layer |

The opening `PrepareT` layer of the five-patch factory is a direct injection:
lane patches are prepared in place, and under real-time control a T state held
by a resource patch can instead be moved onto the lane site (only that move is
charged). `theoretical_bound` accounts for it.

`simulate_factories` (`src/distillation/scheduler.py`) runs `n` factories next to
a shared pool of resource patches:

- **Resource patches** generate the noisy T states, in global rounds of SE
  rounds plus the injection. Allocation, teleportation matching and routing
  are the STAR backend's. A failed T teleportation is corrected by a
  transversal S on the lane patch: a bare gate, no resource state.
- **Gates are bare.** A CNOT takes no time and its operands owe an SE round.
- **SE is one shared resource:** machine-wide epochs that never overlap.
  `merge_se=False` is the vanilla scheduling (the SE of the static circuit and
  of the dynamic magic generation are dispatched independently, so their
  epochs queue); `merge_se=True` drains the non-SE work and runs what both
  sides owe as one epoch.
- **Invocation:** `prepare_ahead=False` requests a T layer when its factory
  reaches it (on demand); `True` requests it as soon as the factory leaves the
  previous one.
- **Between factories:** `lane_sync=True` starts every layer for all factories
  together, sharing AOD passes; `False` lets a factory that finishes its T
  layer proceed on its own.
- **Layouts:** `alternating` interleaves lane rows and resource rows; `split`
  keeps two regions.

```bash
uv run script/evaluation_distillation_star.py
```

Ablation on `n` five-patch factories with `5n` resource patches, for both
layouts: static schedule, FT-Weave (vanilla scheduling), + SE merging,
+ routing optimization, + asynchronous factories.

```bash
uv run script/evaluation_distillation_footprint.py
```

Architecture study on a fixed footprint (20, 25, 30, 32, 40 patches): 16-patch
factories (two from 40 patches) or one to three 5-patch factories, the rest of
the footprint being resource patches. Reports the steady-state throughput and the space-time cost
per output T state against `theoretical_bound` (no movement, no waiting, no
discarded state).

```bash
# Paper figures (one AOD): rerun only what they use, then plot.
uv run script/evaluation_distillation_star.py --n-aods 1 --attempts 4
uv run script/evaluation_distillation_footprint.py --n-aods 1 --executions sync --footprints 20 25 30 32
uv run script/figures/plot_fig10_t_factory.py   # figure 10: (a) strategies, (b) architectures
uv run script/figures/plot_fig11_distillation_timeline.py   # figure 11
```

Results go to `output/evaluation/distillation/`, figures 10 and 11 to
`output/figures/`. The reported
time is the average T production time: a factory's last delivery divided by
its number of deliveries, averaged over the factories.

---

## 3. Reproducing the paper

**FT-Weave: Real-Time Compilation Framework for Fault Tolerant Quantum
Architectures.**

> **TODO — citation.** The manuscript version in hand carries no author list
> (anonymized for review). Fill in the authors, venue, and BibTeX entry before
> release. Preprint: <https://arxiv.org/pdf/2509.18294>

### Figure map

Every generated figure lands in `output/figures/`, named for its number in the
paper and its caption:

| Figure | Script                                                                              | Output under `output/figures/`                              |
| ------ | ----------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| 3      | `script/figures/plot_fig03_execution_abstraction.py`                    | `fig03_execution_abstraction.pdf`       |
| 5      | `script/figures/plot_fig05_06_compilation_strategies.py` | `fig05_compilation_strategies_no_text.pdf`         |
| 6      | *(same script)*                                                                     | `fig06_compilation_strategies_movement_schedules/`: `baseline/round1_*`, `optimized/round1_*`, `optimized_with_rematerialization/round5_*` (`_move.pdf`, `_return.pdf`) |
| 7      | `script/figures/plot_fig07_synchronous_vs_asynchronous.py`        | `fig07_synchronous_vs_asynchronous_no_text.pdf` |
| 8      | `script/figures/plot_fig08_split_microarchitecture.py`                              | `fig08_split_microarchitecture_d9.pdf`                        |
| 9      | `script/figures/plot_fig09_runtime_profiles.py`                                     | `fig09_runtime_profiles_d9.pdf`                               |
| 10     | `script/figures/plot_fig10_t_factory.py`                                            | `fig10_t_factory_d9.pdf`                                      |
| 11     | `script/figures/plot_fig11_distillation_timeline.py`                                | `fig11_distillation_timeline_d9.pdf` |
| 12     | `script/figures/plot_fig12_overall_infidelity.py`                                   | `fig12_overall_infidelity.pdf`                      |

| Table | Script                                          | Output                                                       |
| ----- | ----------------------------------------------- | ------------------------------------------------------------ |
| VI    | `script/figures/write_table06_ablation.py <path/to/table_ablation.tex>` | LaTeX table from `paper_numbers.csv` |
| VII   | `script/figures/write_table07_lookahead.py --table <path/to/table_lookahead.tex>` | runs the lookahead sweep, then writes the LaTeX table (`--summary-only` reuses the per-trial CSV) |

Figures 1, 2, and 4 are hand-drawn conceptual diagrams with no generating script.
Tables I–V are written by hand.

Figures 3, 5, 6, and 7 are self-contained: they compile their own examples on the
fly. The others read sweep CSVs, so run the sweeps first:

| Data                                           | Produced by                                   | Used by |
| ---------------------------------------------- | --------------------------------------------- | ------- |
| `output/evaluation/fidelity/*.csv`             | `evaluation_fidelity_star.py`, `evaluation_fidelity_t_cultivation.py` | figures 9, 12 |
| `output/evaluation/raw_per_trial_qec_cycles.csv` | `evaluation_ablation.py` | figure 8, table VI (via `paper_numbers.py`) |
| `output/evaluation/distillation/*.csv`         | `evaluation_distillation_star.py`, `evaluation_distillation_footprint.py` | figures 10, 11 |

The two groups are independent, so their order does not matter.

Only figures that appear in the paper are written, each as a single PDF in the
version the paper uses: the timeline figures 5 and 7 without in-box labels
(`_no_text`), figure 3 with them. Figures 3 and 6 are then assembled in
PowerPoint in the paper repository (`eftqc_arch.pptx`,
`optimized_vs_unoptimized_exec_diagram.pptx`); figure 6 uses the six
movement-schedule panels listed above, the rounds highlighted in figure 5.

### Full reproduction

```bash
uv sync
# 1. Data (30 trials per configuration by default)
uv run script/evaluation_fidelity_star.py
uv run script/evaluation_fidelity_t_cultivation.py
uv run script/evaluation_ablation.py
uv run script/evaluation_distillation_star.py --n-aods 1 --attempts 4
uv run script/evaluation_distillation_footprint.py --n-aods 1 --executions sync --footprints 20 25 30 32
uv run script/revision/paper_numbers.py
# 2. Figures
uv run script/figures/plot_fig03_execution_abstraction.py
uv run script/figures/plot_fig05_06_compilation_strategies.py
uv run script/figures/plot_fig07_synchronous_vs_asynchronous.py
uv run script/figures/plot_fig08_split_microarchitecture.py
uv run script/figures/plot_fig09_runtime_profiles.py
uv run script/figures/plot_fig10_t_factory.py
uv run script/figures/plot_fig11_distillation_timeline.py
uv run script/figures/plot_fig12_overall_infidelity.py
# 3. Tables (write into the paper's table/ folder)
uv run script/figures/write_table06_ablation.py table_ablation.tex
uv run script/figures/write_table07_lookahead.py --table table_lookahead.tex
```

The sweeps take minutes to tens of minutes each on a laptop
(`run_official_sweeps_parallel.py` shortens the first two); the figure scripts take
seconds to a couple of minutes. `write_table07_lookahead.py` runs its own sweep;
`--summary-only` rebuilds the table from the saved per-trial CSV.


### What each figure script does

**Figure 3** — `plot_fig03_execution_abstraction.py`. The execution
abstraction shared by both architectures, at minimal scale (one logical qubit, two
factories): TMR preparation then RUS teleportation for STAR on top, check stage then
escape stage then teleportation for T-cultivation below.

**Figures 5 and 6** — `plot_fig05_06_compilation_strategies.py`.
Identical-angle `Rz` gates on 25 logical qubits with 25 factories and **one AOD**,
compiled three ways: the unoptimized baseline, the coordinated assignment and
movement optimizations of §IV, and the same plus resource rematerialization. Writes
the stacked execution timeline (figure 5) and, per strategy, the
per-teleportation-round movement schedules on a distance-3 surface-code toy layout
(figure 6). Which rounds are highlighted on the timeline — and therefore which
movement schedules the paper shows — is set by `--row-rus-shade-rounds`
(default `1|1,5|5`).

**Figure 7** — `plot_fig07_synchronous_vs_asynchronous.py`. The same 25-qubit /
25-factory workload with **four AODs**, under synchronous and asynchronous
execution: the timeline on the left, the movement schedule for the highlighted
window on the right, with the realtime-control events each policy requires marked
on the timeline. The window is set by `--trap-window-start` /
`--trap-window-end`.

**Figure 8** — `plot_fig08_split_microarchitecture.py`. Reads
`output/evaluation/raw_per_trial_qec_cycles.csv` (d = 9, 30
seeds). Top row: cumulative compilation strategies with one AOD; bottom row:
execution time against qubit count for 1, 2, 3 and 5 AODs.

**Figure 9** — `plot_fig09_runtime_profiles.py`. Reads
`star_full_trotter_profiling_results.csv` and
`t_cultivation_fidelity_profiling_results.csv` at d = 9 and decomposes
end-to-end execution time into preparation and movement components, for the full
configuration with one and five AODs.

**Figure 10** — `plot_fig10_t_factory.py`. 15-to-1 factories at d = 9 with one
AOD: (a) the compilation strategies, (b) the factory architectures on a fixed
footprint. Reads `output/evaluation/distillation/`.

**Figure 11** — `plot_fig11_distillation_timeline.py`. Per-patch timelines of two
five-patch factories with ten shared resource patches and one AOD under
FT-Weave, + SE merging and asynchronous factories, stacked on one time axis.

**Figure 12** — `plot_fig12_overall_infidelity.py`. Overall execution infidelity against qubit
count for the physical baseline, STAR at d = 7 and 9, and T-cultivation at
d = 7, 9, and 13, for the full configuration with one AOD, with shaded min/max bands across the 30
trials. The script also prints the
per-case infidelity table, the per-error-source breakdown and pairwise
improvement factors.

### Revision scripts

`script/revision/` holds the analyses added for the revision that are not a figure
or table generator:

| Script | Role |
| ------ | ---- |
| `paper_numbers.py` | every reduction, speedup and 95% bootstrap interval quoted in the text, from the ablation sweep -> `revision_30seeds/paper_numbers.csv` (also the input of table VI) |
| `run_official_sweeps_parallel.py` | the two evaluation sweeps split over CPU cores; same CSVs as running them one after the other |
| `run_fig08_nonuniform.py` | the figure 8 STAR strategies on a random-coefficient TFIM (response letter; not in the paper) |
| `run_feedback_latency.py` | STAR execution time with nonzero classical feedback latency (response letter; not in the paper) |
| `runtime_bench/` | wall-clock timing of the runtime scheduling kernels (response letter; not in the paper) |

### Reproducibility notes

- Every trial is seeded (`seed = 42 + trial`), so a rerun reproduces the committed
  CSVs byte for byte. This was verified by running a sweep twice and diffing.
- Every percentage and speedup quoted in the results section is computed by
  `script/revision/paper_numbers.py` into
  `output/evaluation/revision_30seeds/paper_numbers.csv`; rerun it after the
  ablation sweep instead of editing numbers by hand.
- `script/figures/plot_fig09_runtime_profiles.py` selects strategies by exact setting tuple. Its
  `SETTINGS` list mirrors the first five entries of `SETTINGS` in
  `evaluation_fidelity_star.py`, and `_T_SETTING_ABLATION_GRID` mirrors
  `ABLATION_GRID` in `evaluation_fidelity_t_cultivation.py`. If you change a sweep,
  change both.
- `script/figures/plot_fig12_overall_infidelity.py` imports `MAIN_SETTINGS` directly from
  `evaluation_fidelity_star.py`, so the fidelity figures always track the sweep.
- `qiskit` is a hard dependency: OpenQASM parsing and the Gridsynth `Rz`
  decomposition that sets the T-gate count per rotation. The committed T-cultivation
  data is byte-identical under qiskit 2.5.0 and 2.5.2.
