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
| Routing-aware factory assignment     | assignment   | `src/star/tmr/tmr_assignment.py`, `src/star/rus/rus_assignment/`, `src/routing_aware_matching.py` (matching cost and row-pair refinement; `set_teleport_assignment("pairwise")` selects the exhaustive pairwise refinement) |
| Movement optimization                | routing      | `src/star/rus/rus_routing/` (forward + return moves; the forward chain decomposition uses patience sorting, `set_chain_decomposition("flow")` in `two_layer_routing.py` selects the max-flow decomposition) |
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

script/               every file is described in section 3
  examples/           minimal end-to-end compile examples (start here)
  evaluation_*.py     sweeps that produce the data -> output/evaluation/<name>/
  figures/            plot_figNN_<content>.py   -> output/figures/figNN_*.pdf
  tables/             write_tableNN_<content>.py -> output/tables/tableNN_*.tex
  analysis/           numbers quoted in the text without a figure or table -> output/analysis/
  script_utils.py     CSV helpers shared by the two fidelity sweeps

cpp/                  C++ port of the runtime kernels and its timing harness (figure 14)

test/                 pytest suite

output/               every file is described in section 3
  evaluation/<name>/  data written by script/evaluation_<name>*.py
  analysis/           paper_numbers.csv
  figures/            paper figures, PDF, named after their script; data_points/ holds the plotted values
  tables/             paper tables, LaTeX, named after their script
  examples/           output of the example scripts (not tracked)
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
| `consider_skip_rus`        | resource rematerialization: `2` defers a teleportation round and prepares again when the round would delay the waiting qubits by more than deferring delays the qubits it serves (`REMATERIALIZATION_RULE = "delay"`, weight `REMATERIALIZATION_DELAY_WEIGHT = 0.5` in `src/star/config.py`; `"threshold"` is the earlier rule of the timeline figures); `0` disables it |
| `decompose_move`           | split one transfer into independently scheduled AOD legs               |
| `parallel_execution`       | asynchronous per-factory execution instead of synchronous round boundaries; every AOD may serve a preparation (`n_aods_se` defaults to `n_aods`) |

A T-cultivation strategy is `(trivial_return, decompose_move, redistribute_stage1_success)`,
where the last flag enables check-stage factory redistribution; an optional
execution mode adds `"rematerialize"` (resource rematerialization) or
`"static_schedule"` (static baseline).

Every cultivation configuration, the static baseline included, runs in strict
synchronous rounds (`prepare_after_decision=True`, the default of
`t_cultivation_execution` in `src/t_cultivation/t_cultivation.py`): at any time
the factories are either cultivating or delivering completed states. When a round
ends the scheduler first decides what to do with the completed states. If they are
teleported, the next round starts after the teleportation round has finished; if
rematerialization holds them, it starts at once. A round always starts on every
factory that does not hold a completed state. `prepare_after_decision=False`
(also accepted as a compile-config key) restores the behaviour before 2026-11-23,
in which failed factories could restart while other states were being teleported.
Rematerialization decides whether to hold with the delay rule of STAR (above),
with the cultivation round in place of the preparation round and weight 1.0
instead of 0.5: `REMATERIALIZATION_RULE = "delay"`,
`REMATERIALIZATION_DELAY_WEIGHT = 1.0` in `src/t_cultivation/config.py`
(`hold_ready_states` in `src/t_cultivation/util.py`). `"threshold"` is the rule
used before 2026-11-23 (hold when the round leaves qubits unserved and its round
trip outlasts a cultivation round); on distinct rotation angles it held too often.
The cultivation data of figures 8, 9, 12, 13 and 14 and table VI were regenerated
with the strict rounds and the delay rule on 2026-11-23. Two further scheduler changes of that date do
not change the uniform-TFIM results: ready single-qubit Clifford gates of the same
kind share one gate slot, and when the rotation angles of a layer differ (so the
T gates of different qubits are not aligned) the dynamic configurations decide
once per cultivation round instead of whenever a T gate becomes ready.

`MAIN_SETTINGS` in
[`script/evaluation_fidelity_star.py`](script/evaluation_fidelity_star.py),
`("col_based", False, False, 2, True, False)`, is the full FT-Weave configuration:
the orange bar of figure 8, used for figure 9 and every fidelity comparison
(figure 12). Its T-cultivation counterpart is the last `ABLATION_GRID` entry of
[`script/evaluation_fidelity_t_cultivation.py`](script/evaluation_fidelity_t_cultivation.py),
`("col_based", False, True, True, "rematerialize")`: optimized return with
decomposition, check-stage redistribution and resource rematerialization.
The cumulative strategies of figure 8 (static baseline, FT-Weave basic, + routing-aware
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
uv run script/evaluation_fidelity_parallel.py
```

### Run the compilation-strategy ablation

```bash
uv run script/evaluation_ablation.py
```

Runs the figure 8 workload (one Trotter step, d = 9) for every combination of the
compile flags on both layouts, 1, 2, 3 and 5 AODs and 30 trials, and writes one row
per trial to `output/evaluation/ablation/raw_per_trial_qec_cycles.csv`.
Figures 8 and 13 and table VI read it, and the lookahead and nonuniform sweeps
(`evaluation_lookahead.py`, `evaluation_nonuniform.py`) reuse its compile setup. Its full-configuration rows are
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
  transversal S on the lane patch: a bare gate, no resource state, followed by
  an SE round of its own, so a correction costs one more QEC cycle
  (`theoretical_bound` charges the same cycle, once per teleported T layer in
  which at least one rotation needs it).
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
`output/figures/` (the plotted values of figure 10 to `output/figures/data_points/`). The reported
time is the average T production time: a factory's last delivery divided by
its number of deliveries, averaged over the factories.

---

## 3. Reproducing the paper

**FT-Weave: Real-Time Compilation Framework for Fault Tolerant Quantum
Architectures.**

> **TODO — citation.** The manuscript version in hand carries no author list
> (anonymized for review). Fill in the authors, venue, and BibTeX entry before
> release. Preprint: <https://arxiv.org/pdf/2509.18294>

> **Correction of 2026-12-02 (STAR preparation success probability).** For
> d = 9 and d = 13, `calculate_success_rate` (`src/star/simulation.py`, mirrored
> in `cpp/kernels.hpp`) evaluated the ideal factor sin^{2k} + cos^{2k} at the
> physical angle instead of half of it, although the angle is in the convention
> Rz(phi) = exp(-i phi Z / 2) of `logical_from_physical`. The factor is now
> sin^{2k}(phi/2) + cos^{2k}(phi/2), which gives 0.13-0.71 instead of 0.10-0.51
> for the evaluated angles at d = 9 (`test/test_success_rate.py`). All STAR
> results at d = 9 and 13 were regenerated (ablation, fidelity, nonuniform,
> lookahead, runtime traces and benchmark, control latency); cultivation and
> distillation results are unaffected. STAR at d = 13 is now shown in figure 12.

### Figure and table map

| Figure | Script (`script/figures/`) | Output (`output/figures/`) | Data it reads |
| ------ | -------------------------- | -------------------------- | ------------- |
| 3  | `plot_fig03_execution_abstraction.py` | `fig03_execution_abstraction.pdf` | none (compiles its own example) |
| 5  | `plot_fig05_06_compilation_strategies.py` | `fig05_compilation_strategies_no_text.pdf` | none |
| 6  | *(same script)* | `fig06_compilation_strategies_movement_schedules/` | none |
| 7  | `plot_fig07_synchronous_vs_asynchronous.py` | `fig07_synchronous_vs_asynchronous_no_text.pdf` | none |
| 8  | `plot_fig08_split_microarchitecture.py` | `fig08_split_microarchitecture_d9.pdf` | `evaluation/ablation/` |
| 9  | `plot_fig09_runtime_profiles.py` | `fig09_runtime_profiles_d9.pdf` | `evaluation/fidelity/` |
| 10 | `plot_fig10_t_factory.py` | `fig10_t_factory_d9.pdf` | `evaluation/distillation/` |
| 11 | `plot_fig11_distillation_timeline.py` | `fig11_distillation_timeline_d9.pdf` | none (compiles its own example) |
| 12 | `plot_fig12_overall_infidelity.py` | `fig12_overall_infidelity.pdf` | `evaluation/fidelity/` |
| 13 | `plot_fig13_nonuniform_hamiltonian.py` | `fig13_nonuniform_hamiltonian_d9.pdf` | `evaluation/nonuniform/` |
| 14 | `plot_fig14_compiler_runtime.py` | `fig14_compiler_runtime.pdf` | `evaluation/runtime/decision_runtime_summary.csv` |

| Table | Script (`script/tables/`) | Output (`output/tables/`) | Data it reads |
| ----- | ------------------------- | ------------------------- | ------------- |
| VI   | `write_table06_ablation.py` | `table06_ablation.tex` | `analysis/paper_numbers.csv` |
| VII  | `write_table07_lookahead.py` | `table07_lookahead.tex` | `evaluation/lookahead/summary.csv` |
| VIII | `write_table08_control_latency.py` | `table08_control_latency.tex` | `evaluation/control_latency/summary.csv` |

Figures 1, 2, and 4 are hand-drawn conceptual diagrams with no generating script.
Tables I–V are written by hand. Every table script takes `--out <path>` to write
somewhere else, for example straight into the paper's `table/` folder.

Only figures that appear in the paper are written, each as a single PDF in the
version the paper uses: the timeline figures 5 and 7 without in-box labels
(`_no_text`), figure 3 with them. Figures 3 and 6 are then assembled in
PowerPoint in the paper repository (`eftqc_arch.pptx`,
`optimized_vs_unoptimized_exec_diagram.pptx`); figure 6 uses the six
movement-schedule panels, the rounds highlighted in figure 5.

### Every script

`script/` (data; each writes to `output/evaluation/<name>/`):

| Script | What it runs | Used by |
| ------ | ------------ | ------- |
| `evaluation_fidelity_star.py` | STAR sweep: strategies × AODs × d = 7, 9, 13 × 16–100 qubits, 30 trials; execution profile and fidelity; also the unencoded physical baseline | figures 9, 12 |
| `evaluation_fidelity_t_cultivation.py` | the same sweep for T-state cultivation; it runs in one process (about 55 minutes). `--placement P --setting-index I --output-dir D` runs one part (placement `col_based` or `seperate_region_row`, setting 0, 1, 2 for d = 7, 9, 13), so the six parts can run in parallel; concatenating their CSVs in the order placement, setting (one header) gives the rows of a single run | figures 9, 12 |
| `evaluation_fidelity_parallel.py` | the two sweeps above split over CPU cores; same CSVs, much faster | figures 9, 12 |
| `evaluation_ablation.py` | one Trotter step at d = 9 for every combination of the compile flags on both layouts, 1/2/3/5 AODs, 30 trials | figures 8, 13, table VI, `analysis/paper_numbers.py` |
| `evaluation_nonuniform.py` | the figure 8(a) STAR strategies on a random-coefficient TFIM (distinct rotation angles, each drawn uniformly from 0.5e-4 to 3e-3 by default: `--angle-range LO HI`; `--disorder W` selects relative coefficient disorder instead), both layouts, one and three AODs (figure 13 plots three); `--arch t_cultivation` runs the figure 8(b) cultivation strategies on the same Hamiltonian, one fresh process per compile because a gridsynth decomposition depends on the ones computed before it in the same process | figure 13 |
| `evaluation_lookahead.py` | lookahead angles off/on in the full STAR configuration for five preparation success models and two movement models (`--summary-only` reuses the per-trial CSV) | table VII |
| `evaluation_distillation_star.py` | 15-to-1 five-patch factories: compilation strategies for 1–8 factories | figure 10(a) |
| `evaluation_distillation_footprint.py` | 15-to-1 factory architectures on a fixed footprint, with the theoretical bound | figure 10(b) |
| `evaluation_runtime_record_traces.py` | runs the Python compiler in the full configuration (synchronous, 16–512 qubits, STAR and cultivation) and records the input and output of every runtime kernel call; `--policies async --arch star --sizes 4x4 6x6 8x8 10x10 --out-dir output/evaluation/runtime/async/traces` records the asynchronous policy for table VIII; `--teleport-assignment pairwise` and `--chain-decomposition flow` record the run with the exhaustive pairwise refinement or the max-flow chain decomposition instead of the defaults (row-pair refinement, patience sorting), and `FTWEAVE_CHAINS=flow cpp/ftweave_bench ...` replays such traces | figure 14, table VIII |
| `evaluation_runtime_summary.py` | aggregates the per-call timings of `cpp/ftweave_bench` per controller decision and subroutine (`--dir output/evaluation/runtime/async` for the asynchronous traces) | figure 14, table VIII |
| `evaluation_control_latency.py` | STAR at 100 qubits, five AODs by default (`--n-aods N --out-dir ...` for another count; the paper also quotes four AODs, written to `control_latency/aods4/`; the asynchronous policy may prepare on every AOD, `n_aods_se = n_aods`), synchronous and asynchronous, the 30 trials of the ablation sweep: runs every trial once with an instantaneous control loop and replays its recorded execution (`src/star/control_latency_replay.py`) in which an outcome-dependent instruction starts no earlier than the measured operation it depends on plus one round trip, the forward-teleportation decision latency is added before every forward move and the preparation-dispatch latency before every rotation (both measured and projected by the factor 4.5 of figure 14), the three angle-independent syndrome-extraction rounds that open a preparation are not delayed, and under the asynchronous policy an AOD spends one round trip to request its next move (worst case), keeping the recorded decisions; counts the control events; evaluates round trips from 10 us to 8 ms and writes the round trip at which the two policies take the same time to `crossover.txt` (`None` when the asynchronous policy stays faster). `--simulate` reruns the simulation with the delays instead, so that the decisions react to them (run after the runtime benchmark) | table VIII |
| `script_utils.py` | CSV reset/append helpers imported by the two fidelity sweeps | — |

`script/figures/`, `script/tables/`: one file per figure or table, listed in the
map above and described below.

`script/analysis/`:

| Script | What it computes | Used by |
| ------ | ---------------- | ------- |
| `paper_numbers.py` | every reduction, speedup and 95% bootstrap interval quoted in the text, from the ablation sweep and (groups `nonuniform_*`) the nonuniform sweep -> `output/analysis/paper_numbers.csv` | the numbers in the abstract, introduction, results and conclusion; table VI |

`script/examples/`: `compile_star_circuit.py` and `compile_t_cultivation_circuit.py`
compile the two OpenQASM examples (`minimal_clifford_rz.qasm`,
`minimal_clifford_t.qasm`); `README.md` walks through them.

`cpp/`: `kernels.hpp` (the runtime kernels, a port of `src` that returns the same
outputs; every kernel takes a workspace that keeps its buffers between calls, the
success rates are tabulated, and no hash-based container is used),
`lsap.hpp` (rectangular linear assignment; `Lsap::fast` starts the same algorithm
from a greedy matching and returns a matching of the same cost that may differ
from SciPy's among equal-cost optima), `bench.cpp` (replays recorded traces,
times each call; kernels that solve an assignment problem are timed with the fast
solver and checked twice, untimed: with the reference solver the output must
equal the Python one, and both solvers must reach the same cost), `prof.hpp`
(section timers, compiled in only by `make ftweave_profile`, which replays the
traces and prints the time each kernel spends in each of its sub-operations),
`Makefile`.

### Every output

`output/evaluation/`:

| File | Written by | Content |
| ---- | ---------- | ------- |
| `fidelity/raw_fidelity_results.csv` | `evaluation_fidelity_star.py` | unencoded physical execution: fidelity and duration per size |
| `fidelity/star_fidelity_results.csv` | fidelity sweep (STAR) | per trial: logical fidelity and its breakdown by error source |
| `fidelity/star_full_trotter_profiling_results.csv` | fidelity sweep (STAR) | per trial and rotation layer: execution time split into preparation, forward/return movement, teleportation |
| `fidelity/t_cultivation_fidelity_results.csv` | fidelity sweep (cultivation) | as above for cultivation |
| `fidelity/t_cultivation_fidelity_profiling_results.csv` | fidelity sweep (cultivation) | as above for cultivation |
| `ablation/raw_per_trial_qec_cycles.csv` | `evaluation_ablation.py` | one row per (architecture, configuration, size, AODs, trial): execution time and its components |
| `nonuniform/raw_per_trial_qec_cycles.csv` | `evaluation_nonuniform.py` | the same columns for the random-coefficient TFIM, plus the angle range (or the disorder width) and the coefficient seed |
| `nonuniform/t_cultivation_raw_per_trial_qec_cycles.csv` | `evaluation_nonuniform.py --arch t_cultivation` | the same for the cultivation strategies |
| `lookahead/raw_per_trial.csv` | `evaluation_lookahead.py` | per trial: execution time and preparation attempts with lookahead off/on |
| `lookahead/summary.csv` | `evaluation_lookahead.py` | reduction from lookahead angles with bootstrap 95% intervals |
| `distillation/star_15_to_1_raw.csv` | `evaluation_distillation_star.py` | per trial: production time and its components per strategy and factory count |
| `distillation/footprint_raw.csv` | `evaluation_distillation_footprint.py` | per trial: production time per footprint and architecture |
| `distillation/footprint_summary.csv` | `evaluation_distillation_footprint.py` | means, 95% intervals and the theoretical bound |
| `runtime/decision_runtime_summary.csv` | `evaluation_runtime_summary.py` | C++ latency per controller decision and subroutine (mean, std, median, p99, max), synchronous policy and cultivation |
| `runtime/async/decision_runtime_summary.csv` | `evaluation_runtime_summary.py --dir …/async` | the same for the asynchronous policy, 16–100 qubits (input of table VIII) |
| `runtime/kernel_profile.csv` | `cpp/ftweave_profile traces/*.trace` | per size and kernel: mean time per call of every sub-operation (cost-matrix fill, solver start and search, refinement sweeps, …) and its share of the kernel |
| `runtime/traces/`, `runtime/async/traces/` *(not tracked, ~450 MB)* | `evaluation_runtime_record_traces.py` | recorded kernel inputs and outputs |
| `runtime/per_call_timing.csv`, `runtime/async/per_call_timing.csv` *(not tracked)* | `cpp/ftweave_bench` | one row per kernel call: C++ time, Python time, output match |
| `control_latency/raw_per_trial_qec_cycles.csv` | `evaluation_control_latency.py` | per trial: execution time, number of control events and of solved teleportation rounds |
| `control_latency/summary.csv` | `evaluation_control_latency.py` | means, communication and solve time, increase over zero latency with its standard error (`aods4/` holds the same files for four AODs) |
| `cultivation_rates_0.30_0.66/` | copied on 2026-11-23 | superseded cultivation results, kept for reference: until that date the code used a check-stage success probability of 0.30 and an escape-stage success probability of 0.66 instead of the 0.25 and 0.90 stated in the paper (`STAGE_1_SUCCESS_RATE`, `STAGE_2_SUCCESS_RATE_BY_FIDELITY` in `src/t_cultivation/config.py`). Holds the old `ablation_raw_per_trial_qec_cycles.csv`, `t_cultivation_fidelity_results.csv`, `t_cultivation_fidelity_profiling_results.csv`, `paper_numbers.csv`, `table06_ablation.tex`, figures 8, 9, 12 and 14 (with its data points), and the runtime benchmark of the old cultivation traces (`runtime_decision_runtime_summary.csv`, `runtime_kernel_profile.csv`; `runtime_per_call_timing.csv` and `runtime_traces/` are not tracked). The current `runtime/` data were timed again in one session on 2026-11-23, STAR and cultivation together, with the core check of `ftweave_bench`. The STAR rows are identical to the current data. No script reads this folder. |

`output/analysis/paper_numbers.csv`: written by `script/analysis/paper_numbers.py`.

`output/figures/`: one PDF per figure (see the map), plus

| File | Written by | Content |
| ---- | ---------- | ------- |
| `fig06_compilation_strategies_movement_schedules/{baseline,optimized}/round1_{move,return}.pdf`, `…/optimized_with_rematerialization/round5_{move,return}.pdf` | `plot_fig05_06_compilation_strategies.py` | the six movement-schedule panels of figure 6 |
| `data_points/fig08_split_data_points.csv` | `plot_fig08_split_microarchitecture.py` | the means and standard deviations plotted in figure 8 |
| `data_points/fig10a_compilation_strategies_data_points.csv`, `data_points/fig10b_factory_architectures_data_points.csv` | `plot_fig10_t_factory.py` | the values plotted in figure 10 |
| `data_points/fig13_nonuniform_data_points.csv` | `plot_fig13_nonuniform_hamiltonian.py` | the values plotted in figure 13 |
| `data_points/fig14_compiler_runtime_data_points.csv` | `plot_fig14_compiler_runtime.py` | the values plotted in figure 14 (projected latency per decision and subroutine) |

`output/tables/`: `table06_ablation.tex`, `table07_lookahead.tex`,
`table08_control_latency.tex` (see the map).

### Full reproduction

```bash
uv sync
# 1. Data (30 trials per configuration by default)
uv run script/evaluation_fidelity_parallel.py      # or the two evaluation_fidelity_*.py, one after the other
uv run script/evaluation_ablation.py
uv run script/evaluation_nonuniform.py
uv run script/evaluation_nonuniform.py --arch t_cultivation
uv run script/evaluation_lookahead.py
uv run script/evaluation_distillation_star.py --n-aods 1 --attempts 4
uv run script/evaluation_distillation_footprint.py --n-aods 1 --executions sync --footprints 20 25 30 32
# 1b. Runtime benchmark (figure 14 and table VIII). ftweave_bench times every kernel on
#     one class of cores: on macOS it requests the super cores, checks the core number
#     around every timed block and repeats a block that touched a performance core
#     (macOS cannot pin a thread on Apple silicon); on Linux pass --cpu N to pin it.
#     It prints the measured clock rate of the core after every trace, and --min-ghz
#     stops the run if the clock is below the given value (4.61 GHz nominal on the
#     M5 Pro super cores). Run it on an idle machine.
uv run script/evaluation_runtime_record_traces.py
uv run script/evaluation_runtime_record_traces.py --arch star --policies async --sizes 4x4 6x6 8x8 10x10 --out-dir output/evaluation/runtime/async/traces
make -C cpp
cd output/evaluation/runtime && ../../../cpp/ftweave_bench --min-ghz 4.2 traces/*.trace > per_call_timing.csv && ../../../cpp/ftweave_bench --min-ghz 4.2 async/traces/*.trace > async/per_call_timing.csv && cd ../../..
uv run script/evaluation_runtime_summary.py
uv run script/evaluation_runtime_summary.py --dir output/evaluation/runtime/async
uv run script/evaluation_control_latency.py
# 2. Numbers quoted in the text
uv run script/analysis/paper_numbers.py
# 3. Figures
uv run script/figures/plot_fig03_execution_abstraction.py
uv run script/figures/plot_fig05_06_compilation_strategies.py
uv run script/figures/plot_fig07_synchronous_vs_asynchronous.py
uv run script/figures/plot_fig08_split_microarchitecture.py
uv run script/figures/plot_fig09_runtime_profiles.py
uv run script/figures/plot_fig10_t_factory.py
uv run script/figures/plot_fig11_distillation_timeline.py
uv run script/figures/plot_fig12_overall_infidelity.py
uv run script/figures/plot_fig13_nonuniform_hamiltonian.py
uv run script/figures/plot_fig14_compiler_runtime.py
# 4. Tables
uv run script/tables/write_table06_ablation.py
uv run script/tables/write_table07_lookahead.py
uv run script/tables/write_table08_control_latency.py
```

The sweeps take from under a minute to about half an hour each on a laptop; the
figure and table scripts take seconds to a couple of minutes.


### What each figure and table script does

**Figure 3** — `plot_fig03_execution_abstraction.py`. The execution
abstraction shared by both architectures, at minimal scale (one logical qubit, two
factories): TMR preparation then RUS teleportation for STAR on top, check stage then
escape stage then teleportation for T-cultivation below.

**Figures 5 and 6** — `plot_fig05_06_compilation_strategies.py`.
Identical-angle `Rz` gates on 25 logical qubits with 25 factories and **one AOD**,
compiled three ways: the unoptimized baseline, the coordinated assignment and
movement optimizations of §IV, and the same plus resource rematerialization (pinned
to the earlier threshold rule the figure was drawn with). Writes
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
The illustration is one seed (65) at d = 7 and is pinned to the settings it was
drawn with, which differ from the evaluation: a fixed preparation success
probability of 0.8 (`--tmr-success-rate`; the evaluation model gives about 0.47
here), the distance-only teleportation matching, and the earlier threshold rule of
resource rematerialization (`--rematerialization-rule`). With these the synchronous
panel ends at cycle 53 and the asynchronous one at 57.5.
`--pending-demand-weight 2.0` additionally restores the double factory share of
qubits with a pending teleportation outcome that the figure used before
November 2026 (asynchronous panel ends at 59.5).

**Figure 8** — `plot_fig08_split_microarchitecture.py`. Reads
`output/evaluation/ablation/raw_per_trial_qec_cycles.csv` (d = 9, 30
seeds). Top row: cumulative compilation strategies with three AODs (`BAR_AOD`);
where the separate-region bar is the shorter of a pair it is drawn in front.
Bottom row:
execution time on the interleaved layout against qubit count for 1, 2, 3 and 5
AODs, for FT-Weave basic (stage compilation) and for the full strategy, for STAR
and for cultivation. "FT-Weave basic" is the legend label of stage compilation
in figures 8, 10(a), 11 and 13.

**Figure 9** — `plot_fig09_runtime_profiles.py`. Reads
`star_full_trotter_profiling_results.csv` and
`t_cultivation_fidelity_profiling_results.csv` at d = 9 and decomposes
end-to-end execution time into preparation and movement components, for the full
configuration with one and five AODs. The cultivation panel stacks the `exclusive_*_time`
columns: every instant of a rotation layer is counted once, for the first activity
in progress in the order check stage, escape stage, forward move, return move,
CNOT, Clifford gate (`exclusive_operation_times` in `src/util.py`), so the stack
sums to the execution time of figure 8(b).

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

**Figure 13** — `plot_fig13_nonuniform_hamiltonian.py`. The strategies of
figure 8 with three AODs on a TFIM with random couplings and fields, every
rotation angle uniform in 0.5e-4 to 3e-3 (from
`evaluation_nonuniform.py`), where every rotation angle is distinct: (a) STAR,
where prepared states are then not interchangeable, and (b) T-state cultivation,
where every qubit has its own Clifford+T sequence and the T gates of different
qubits are not aligned. The uniform TFIM is figure 8 and is not repeated. The
reductions quoted for it are the `nonuniform_*` groups of `paper_numbers.csv`.

**Figure 14** — `plot_fig14_compiler_runtime.py`. Latency of the C++ real-time
compiler per controller decision, 16–512 logical qubits: one bar per decision
(preparation dispatch, teleportation forward, teleportation return, check-stage
redistribution), stacked by subroutine, with a tick at the slowest decision. The
two teleportation decisions are the average of STAR and cultivation; AOD
scheduling is counted in the routing step it follows; the state update after the
teleportation outcomes is not shown. Bars
are projected to an Arm Cortex-A78AE at 2.2 GHz (factor `PROJECTION = 4.5` in the script), and
two lines mark the QEC cycle of neutral atoms (1 ms) and superconducting qubits
(1 µs).

**Table VI** — `write_table06_ablation.py`. Single-technique ablation at d = 9:
reduction in execution time per technique with bootstrap 95% intervals, both
layouts, one, three and five AODs, STAR and cultivation. The routing-aware teleportation
assignment appears as two rows, the quadratic matching cost and the refinement.

**Table VII** — `write_table07_lookahead.py`. Reduction in execution time from
speculative lookahead angles under five preparation success models and two
movement models, with five AODs (one-column table; the sweep also holds one AOD).

**Table VIII** — `write_table08_control_latency.py`. Mean execution time of the
synchronous and the asynchronous policy at 100 logical qubits with five AODs
for a range of round-trip communication times (none, decision latency only,
10 us, 100 us, 0.5, 1 and 3 ms), and the reduction by asynchronous execution, when
the recorded execution of each of the 30 trials is replayed with the delays
(decisions kept as recorded). This is table VIII of the manuscript.

### Reproducibility notes

- Every trial is seeded (`seed = 42 + trial`), so a rerun reproduces the committed
  CSVs byte for byte. This was verified by running a sweep twice and diffing.
- Every percentage and speedup quoted in the results section is computed by
  `script/analysis/paper_numbers.py` into
  `output/analysis/paper_numbers.csv`; rerun it after the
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
