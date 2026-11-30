"""Record the inputs/outputs of every FT-Weave runtime kernel on real workloads.

The STAR and T-cultivation controllers are run unmodified on the figure-8
workload (one second-order Trotter step of the 2D TFIM, d = 9, one factory per
logical qubit). Each runtime kernel is wrapped so that, per call, we dump

  * the exact input the kernel saw,
  * the output the Python implementation produced, and
  * the Python wall time of the call,

to a plain-text trace. ``cpp/ftweave_bench`` replays these traces through the
C++ port, checks its output against the recorded one, and times it.

Kernels (paper reference):

  angle_collection     Algorithm 3   get_angles_for_preparation
  angle_assignment     Algorithm 4   assign_factories_for_batch (Prepare)
  teleport_assignment  Algorithm 4   assign_teleportation_with_sharing (Teleport):
                                     quadratic-penalty matching per angle class
                                     followed by the routing-aware refinement
  forward_routing      Algorithm 5   two_layer_routing
  rematerialization    Algorithm 7   check_teleportation_worthiness
  return_routing       Algorithm 6   solve_return_move
  return_selection     --            forward_move_cost in rus_post_teleportation
                                     (T-cultivation "keep" return: rebatched
                                     vs. replayed forward batches)
  movement_scheduling  --            execute_movement (AOD assignment of batches)
  release              line 25       release_useless_factories
  reassign             step (7)      reassign_factories (synchronous only)

T-cultivation reuses forward_routing, return_routing and movement_scheduling and
adds three kernels of its own:

  cult_redistribution  Sec. IV.C     redistribute_stage1_successes (check-stage
                                     patch redistribution)
  cult_teleport_assignment  Alg. 4   assign_teleportation (criticality-weighted
                                     qubit-factory matching)
  cult_rematerialization    Alg. 7   hold_ready_states (hold the ready T states
                                     for another cultivation round)

Every call also carries a *decision id*: all kernels that run between two
controller<->hardware interactions share one id, so per-decision latency is the
sum over a decision id.

Run from the repository root::

    uv run script/evaluation_runtime_record_traces.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import src.star.analog_rotation_execution as sync_mod
import src.star.analog_rotation_execution_parallel as async_mod
import src.star.rus.rus_post_teleportation as post_mod
import src.star.rus.rus_teleportaion as tele_mod
import src.star.tmr.tmr_scheduling as sched_mod
import src.t_cultivation.rus.rus_teleportaion as t_tele_mod
import src.t_cultivation.t_cultivation as t_mod
import src.t_cultivation.util as t_util_mod
from src.ds import get_microarchitecture
from src.error_model import PhysicalErrorModel
from src.star import config as star_cfg
from src.star.tfim_star import generate_one_layer_2d_tfim_circuit_star
from src.t_cultivation import config as t_cfg
from src.t_cultivation.tfim_t import generate_one_layer_2d_tfim_circuit_t_cultivation

OUT_DIR = "output/evaluation/runtime/traces"
CODE_DISTANCE = 9
# Lattices as (rows, columns): the four sizes of the paper (16 to 100 logical
# qubits) and larger ones up to 512 to show the scaling.
SIZES = ["4x4", "6x6", "8x8", "10x10", "12x12", "16x16", "20x20", "16x32"]
N_AODS = [1, 5]
# (placement, prepare_lookahead_angles, trivial_return, consider_skip_rus,
#  decompose_move, parallel_execution) -- same tuples as SETTINGS in
# script/evaluation_fidelity_star.py.
POLICIES = {
    # Full FT-Weave configuration of the paper (MAIN_SETTINGS): interleaved
    # layout, optimized return with relay decomposition, rematerialization,
    # synchronous execution. This is the configuration of the runtime table.
    "sync": ("col_based", False, False, 2, True, False),
    # The same under the asynchronous policy (no relay decomposition). Only
    # recorded on request (--policies sync async); its forward-teleportation
    # latency feeds script/evaluation_control_latency.py.
    "async": ("col_based", False, False, 2, False, True),
}
# T-cultivation: best strategy of script/evaluation_fidelity_t_cultivation.py
# (MAIN_COMPILE_SETTING on the col_based microarchitecture, d = 9 setting).
T_PLACEMENT = "col_based"
T_TRIVIAL_RETURN, T_DECOMPOSE_MOVE, T_REDISTRIBUTE = False, True, True
T_REMATERIALIZE = True  # full configuration of figure 8(b)
T_FIDELITY_TARGET, T_FACTORY_PHYSICAL_SIZE = 1e-8, 2
T_LOGICAL_SE_INTERVAL = 10
T_EPSILON = 1e-4


class Recorder:
    def __init__(self):
        self.f = None
        self.decision = 0
        self.decision_kind = "none"
        self.is_async = False
        self.locs = None  # logic_qubit_locations of the current layer

    # -- low-level writers ---------------------------------------------------
    def w(self, *tokens):
        self.f.write(" ".join(_tok(t) for t in tokens))
        self.f.write("\n")

    def begin(self, kernel):
        self.w("CALL", kernel, self.decision, self.decision_kind)

    def end(self, py_ns):
        self.w("END", py_ns)

    def new_decision(self, kind):
        self.decision += 1
        self.decision_kind = kind

    def pool(self, factory_pool):
        self.w("F", len(factory_pool.factories))
        for fa in factory_pool.factories:
            self.w(
                fa.id,
                fa.state.value,
                -1 if fa.tmr_state is None else int(fa.tmr_state),
                0 if fa.angle is None else 1,
                0.0 if fa.angle is None else fa.angle,
                -1 if fa.qubit is None else fa.qubit,
                fa.location[0],
                fa.location[1],
            )

    def trackers(self, qubit_trackers, locs):
        self.w("T", len(qubit_trackers))
        for q, tr in qubit_trackers.items():
            row = [q, int(tr.waiting_for_rus), tr.target_angle, locs[q][0], locs[q][1]]
            row.append(len(tr.factories))
            for fid, ang in tr.factories:
                row += [fid, ang]
            self.w(*row)

    def batches(self, routing_batches):
        self.w("B", len(routing_batches))
        for batch in routing_batches:
            row = [len(batch)]
            for item in batch:
                row += list(item)
            self.w(*row)

    def pool_state(self, factory_pool):
        self.w("S", len(factory_pool.factories))
        for fa in factory_pool.factories:
            self.w(fa.state.value, -1 if fa.qubit is None else fa.qubit)


def _tok(t):
    if isinstance(t, (float, np.floating)):
        return repr(float(t))
    if isinstance(t, (bool, np.bool_)):
        return str(int(t))
    return str(t)


REC = Recorder()
# Matching method of the teleportation assignment (src/routing_aware_matching.py).
_METHOD_FLAG = {"distance": 0, "quadratic": 1, "refined": 2, "pairwise": 3}


def _timed(fn, *args, **kwargs):
    t0 = time.perf_counter_ns()
    out = fn(*args, **kwargs)
    return out, time.perf_counter_ns() - t0


# -- kernel wrappers -----------------------------------------------------------
_orig_collect = sched_mod.get_angles_for_preparation


def collect(qubit_trackers, n_available_factories, code_distance, *,
            prepare_lookahead_angles=True, allocation_level_range=None):
    REC.begin("angle_collection")
    alloc = allocation_level_range
    if alloc is None:
        alloc = range(0, 2) if prepare_lookahead_angles else range(0, 1)
    REC.w(n_available_factories, code_distance, int(prepare_lookahead_angles),
          alloc.start, alloc.stop, len(qubit_trackers))
    for q, tr in qubit_trackers.items():
        REC.w(q, int(tr.waiting_for_rus), tr.target_angle)
    out, ns = _timed(
        _orig_collect, qubit_trackers, n_available_factories, code_distance,
        prepare_lookahead_angles=prepare_lookahead_angles,
        allocation_level_range=allocation_level_range,
    )
    REC.w("OUT", len(out))
    for q, levels in out.items():
        row = [q, len(levels)]
        for level, cnt in levels.items():
            row += [level, cnt]
        REC.w(*row)
    REC.end(ns)
    return out


_orig_assign = sched_mod.assign_factories_for_batch


def assign(factory_pool, factories, qubit_trackers, logic_qubit_locations,
           batch_angles, code_distance, column=False, method="matching"):
    assert method == "matching"
    REC.begin("angle_assignment")
    REC.w(code_distance, len(factories), len(batch_angles))
    for fa in factories:
        REC.w(fa.id, fa.location[0], fa.location[1])
    for q, demands in batch_angles.items():
        row = [q, qubit_trackers[q].target_angle, *logic_qubit_locations[q], len(demands)]
        for level, cnt in demands.items():
            row += [level, cnt]
        REC.w(*row)
    out, ns = _timed(
        _orig_assign, factory_pool, factories, qubit_trackers,
        logic_qubit_locations, batch_angles, code_distance, column, method,
    )
    REC.w("OUT", len(factories))
    for fa in factories:
        REC.w(fa.id, fa.qubit, fa.angle)
    REC.end(ns)
    return out


_orig_tele = tele_mod.assign_teleportation_with_sharing


def tele(qubit_trackers, factory_pool, logic_qubit_locations, angle_factory_index,
         method="distance"):
    REC.locs = logic_qubit_locations
    REC.begin("teleport_assignment")
    REC.w(_METHOD_FLAG[method])
    REC.pool(factory_pool)
    REC.trackers(qubit_trackers, logic_qubit_locations)
    out, ns = _timed(_orig_tele, qubit_trackers, factory_pool,
                     logic_qubit_locations, angle_factory_index, method=method)
    REC.w("OUT", len(out))
    for q, fid in out:
        REC.w(q, fid)
    REC.end(ns)
    return out


_orig_fwd = tele_mod.two_layer_routing


def fwd(factory_pool, logic_qubit_locations, qubit_factory_pairs):
    REC.begin("forward_routing")
    REC.w(len(qubit_factory_pairs))
    for q, fid in qubit_factory_pairs:
        REC.w(q, *logic_qubit_locations[q], fid,
              *factory_pool.get_factory_by_id(fid).location)
    out, ns = _timed(_orig_fwd, factory_pool, logic_qubit_locations, qubit_factory_pairs)
    REC.w("OUT")
    REC.batches(out)
    REC.end(ns)
    return out


_orig_remat = tele_mod.check_teleportation_worthiness


def remat(routing_batches, n_aods, qubit_factory_pairs, n_tmr_next_run,
          total_qubits, parital_skip=False, factory_pool=None):
    REC.begin("rematerialization")
    idle = factory_pool.get_idle_factories()
    # Delay rule: its weight (negative = threshold rule) and the size of the
    # previously declined round, the only state the rule carries.
    delay_weight = (
        star_cfg.REMATERIALIZATION_DELAY_WEIGHT
        if star_cfg.REMATERIALIZATION_RULE == "delay"
        else -1.0
    )
    REC.w(n_aods, len(qubit_factory_pairs), n_tmr_next_run, total_qubits,
          int(parital_skip), star_cfg.CNOT_TIME, star_cfg.TMR_PREPARATION_TIME,
          delay_weight, getattr(factory_pool, "declined_teleport_size", 0))
    REC.batches(routing_batches)
    REC.w("I", len(idle))
    for fa in idle:
        REC.w(*fa.location)
    out, ns = _timed(
        _orig_remat, routing_batches, n_aods, qubit_factory_pairs,
        n_tmr_next_run=n_tmr_next_run, total_qubits=total_qubits,
        parital_skip=parital_skip, factory_pool=factory_pool,
    )
    REC.w("OUT")
    REC.batches(out)
    REC.end(ns)
    return out


_orig_ret = post_mod.solve_return_move


def ret(routing_batches, factory_pool, decompose_move=True, reassign=True):
    REC.begin("return_routing")
    REC.w(int(decompose_move), int(reassign))
    REC.batches(routing_batches)
    REC.w("L", len(factory_pool.factories))
    for fa in factory_pool.factories:
        REC.w(fa.id, *fa.location)
    out, ns = _timed(_orig_ret, routing_batches, factory_pool,
                     decompose_move=decompose_move, reassign=reassign)
    REC.w("OUT")
    REC.batches(out)
    REC.end(ns)
    return out


_orig_ret_cost = post_mod.forward_move_cost


def ret_cost(routing_batches, n_aods):
    """'keep' return move: AOD time of one candidate set of return batches."""
    REC.begin("return_selection")
    REC.w(n_aods)
    REC.batches(routing_batches)
    out, ns = _timed(_orig_ret_cost, routing_batches, n_aods)
    REC.w("OUT", float(out[0]), float(out[1]), out[2])
    REC.end(ns)
    return out


_orig_t_tele = t_tele_mod.assign_teleportation


def t_tele(qubits_to_teleport, qubit_locations, available_factories,
           qubit_to_node=None, longest_path_to_sink=None, critical_path_weight=0.0,
           method="distance"):
    use_critical = (critical_path_weight > 0 and longest_path_to_sink is not None
                    and qubit_to_node is not None)
    REC.begin("cult_teleport_assignment")
    REC.w(_METHOD_FLAG[method])
    REC.w(len(qubits_to_teleport), len(available_factories), int(use_critical),
          float(critical_path_weight))
    for q in qubits_to_teleport:
        lp = 1
        if use_critical:
            nid = qubit_to_node.get(q)
            if nid is not None and 0 <= nid < len(longest_path_to_sink):
                lp = longest_path_to_sink[nid]
        REC.w(q, *qubit_locations[q], lp)
    for fid, loc in available_factories.items():
        REC.w(fid, *loc)
    out, ns = _timed(
        _orig_t_tele, qubits_to_teleport, qubit_locations, available_factories,
        qubit_to_node=qubit_to_node, longest_path_to_sink=longest_path_to_sink,
        critical_path_weight=critical_path_weight, method=method,
    )
    REC.w("OUT", len(out))
    for q, fid in out:
        REC.w(q, fid)
    REC.end(ns)
    return out


_orig_redist = t_util_mod.redistribute_stage1_successes


def redist(factory_pool, factory_ids, counts, execution_log, log_time, aod_id):
    REC.new_decision("redistribute")
    REC.begin("cult_redistribution")
    REC.w(len(factory_ids))
    for fid in factory_ids:
        REC.w(fid, counts[fid], *factory_pool.get_factory_by_id(fid).location)
    # execution_log=None: the kernel is the matching, not the log formatting.
    snapshot = dict(counts)
    out, ns = _timed(_orig_redist, factory_pool, factory_ids, snapshot, None,
                     log_time, aod_id)
    out = _orig_redist(factory_pool, factory_ids, counts, execution_log, log_time, aod_id)
    REC.w("OUT", len(out))
    for donor, receiver in out:
        REC.w(donor, receiver)
    REC.end(ns)
    return out


_orig_hold = t_mod.hold_ready_states


def hold(batches, n_aods, n_pairs, n_waiting_qubits, factory_states, remaining_demand,
         cnot_time, round_time, rule="threshold", delay_weight=0.5, last_held=0):
    REC.begin("cult_rematerialization")
    # Delay rule: its weight (negative = threshold rule) and the number of
    # states held at the previous held decision.
    REC.w(n_aods, n_pairs, n_waiting_qubits, remaining_demand, float(cnot_time),
          float(round_time), float(delay_weight) if rule == "delay" else -1.0,
          int(last_held))
    REC.batches(batches)
    REC.w("S", len(factory_states), *factory_states)
    out, ns = _timed(_orig_hold, batches, n_aods, n_pairs, n_waiting_qubits,
                     factory_states, remaining_demand, cnot_time, round_time,
                     rule=rule, delay_weight=delay_weight, last_held=last_held)
    REC.w("OUT", int(out))
    REC.end(ns)
    return out


def make_exec_movement(orig):
    def exec_movement(routing_batches, execution_log, circuit_moment,
                      aod_earliest_available_time, move_type="move"):
        REC.begin("movement_scheduling")
        REC.w(int(move_type == "return_move"), float(circuit_moment),
              len(aod_earliest_available_time),
              *[float(t) for t in aod_earliest_available_time])
        REC.batches(routing_batches)
        out, ns = _timed(orig, routing_batches, execution_log, circuit_moment,
                         aod_earliest_available_time, move_type)
        REC.w("OUT", float(out), *[float(t) for t in aod_earliest_available_time])
        REC.end(ns)
        return out
    return exec_movement


def make_release(orig):
    def release(factory_pool, qubit_trackers):
        REC.new_decision("update")
        REC.begin("release")
        REC.pool(factory_pool)
        REC.trackers(qubit_trackers, REC.locs)
        out, ns = _timed(orig, factory_pool, qubit_trackers)
        REC.w("OUT")
        REC.pool_state(factory_pool)
        REC.end(ns)
        return out
    return release


def make_reassign(orig):
    def reassign(factory_pool, qubit_trackers, logic_qubit_locations):
        REC.begin("reassign")
        REC.w(star_cfg.SE_TIME * (star_cfg.TMR_P + star_cfg.TMR_Q) - star_cfg.CNOT_TIME)
        REC.pool(factory_pool)
        REC.trackers(qubit_trackers, logic_qubit_locations)
        out, ns = _timed(orig, factory_pool, qubit_trackers, logic_qubit_locations)
        REC.w("OUT")
        REC.pool_state(factory_pool)
        REC.end(ns)
        return out
    return reassign


# -- decision-boundary wrappers (no recording of their own) ------------------
def make_boundary(orig, kind):
    def wrapped(*args, **kwargs):
        REC.new_decision(kind)
        return orig(*args, **kwargs)
    return wrapped


def install():
    sched_mod.get_angles_for_preparation = collect
    sched_mod.assign_factories_for_batch = assign
    tele_mod.assign_teleportation_with_sharing = tele
    tele_mod.two_layer_routing = fwd
    tele_mod.check_teleportation_worthiness = remat
    post_mod.solve_return_move = ret
    post_mod.forward_move_cost = ret_cost
    for mod in (sync_mod, async_mod):
        mod.execute_movement = make_exec_movement(mod.execute_movement)
        mod.release_useless_factories = make_release(mod.release_useless_factories)
        mod.schedule_tmr_round = make_boundary(mod.schedule_tmr_round, "prepare")
        mod.rus_teleportation = make_boundary(mod.rus_teleportation, "teleport")
        # The return movement is its own decision: it is not needed until the
        # teleportation gate has finished, so it can be computed during the gate.
        mod.rus_post_teleportation = make_boundary(mod.rus_post_teleportation, "return")
    sync_mod.reassign_factories = make_reassign(sync_mod.reassign_factories)

    # T-cultivation: forward/return routing are the STAR kernels patched above.
    t_tele_mod.assign_teleportation = t_tele
    t_tele_mod.two_layer_routing = fwd
    t_util_mod.redistribute_stage1_successes = redist
    t_mod.hold_ready_states = hold
    t_mod.execute_movement = make_exec_movement(t_mod.execute_movement)
    t_mod.rus_teleportation = make_boundary(t_mod.rus_teleportation, "teleport")
    t_mod.rus_post_teleportation = make_boundary(t_mod.rus_post_teleportation, "return")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sizes", nargs="+", default=SIZES,
                        help="lattices as ROWSxCOLS (ROWS*COLS logical qubits)")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--policies", nargs="+", default=["sync"], choices=list(POLICIES),
                        help="STAR execution policies to record")
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--arch", choices=["star", "tcult", "both"], default="both")
    parser.add_argument("--teleport-assignment", default="refined", choices=["refined", "pairwise"],
                        help="refinement of the teleportation assignment (pairwise: the exhaustive "
                             "variant; record it into a separate --out-dir)")
    parser.add_argument("--chain-decomposition", default="patience", choices=["patience", "flow"],
                        help="chain decomposition of the forward routing (flow: replay "
                             "with FTWEAVE_CHAINS=flow; record into a separate --out-dir)")
    args = parser.parse_args()
    from src.star.rus.rus_routing.two_layer_routing import set_chain_decomposition
    set_chain_decomposition(args.chain_decomposition)
    from src.routing_aware_matching import set_teleport_assignment
    set_teleport_assignment(args.teleport_assignment)
    args.sizes = [tuple(int(v) for v in size.split("x")) for size in args.sizes]

    install()
    os.makedirs(args.out_dir, exist_ok=True)
    dt = 2 * PhysicalErrorModel("lookahead").get_error_rate("p_ph")

    if args.arch in ("star", "both"):
        record_star(args, dt)
    if args.arch in ("tcult", "both"):
        record_tcult(args, dt)
    return 0


def record_tcult(args, dt) -> None:
    t_cfg.update_config(
        STAGE_2_FIDELITY_TARGET=T_FIDELITY_TARGET,
        FACTORY_PHYSICAL_SIZE=T_FACTORY_PHYSICAL_SIZE,
        STAGE_1_RESOURCE_UNITS=1,
        LOGICAL_SE_INTERVAL=T_LOGICAL_SE_INTERVAL,
    )
    for n_rows, n_cols in args.sizes:
        n_qubits = n_rows * n_cols
        path = os.path.join(args.out_dir, f"tcult_tfim_{n_qubits:04d}.trace")
        t0 = time.time()
        qubit_locs, magic_locs = get_microarchitecture(
            n_qubits=n_qubits, n_factories=n_qubits, qubit_layout=(n_rows, n_cols),
            placement=T_PLACEMENT,
        )
        with open(path, "w") as f:
            REC.f = f
            for n_aods in N_AODS:
                for trial in range(args.trials):
                    REC.decision = 0
                    REC.w("RUN", n_qubits, n_rows, n_cols, "tcult", n_aods, 42 + trial, CODE_DISTANCE)
                    config = {
                        "n_aods": n_aods,
                        "rng": np.random.default_rng(42 + trial),
                        "to_decompose": False,
                        "print_profile": False,
                        "epsilon": T_EPSILON,
                        "trivial_return": T_TRIVIAL_RETURN,
                        "decompose_move": T_DECOMPOSE_MOVE,
                        "redistribute_stage1_success": T_REDISTRIBUTE,
                        "rematerialize": T_REMATERIALIZE,
                    }
                    generate_one_layer_2d_tfim_circuit_t_cultivation(
                        n_qubits=n_qubits, qubit_layout=(n_rows, n_cols), placement=T_PLACEMENT,
                        J=1.0, h=1.0, dt=dt, code_distance=CODE_DISTANCE,
                        config=config, analyze_result=False,
                        logic_qubit_locations=qubit_locs,
                        magic_state_locations=magic_locs,
                    )
        size_mb = os.path.getsize(path) / 1e6
        print(f"{n_qubits:5d} qubits -> {path} ({size_mb:.1f} MB, {time.time() - t0:.1f} s)",
              flush=True)


def record_star(args, dt) -> None:
    for n_rows, n_cols in args.sizes:
        n_qubits = n_rows * n_cols
        tag = "star" if args.policies == ["sync"] else "star_" + "_".join(args.policies)
        path = os.path.join(args.out_dir, f"{tag}_tfim_{n_qubits:04d}.trace")
        t0 = time.time()
        with open(path, "w") as f:
            REC.f = f
            for policy in args.policies:
                setting = POLICIES[policy]
                placement, lookahead, trivial_ret, skip, decompose, parallel = setting
                for n_aods in N_AODS:
                    for trial in range(args.trials):
                        REC.is_async = parallel
                        REC.decision = 0
                        REC.w("RUN", n_qubits, n_rows, n_cols, policy, n_aods, 42 + trial, CODE_DISTANCE)
                        config = {
                            "n_aods": n_aods,
                            "consider_skip_rus": skip,
                            "trivial_return": trivial_ret,
                            "decompose_move": decompose,
                            "tmr_assignment_method": "matching",
                            "prepare_lookahead_angles": lookahead,
                            "rng": np.random.default_rng(42 + trial),
                            "save_log": False,
                        }
                        if parallel:
                            # every AOD may serve a preparation (as in table VIII)
                            config["n_aods_se"] = n_aods
                        generate_one_layer_2d_tfim_circuit_star(
                            n_qubits=n_qubits, qubit_layout=(n_rows, n_cols), placement=placement,
                            J=1.0, h=1.0, dt=dt, code_distance=CODE_DISTANCE,
                            config=config, parallel_execution=parallel,
                            analyze_result=False,
                        )
        size_mb = os.path.getsize(path) / 1e6
        print(f"{n_qubits:5d} qubits -> {path} ({size_mb:.1f} MB, {time.time() - t0:.1f} s)",
              flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
