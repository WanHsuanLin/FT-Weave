import logging

import numpy as np

# logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)
from src.star import control_events
from .simulation import (
    simulate_TMR_preparation,
    simulate_RUS_injection,
)
from .tmr.tmr_scheduling import schedule_tmr_round
from .tmr.tmr_assignment import (
    reassign_factories,
    release_stale_static_factories,
    release_useless_factories,
)
from .tmr.util import (
    update_factory_states_post_tmr,
)

from ..ds import FactoryPool, QubitAngleTracker
from .rus import (
    update_qubit_state_per_teleportation,
)

from ..execution_log import (
    execute_movement,
    execute_rus_teleportation,
    post_cnot_se,
    execute_tmr_preparation_pre_rz,
    execute_tmr_preparation_rz,
    write_tmr_result_log,
    write_rus_result_log,
    LogicalSEScheduler,
)
from src.execution_log.event_helpers import build_event
from src.static_schedule import static_factory_owners
from . import config as star_cfg

from .rus.rus_teleportaion import rus_teleportation
from .rus.rus_post_teleportation import rus_post_teleportation


# Guard against a stalled layer: abort when one Rz layer exceeds this many QEC cycles.
MAX_LAYER_QEC_CYCLES = 20000

def _run_tmr_round(
    *,
    circuit_moment: float,
    execution_log: list[dict],
    factory_pool: FactoryPool,
    qubit_trackers: dict[int, QubitAngleTracker],
    logic_qubit_locations: list[tuple[int, int]],
    code_distance: int,
    column_based_placement: bool,
    tmr_assignment_method: str,
    prepare_lookahead_angles: bool,
    allocation_level_range: range | None,
    rng: np.random.Generator,
    logical_se_scheduler: LogicalSEScheduler | None = None,
    static_owner: dict[int, int] | None = None,
    feedback_latency: float | None = None,
) -> tuple[float, list[dict]]:
    """Execute one TMR preparation cycle and update factory states."""
    factory_list = factory_pool.get_idle_factories()
    initial_static_round = static_owner is not None and not static_owner
    if static_owner:
        # Static allocation: factories whose qubit has finished stay idle.
        factory_list = [f for f in factory_list if static_owner[f.id] in qubit_trackers]
        if not factory_list:
            return circuit_moment, execution_log
    circuit_moment, execution_log = execute_tmr_preparation_pre_rz(
        factory_list,
        circuit_moment,
        execution_log,
        logical_se_scheduler=logical_se_scheduler,
    )
    schedule_tmr_round(
        factory_pool,
        qubit_trackers,
        logic_qubit_locations,
        code_distance=code_distance,
        column_based_placement=column_based_placement,
        tmr_assignment_method=tmr_assignment_method,
        prepare_lookahead_angles=prepare_lookahead_angles,
        allocation_level_range=allocation_level_range,
        static_owner=static_owner,
    )
    if initial_static_round:
        # Freeze the initial factory allocation for the rest of the layer.
        for factory in factory_pool.factories:
            if factory.qubit is not None:
                static_owner[factory.id] = factory.qubit
        factory_list = [f for f in factory_list if f.id in static_owner]
    circuit_moment, execution_log = execute_tmr_preparation_rz(
        factory_list,
        circuit_moment,
        execution_log,
        logical_se_scheduler=logical_se_scheduler,
    )
    simulate_TMR_preparation(factory_pool, rng)
    update_factory_states_post_tmr(factory_list, factory_pool, qubit_trackers)
    execution_log = write_tmr_result_log(
        factory_pool,
        circuit_moment,
        execution_log,
        [f.id for f in factory_list] if static_owner is not None else None,
    )
    control_events.record("communication")
    if feedback_latency:
        # Everything scheduled next (teleportation dispatch, or restarting the
        # failed factories) depends on the preparation outcomes.
        circuit_moment += feedback_latency
    return circuit_moment, execution_log


def _execute_rus_until_blocked(
    *,
    circuit_moment: float,
    execution_log: list[dict],
    qubit_trackers: dict[int, QubitAngleTracker],
    factory_pool: FactoryPool,
    logic_qubit_locations: list[tuple[int, int]],
    target_qubits_angles: dict[int, float],
    n_aods: int,
    consider_skip_rus: int,
    trivial_return: bool,
    decompose_move: bool,
    aod_earliest_available_time: list[float],
    rng: np.random.Generator,
    logical_se_scheduler: LogicalSEScheduler | None = None,
    static_owner: dict[int, int] | None = None,
    feedback_latency: float | None = None,
    static_routing: bool = False,
    teleport_solve_latency: float = 0.0,
) -> tuple[float, list[dict]]:
    """Run RUS rounds until no routable factory-qubit pairs remain."""
    # With ALIGN_CNOT_SE the CNOT is a bare gate and the SE round of its
    # targets starts once the resource patches are back, i.e. together with
    # the first SE round of the next preparation. ``post_se_end`` is when the
    # last such round ends: a further teleportation, or the end of the layer,
    # waits for it; the next preparation round does not.
    align = star_cfg.ALIGN_CNOT_SE and not feedback_latency
    post_se_end = circuit_moment
    while True:
        qubit_factory_pairs, routing_batches = rus_teleportation(
            qubit_trackers,
            factory_pool,
            logic_qubit_locations,
            consider_skip_rus=consider_skip_rus,
            n_aods=n_aods,
            total_qubits=len(target_qubits_angles),
            static_owner=static_owner,
            static_routing=static_routing,
        )
        if not qubit_factory_pairs or not routing_batches:
            return circuit_moment, execution_log

        circuit_moment = max(circuit_moment, post_se_end)
        # The forward move is issued once the real-time compiler has solved
        # the teleportation assignment and routing of this round.
        if not static_routing:
            control_events.record("teleport_solve")
        circuit_moment += teleport_solve_latency
        circuit_moment = execute_movement(
            routing_batches,
            execution_log,
            circuit_moment,
            aod_earliest_available_time,
        )
        circuit_moment = execute_rus_teleportation(
            qubit_factory_pairs,
            circuit_moment,
            execution_log,
            aod_id=0,
            logical_se_scheduler=logical_se_scheduler,
            bare_gate=align,
        )
        rus_simulation = simulate_RUS_injection(qubit_factory_pairs, factory_pool, rng)
        control_events.record("communication")
        execution_log = write_rus_result_log(
            qubit_factory_pairs, rus_simulation, circuit_moment, execution_log
        )
        return_routing_batches = rus_post_teleportation(
            routing_batches,
            factory_pool,
            trivial_return=trivial_return,
            decompose_move=decompose_move,
        )
        if feedback_latency:
            # The return move does not depend on the teleportation outcome, so
            # it is planned during the gate and starts as soon as the gate
            # ends. The outcome-dependent update (next target angle, S
            # correction) and every later decision wait for the feedback.
            return_end = execute_movement(
                return_routing_batches,
                execution_log,
                circuit_moment,
                aod_earliest_available_time,
                move_type="return_move",
            )
            # The return move may occupy AOD 0, so the S correction takes the
            # earliest free AOD.
            outcome_known = circuit_moment + feedback_latency
            s_aod = aod_earliest_available_time.index(min(aod_earliest_available_time))
            s_start = max(outcome_known, aod_earliest_available_time[s_aod])
            circuit_moment = update_qubit_state_per_teleportation(
                qubit_factory_pairs,
                rus_simulation,
                qubit_trackers,
                execution_log,
                s_start,
                aod_id=s_aod,
                logical_se_scheduler=logical_se_scheduler,
            )
            if circuit_moment > s_start:  # an S correction was inserted
                aod_earliest_available_time[s_aod] = circuit_moment
            else:
                circuit_moment = outcome_known
            circuit_moment = max(circuit_moment, return_end)
        else:
            circuit_moment = update_qubit_state_per_teleportation(
                qubit_factory_pairs,
                rus_simulation,
                qubit_trackers,
                execution_log,
                circuit_moment,
                aod_id=0,
                logical_se_scheduler=logical_se_scheduler,
            )
            circuit_moment = execute_movement(
                return_routing_batches,
                execution_log,
                circuit_moment,
                aod_earliest_available_time,
                move_type="return_move",
            )
        factories = [factory for _, factory in qubit_factory_pairs]
        factory_pool.free_factories(factories)
        if align:
            post_se_end = post_cnot_se(
                [qubit for qubit, _ in qubit_factory_pairs],
                circuit_moment,
                execution_log,
                aod_id=0,
                logical_se_scheduler=logical_se_scheduler,
            )
        if logical_se_scheduler is not None:
            logical_se_scheduler.force_due(circuit_moment, 0, execution_log)
        if len(qubit_trackers) == 0:
            return max(circuit_moment, post_se_end), execution_log


def _append_barrier(execution_log: list[dict], circuit_moment: float) -> None:
    execution_log.append(
        build_event(
            start_time=circuit_moment,
            end_time=circuit_moment,
            factories=-1,
            operation="Barrier",
            aod_assignment=None,
            targets=None,
            move_vecs=None,
        )
    )


# ============================================================================
# MAIN EXECUTION FUNCTION
# ============================================================================


def factory_angle_execution(
    factory_pool: FactoryPool,
    target_qubits_angles: dict[int, float],
    logic_qubit_locations: list[tuple[int, int]],
    magic_state_locations: list[tuple[int, int]],
    code_distance: int,
    column_based_placement: bool = True,
    n_aods: int = 1,
    consider_skip_rus: int = 0,  # 0: no skip, 1: partial skip, 2: aggressive skip
    tmr_assignment_method: str = "matching",
    trivial_return: bool = True,
    decompose_move: bool = True,
    rng: np.random.Generator | None = None,
    save_log: bool = False,
    log_path: str | None = None,
    logical_se_interval: int | None = None,
    prepare_lookahead_angles: bool = True,
    allocation_level_range: range | None = None,
    static_factory_allocation: bool = False,
    feedback_latency: float | None = None,
    teleport_solve_latency: float = 0.0,
    static_schedule: bool = False,    logical_se_last_active: dict[int, float] | None = None,
    prepare_ahead: float = 0.0,
):
    """
    Execute angle preparation on magic state factories with lookahead optimization.

    Args:
        target_qubits_angles: Dict mapping qubit_id -> target_rotation_angle
        logic_qubit_locations: (x, y) location for each logical qubit
        magic_state_locations: (x, y) location for each magic state factory
        facoty_qubit_map: give (x,y) return 0 if no qubit and factory, 1 if qubit, 2 if factory
        n_aods: Number of AODs available for parallel operations
        tmr_assignment_method: ``"matching"``, ``"naive"``, or ``"stochastic_coverage"``
        static_factory_allocation: baseline without dynamic angle collection. The
            factories are divided among the target qubits once, at the start of
            the layer, and that allocation is kept: each factory only prepares
            the current angle of its own qubit, resources are not shared between
            qubits, and a factory whose qubit has finished stays idle. Requires
            ``prepare_lookahead_angles=False`` and ``consider_skip_rus=0``.
        static_schedule: fully static baseline with no runtime scheduling.
            The factories are assigned to the target qubits at compile time
            (``src.static_schedule.static_factory_owners``): each qubit keeps
            the factory at its matching layout position, plus a second one of
            its row/column when the layer rotates at most half of the qubits.
            Assignment needs no runtime decision and is never revised, and
            teleportation moves follow a fixed row-by-row
            order in which only the mask of successful factories is applied
            (``rus.rus_teleportaion.row_by_row_routing``). Implies the
            restrictions of ``static_factory_allocation`` and requires
            ``trivial_return=True``.
        teleport_solve_latency: time, in QEC cycles, the real-time compiler needs
            to solve one teleportation round (assignment, forward routing,
            rematerialization, AOD scheduling); it delays the forward move of
            every round. Not applied to the static schedule.
        feedback_latency: classical feedback latency in QEC cycles, or ``None``
            / ``0`` to disable (instantaneous feedback, the default). It is the
            time from the end of a measured operation (TMR post-selection or a
            teleportation gate) until an instruction that depends on its outcome
            can start: readout, transport to the controller, decoding,
            real-time compilation, and instruction delivery. Operations that do
            not depend on the outcome (the return move) are not delayed.

        prepare_ahead: lead time, in QEC cycles, during which the factories are
            free before the target qubits are (the preceding Clifford layers).
            The factories start preparing at ``-prepare_ahead`` and run as many
            back-to-back preparation rounds as fit before time 0; a prepared
            state is held, a failed factory is re-allocated in the next round.
            At time 0 the states that are ready are teleported first. Those
            rounds are logged at negative times. ``0`` (default) invokes the
            resource states on demand: preparation starts at time 0.

    Returns:
        circuit_moment: Total circuit execution time
        execution_log: List of (time, factory_id, operation, qubit) for visualization
    """
    if rng is None:
        rng = np.random.default_rng()
    static_owner: dict[int, int] | None = None
    if static_schedule:
        static_factory_allocation = True
        if not trivial_return:
            raise ValueError("static_schedule requires trivial_return=True")
    if static_factory_allocation:
        if prepare_lookahead_angles or consider_skip_rus:
            raise ValueError(
                "static_factory_allocation requires prepare_lookahead_angles=False "
                "and consider_skip_rus=0"
            )
        if tmr_assignment_method == "stochastic_coverage":
            raise ValueError(
                "static_factory_allocation does not support stochastic_coverage"
            )
        # One-to-one ownership is known up front; otherwise the owners are
        # recorded after the first (runtime) division of the factories.
        static_owner = (
            static_factory_owners(
                target_qubits_angles, logic_qubit_locations, len(magic_state_locations)
            )
            if static_schedule
            else {}
        )
    # Map qubit_id to QubitAngleTracker
    qubit_trackers = {
        qubit: QubitAngleTracker(
            qubit_id=qubit,
            target_angle=round(theta, 7),
            factory_limit=len(magic_state_locations),
            code_distance=code_distance,
        )
        for qubit, theta in target_qubits_angles.items()
    }

    # Create FactoryPool with n_factories

    factory_pool.set_locations(magic_state_locations)

    # Log for visualization: (start_time, end_time, factory_id, operation, qubit)
    execution_log = []
    aod_earliest_available_time = [0.0] * n_aods

    circuit_moment = 0

    # Logical-qubit SE scheduler: enabled when interval (override or config) is set.
    se_interval = (
        logical_se_interval
        if logical_se_interval is not None
        else star_cfg.LOGICAL_SE_INTERVAL
    )
    logical_se_scheduler: LogicalSEScheduler | None = None
    if se_interval is not None:
        logical_se_scheduler = LogicalSEScheduler(
            qubit_ids=range(len(logic_qubit_locations)),
            interval=se_interval,
            start_time=circuit_moment,
        )
        if logical_se_last_active:
            # Idle clocks carried over from the preceding layers (times are
            # relative to this layer's start, so they are <= 0).
            logical_se_scheduler.last_active.update(logical_se_last_active)

    ahead_rounds = int(prepare_ahead // star_cfg.TMR_PREPARATION_TIME)
    if ahead_rounds and static_owner is not None:
        raise ValueError("prepare_ahead is not available with a static allocation")
    if ahead_rounds:
        circuit_moment = -float(prepare_ahead)

    # ========================================================================
    # MAIN EXECUTION LOOP
    # ========================================================================

    while len(qubit_trackers):
        # print(
        #     f"Current QEC cycle: {circuit_moment:.2f}, Remaining qubits: {len(qubit_trackers)}"
        # )
        if circuit_moment > MAX_LAYER_QEC_CYCLES:
            for log in execution_log[-50:]:
                print(f"Recent log entry: {log}")
        assert (
            circuit_moment <= MAX_LAYER_QEC_CYCLES
        ), "Circuit execution taking too long, possible infinite loop. #idle factories: {}, Qubit trackers: {}".format(
            len(factory_pool.get_idle_factories()), qubit_trackers
        )
        # print(f"Remaining qubits to prepare: {len(qubit_trackers)}")
        # print("new run")
        circuit_moment, execution_log = _run_tmr_round(
            circuit_moment=circuit_moment,
            execution_log=execution_log,
            factory_pool=factory_pool,
            qubit_trackers=qubit_trackers,
            logic_qubit_locations=logic_qubit_locations,
            code_distance=code_distance,
            column_based_placement=column_based_placement,
            tmr_assignment_method=tmr_assignment_method,
            prepare_lookahead_angles=prepare_lookahead_angles,
            allocation_level_range=allocation_level_range,
            rng=rng,
            # Before time 0 the logical qubits belong to the preceding layers,
            # which schedule their syndrome extraction.
            logical_se_scheduler=None if ahead_rounds else logical_se_scheduler,
            static_owner=static_owner,
            feedback_latency=feedback_latency,
        )
        if ahead_rounds:
            ahead_rounds -= 1
            if ahead_rounds:
                continue
            # Hold the prepared states until the target qubits are free, then
            # teleport them before preparing anything else.
            circuit_moment = 0.0
        # print(
        #     "before TMR: factory 15 state: {}".format(
        #         factory_pool.get_factory_by_id(15)
        #     )
        # )
        # print(
        #     "before TMR: qubit 3 state: {}".format(
        #         qubit_trackers[3].factories if 3 in qubit_trackers else "N/A"
        #     )
        # )

        # print("Updated factory states post TMR completion")
        # for factory in factory_list:
        #     if factory.tmr_state:
        #         print(
        #             f"Factory {factory.id} with angle {factory.angle} success. will be teleported"
        #         )
        # for qubit in qubit_trackers:
        #     print(
        #         f"Qubit {qubit} factories: {qubit_trackers[qubit].factories if qubit in qubit_trackers else 'N/A'}"
        #     )
        # print(
        #     "after TMR: factory 15 state: {}".format(factory_pool.get_factory_by_id(15))
        # )
        # print(
        #     "after TMR: qubit 3 factories: {}".format(
        #         qubit_trackers[3].factories if 3 in qubit_trackers else "N/A"
        #     )
        # )
        circuit_moment, execution_log = _execute_rus_until_blocked(
            circuit_moment=circuit_moment,
            execution_log=execution_log,
            qubit_trackers=qubit_trackers,
            factory_pool=factory_pool,
            logic_qubit_locations=logic_qubit_locations,
            target_qubits_angles=target_qubits_angles,
            n_aods=n_aods,
            consider_skip_rus=consider_skip_rus,
            trivial_return=trivial_return,
            decompose_move=decompose_move,
            aod_earliest_available_time=aod_earliest_available_time,
            rng=rng,
            logical_se_scheduler=logical_se_scheduler,
            static_owner=static_owner,
            feedback_latency=feedback_latency,
            static_routing=static_schedule,
            # A static schedule solves nothing at runtime.
            teleport_solve_latency=0.0 if static_schedule else teleport_solve_latency,
        )

        if static_owner is not None:
            release_stale_static_factories(factory_pool, qubit_trackers, static_owner)
            _append_barrier(execution_log, circuit_moment)
            continue

        release_useless_factories(
            factory_pool,
            qubit_trackers,
        )
        # print(
        #     "after release factories: factory 15 state: {}".format(
        #         factory_pool.get_factory_by_id(15)
        #     )
        # )
        reassign_factories(
            factory_pool,
            qubit_trackers,
            logic_qubit_locations,
        )
        # print(
        #     "after reassign factories: factory 15 state: {}".format(
        #         factory_pool.get_factory_by_id(15)
        #     )
        # )

        # Add time for injection attempts (CNOT + SE per injection)
        _append_barrier(execution_log, circuit_moment)
        # input()
    if save_log and log_path is not None:
        with open(log_path, "w") as f:
            for entry in execution_log:
                f.write(str(entry) + "\n")
    return circuit_moment, execution_log
