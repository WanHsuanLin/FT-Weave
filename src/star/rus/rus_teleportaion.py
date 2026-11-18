from .util import check_teleportation_worthiness
from .rus_routing import two_layer_routing
from .rus_assignment import (
    assign_teleportation_with_sharing,
)
from src.ds import FactoryPool, FactoryState, QubitAngleTracker, move_duration
from src.routing_aware_matching import candidate_methods, pick_routed_candidate

from ..tmr.util import (
    build_angle_factory_index_from_tmr_results,
)


def _assign_teleportation_static(
    qubit_trackers: dict[int, QubitAngleTracker],
    factory_pool: FactoryPool,
    logic_qubit_locations: list[tuple[int, int]],
    static_owner: dict[int, int],
) -> list[tuple[int, int]]:
    """Pair each qubit with its nearest own factory holding its current angle."""
    ready: dict[int, list] = {}
    for factory in factory_pool.factories:
        if factory.tmr_state and factory.state == FactoryState.WAIT_FOR_RUS:
            ready.setdefault(static_owner[factory.id], []).append(factory)
    pairs = []
    for qubit, tracker in qubit_trackers.items():
        if tracker.waiting_for_rus:
            continue
        x_q, y_q = logic_qubit_locations[qubit]
        candidates = [
            f for f in ready.get(qubit, []) if f.angle == tracker.target_angle
        ]
        if candidates:
            best = min(
                candidates,
                key=lambda f: (move_duration(x_q, y_q, *f.location), f.id),
            )
            pairs.append((qubit, best.id))
    return pairs


def row_by_row_routing(
    factory_pool: FactoryPool,
    logic_qubit_locations: list[tuple[int, int]],
    qubit_factory_pairs: list[tuple[int, int]],
) -> list[list[tuple[int, int, int, int, int, int]]]:
    """Static forward routing: one AOD batch per factory row, in row order.

    The schedule is fixed ahead of time (row ``y`` of the factories is moved to
    its qubits in one batch); at runtime only a mask of which factories hold a
    resource is applied. Rows with nothing to move are skipped. No routing
    problem is solved.
    """
    rows: dict[tuple[int, int], list] = {}
    for qubit, factory_id in qubit_factory_pairs:
        x_f, y_f = factory_pool.get_factory_by_id(factory_id).location
        x_q, y_q = logic_qubit_locations[qubit]
        rows.setdefault((y_f, y_q), []).append((qubit, x_q, y_q, factory_id, x_f, y_f))
    return [sorted(rows[key], key=lambda m: m[4]) for key in sorted(rows)]


def rus_teleportation(
    qubit_trackers: dict[int, QubitAngleTracker],
    factory_pool: FactoryPool,
    logic_qubit_locations: list[tuple[int, int]],
    consider_skip_rus: int = 0,
    n_aods: int = 0,
    total_qubits: int = 0,
    static_owner: dict[int, int] | None = None,
    static_routing: bool = False,
) -> tuple[list[tuple[int, int]], list[list[tuple[int, int, int, int, int, int]]]]:

    if static_owner is not None:
        # Static factory allocation: a qubit only consumes resources prepared
        # by its own factories (no cross-qubit sharing).
        qubit_factory_pairs = _assign_teleportation_static(
            qubit_trackers, factory_pool, logic_qubit_locations, static_owner
        )
    else:
        # Build angle factory index and schedule RUS teleportation
        angle_factory_index = build_angle_factory_index_from_tmr_results(factory_pool)

        # Real-time matching: build the candidate matchings, route each, and
        # keep the one whose forward moves need the least AOD time.
        candidates = []
        for method in candidate_methods():
            pairs = assign_teleportation_with_sharing(
                qubit_trackers,
                factory_pool,
                logic_qubit_locations,
                angle_factory_index,
                method=method,
            )
            if pairs:
                candidates.append(
                    (pairs, two_layer_routing(factory_pool, logic_qubit_locations, pairs))
                )
        qubit_factory_pairs, routing_batches = pick_routed_candidate(
            candidates, n_aods
        )
    if not qubit_factory_pairs:
        return [], []
    # for qubit, factory_id in qubit_factory_pairs:
    #     factory = factory_pool.get_factory_by_id(factory_id)
    #     if factory.qubit is not None and factory.qubit != qubit:
    #         factory_qubit_id = factory.qubit
    #         if factory_qubit_id in qubit_trackers:
    #             tracker = qubit_trackers[factory_qubit_id]
    #             tracker.remove_factory(factory_id, factory.angle)
    #         tracker = qubit_trackers[qubit]
    #         tracker.add_factory(factory_id, factory.angle)
    #         factory.qubit = qubit
    # routing
    # batch: list of tuple (qubit, x_q, y_q, factory_id, x_f, y_f, reverse)
    if static_owner is not None:
        route = row_by_row_routing if static_routing else two_layer_routing
        routing_batches = route(
            factory_pool, logic_qubit_locations, qubit_factory_pairs
        )
    # check if executing teleporation is worth it.
    if consider_skip_rus:
        routing_batches = check_teleportation_worthiness(
            routing_batches,
            n_aods,
            qubit_factory_pairs,
            total_qubits=total_qubits,
            n_tmr_next_run=len(qubit_trackers) - len(qubit_factory_pairs),
            parital_skip=(consider_skip_rus == 1),
            factory_pool=factory_pool,
        )

    for batch in routing_batches:
        for qubit, _, _, factory_id, _, _ in batch:
            factory = factory_pool.get_factory_by_id(factory_id)
            factory.set_to_rus()
            tracker = qubit_trackers[qubit]
            tracker.set_waiting_for_rus()
            if factory.qubit is not None and factory.qubit != qubit:
                factory_qubit_id = factory.qubit
                if factory_qubit_id in qubit_trackers:
                    qubit_trackers[factory_qubit_id].remove_factory(
                        factory_id, factory.angle
                    )
                tracker.add_factory(factory_id, factory.angle)
                factory.qubit = qubit

    return qubit_factory_pairs, routing_batches
