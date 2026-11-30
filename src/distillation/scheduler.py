"""Execution of surface-code distillation factories with the STAR backend.

``simulate_factories`` runs ``n_factories`` copies of a protocol
(``protocol.load_protocol``) next to a shared pool of resource patches and
returns the event log and a profile. All times are QEC cycles.

Machine model
-------------
* **Lane patches** hold the logical qubits of a factory. Their instructions are
  static: the CNOT layers with the routing written in the protocol, the T
  layers and the readout.
* **Resource patches** generate noisy T states in global rounds: ``TMR_P`` SE
  rounds, the injection, ``TMR_Q`` SE rounds, then post-selection. A failed T
  teleportation is corrected by a transversal S on the lane patch, a bare gate
  that needs no resource state and is followed by an SE round of its own, so a
  correction costs one more QEC cycle. (With ``star.config.S_CORRECTION_VIA_RESOURCE``
  the S is instead a second resource state, prepared and teleported.) Their instructions are
  dynamic. Allocation, teleportation matching and routing are the STAR backend
  (``schedule_tmr_round``, ``rus_teleportation``, ``rus_post_teleportation``).
* **Direct injection.** A ``PrepareT`` layer that opens the protocol acts on
  fresh patches, so its T states need no teleportation: a lane patch is
  prepared in place (the same preparation round as a resource patch), or a T
  state held by a resource patch is moved onto the lane site and becomes the
  lane patch. Only that one-way move is charged; clearing the patch that was
  on the site is free. Held states move in only when they complete the layer
  (every open site of the factories in it, in lockstep), so the factories go
  on to their CNOT layers when the moves end; no preparation round starts
  before that. The static schedule prepares every lane patch in place
  and waits until all of them have succeeded.
* **Gates** are bare: a CNOT takes no time and its operands owe an SE round. A
  teleportation is: resource patch moves in, CNOT, patch moves back, SE round
  on the lane patch.
* **Syndrome extraction is a global operation.** An SE round is a machine-wide
  epoch of ``SE_TIME`` on every patch that is due; two epochs never overlap,
  and nothing else runs during an epoch: moves, injections and readouts take
  the gaps between epochs (``SeCalendar``).
* **AODs** are shared: ``AodCalendar``.

Scheduling options
------------------
``merge_se``
    ``False`` is the vanilla real-time scheduling: the SE of the static circuit
    (lane patches) and of the dynamic magic generation (resource patches) are
    dispatched independently: each side merges its own rounds, but a lane-patch
    epoch and a preparation epoch never coincide, so they queue behind one
    another. ``True`` drains the non-SE work and merges what both
    sides owe into one epoch: a lane-patch round rides on a preparation round
    (and the reverse) instead of taking its own.
``prepare_ahead``
    ``False`` invokes resource states on demand: a T layer is requested when
    its factory reaches it. ``True`` requests the next T layer as soon as the
    factory leaves the previous one, so the patches prepare during the CNOT
    layers.
``static_schedule``
    Compile-time baseline: resource patch ``i`` serves the lane patch next to
    it, moves follow a fixed row-by-row order, nothing is re-allocated.
    Requires one resource patch per lane patch.
``lane_sync``
    ``True``: every protocol layer starts for all factories together, and the
    same routed move of every factory shares one AOD pass. ``False``
    (asynchronous factories): a factory that finishes its T layer proceeds to
    its CNOT layers on its own.
``repeats``
    Consecutive attempts per factory, for throughput. The pool keeps running
    across attempts.
"""

from __future__ import annotations

import math

from src.ds import FactoryPool, FactoryState, QubitAngleTracker, move_duration
from src.execution_log import write_rus_result_log, write_tmr_result_log
from src.execution_log.event_helpers import build_event
from src.star import config as star_cfg
from src.star.rus import update_qubit_state_per_teleportation
from src.star.rus.rus_post_teleportation import rus_post_teleportation
from src.star.rus.rus_teleportaion import rus_teleportation
from src.star.simulation import (
    calculate_success_rate,
    simulate_RUS_injection,
    simulate_TMR_preparation,
)
from src.star.tmr.tmr_assignment import (
    reassign_factories,
    release_stale_static_factories,
    release_useless_factories,
)
from src.star.tmr.tmr_scheduling import schedule_tmr_round
from src.star.tmr.util import update_factory_states_post_tmr
from src.util import merge_execution_intervals

from .protocol import ANGLE_T, CnotLayer, DistillationProtocol, MeasureLayer, RzLayer
from .static_routing import AodCalendar, execute_cnot_layer

#: Transversal readout of the verification blocks, in QEC cycles.
MEASURE_TIME = 1.0
#: Hard bound on the idle time of a lane patch between SE rounds; a patch joins
#: a round that is running anyway once it has idled ``SE_INTERVAL - 2``.
SE_INTERVAL = 10
LAYOUTS = ("alternating", "split")
#: Patches put on a rotation a factory is waiting for: a preparation succeeds
#: half of the time, so two attempts are expected.
COVER_PER_ROTATION = 2
_EPS = 1e-9
_MAX_ITERATIONS = 200000


# --------------------------------------------------------------------- layout
def footprint_layout(
    n_blocks: int,
    n_factories: int,
    n_resource_patches: int,
    layout: str = "alternating",
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Grid cells of the lane sites and of the resource patches.

    Five-patch factories are rows of ``n_blocks`` cells and the resource
    patches fill further rows of the same width. ``"alternating"`` interleaves
    lane rows and resource rows as evenly as possible; ``"split"`` puts all
    lanes first and all resource patches after them.

    A 16-patch factory is a 4 x 4 block (block ``b`` at ``(b & 3, b >> 2)``, so
    every CNOT layer of the protocol is one rigid shift); factories sit side by
    side, each followed by a column of resource patches, and further resource
    patches fill full rows below. ``layout`` does not apply.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}; expected one of {LAYOUTS}")
    if n_blocks == 16:
        sites = [
            (5 * i + (b & 3), b >> 2) for i in range(n_factories) for b in range(16)
        ]
        cells = [(5 * i + 4, y) for i in range(n_factories) for y in range(4)]
        y = 4
        while len(cells) < n_resource_patches:
            cells += [(x, y) for x in range(5 * n_factories)]
            y += 1
        return sites, cells[:n_resource_patches]

    width = n_blocks
    resource_rows = math.ceil(n_resource_patches / width)
    if layout == "split":
        kinds = ["lane"] * n_factories + ["resource"] * resource_rows
    else:
        # Rows sorted by their fractional position; a lane goes first on a tie.
        rows = [((i + 0.5) / n_factories, 0, "lane") for i in range(n_factories)]
        rows += [
            ((j + 0.5) / resource_rows, 1, "resource") for j in range(resource_rows)
        ]
        kinds = [kind for _, _, kind in sorted(rows)]
    sites, cells = [], []
    for y, kind in enumerate(kinds):
        target = sites if kind == "lane" else cells
        target += [(x, y) for x in range(width)]
    return sites, cells[:n_resource_patches]


# ------------------------------------------------------------------- SE epochs
class SeCalendar:
    """Machine-wide SE epochs: fixed length, never overlapping.

    Every epoch belongs to the stream that opened it: ``"static"`` (lane
    patches, the circuit) or ``"dynamic"`` (resource patches, magic
    generation). A request always rides on an epoch of its own stream that is
    about to start; with ``merge`` it rides on one of either stream.
    """

    def __init__(self, duration: float) -> None:
        self.duration = duration
        self.epochs: list[tuple[float, str]] = []
        #: Intervals of every other timed operation (moves, injections,
        #: readouts). An epoch is machine-wide: it overlaps none of them.
        self.ops: list[tuple[float, float]] = []

    def occupy(self, start: float, end: float) -> None:
        """Record a non-SE operation (placed with ``free``)."""
        if end > start + _EPS:
            self.ops.append((start, end))

    def free(self, earliest: float, duration: float) -> float:
        """Earliest start of a non-SE operation of ``duration`` that overlaps
        no epoch."""
        start = earliest
        for epoch, _ in sorted(self.epochs):
            if epoch + self.duration <= start + _EPS:
                continue
            if epoch >= start + duration - _EPS:
                break
            start = epoch + self.duration
        return start

    def book(self, earliest: float, stream: str, merge: bool) -> float:
        """Start of the epoch an SE request at ``earliest`` runs in: the first
        slot free of epochs and of other operations, or an epoch it may ride
        on that starts no later."""
        epochs = sorted(self.epochs)
        busy = sorted([(start, start + self.duration) for start, _ in epochs] + self.ops)
        slot = earliest
        for start, end in busy:
            if end <= slot + _EPS:
                continue
            if start >= slot + self.duration - _EPS:
                break
            slot = end
        for start, owner in epochs:
            if start > slot + _EPS:
                break
            if start >= earliest - _EPS and (merge or owner == stream):
                return start
        self.epochs.append((slot, stream))
        return slot


# ------------------------------------------------------------------ simulation
def simulate_factories(
    protocol: DistillationProtocol,
    *,
    code_distance: int,
    n_aods: int,
    rng,
    n_factories: int = 1,
    n_resource_patches: int | None = None,
    layout: str = "alternating",
    static_schedule: bool = False,
    prepare_ahead: bool = True,
    merge_se: bool = True,
    trivial_return: bool = True,
    decompose_move: bool = False,
    lane_sync: bool = True,
    repeats: int = 1,
) -> tuple[list[dict], dict]:
    """Run the factories; see the module docstring for the model and options.

    Returns ``(layers, profile)``. ``layers`` holds one ``"pool"`` entry with
    every resource-patch event (and the SE rounds lane patches took on them),
    and per factory its T-layer spans (``"rz"``, no events), routed layers
    (``"cnot"``) and readouts (``"measure"``), tagged with ``lane``. Block
    ``b`` of factory ``i`` has the id ``i * n_blocks + b``.
    """
    n_blocks = protocol.n_blocks
    n_total = n_factories * n_blocks
    n_patches = n_total if n_resource_patches is None else n_resource_patches
    if static_schedule and (n_patches != n_total or not lane_sync or prepare_ahead):
        raise ValueError(
            "the static schedule needs one resource patch per lane patch, "
            "lockstep factories and on-demand resource states"
        )
    site_locations, patch_locations = footprint_layout(
        n_blocks, n_factories, n_patches, layout
    )
    se_time = star_cfg.SE_TIME
    round_span = star_cfg.TMR_PREPARATION_TIME
    n_layers = len(protocol.layers)

    pool = FactoryPool(num_factories=n_patches)
    pool.set_locations(patch_locations)
    static_owner = {f: f for f in range(n_patches)} if static_schedule else None
    trackers: dict[int, QubitAngleTracker] = {}
    #: Lane sites whose open rotation is a direct injection (no teleportation).
    direct: set[int] = set()
    pool_log: list[dict] = []
    se = SeCalendar(se_time)
    aods = AodCalendar(n_aods, machine=se)
    absorbed = 0

    lanes = [
        {
            "lane": i,
            "order": list(protocol.initial_order),  # block on each local site
            "index": 0,  # next layer, counted across attempts
            "clock": 0.0,
            "phase": "clifford",  # "clifford" | "rz" | "held" | "done"
            "requested": -1,
            "rz_start": 0.0,
            "finishes": [],
        }
        for i in range(n_factories)
    ]
    block_at_site = {
        i * n_blocks + s: i * n_blocks + b
        for i in range(n_factories)
        for s, b in enumerate(protocol.initial_order)
    }
    last_se = {block: 0.0 for block in range(n_total)}
    site_free = {site: 0.0 for site in range(n_total)}
    layers: list[dict] = []

    def lane_blocks(lane: dict) -> range:
        return range(lane["lane"] * n_blocks, (lane["lane"] + 1) * n_blocks)

    def in_t_layer(lane: dict, time: float) -> bool:
        return lane["phase"] == "rz" and lane["rz_start"] <= time + _EPS

    def is_direct(index: int) -> bool:
        """Layer ``index`` opens an attempt with ``PrepareT`` on fresh patches."""
        layer = protocol.layers[index % n_layers]
        return (
            index % n_layers == 0
            and isinstance(layer, RzLayer)
            and layer.source == "PrepareT"
        )

    def direct_lanes(time: float) -> list[dict]:
        """Lanes that are in a direct-injection layer at ``time``."""
        return [l for l in lanes if in_t_layer(l, time) and is_direct(l["index"])]

    def direct_sites(time: float) -> list[int]:
        """Open direct-injection rotations of lanes that are in that layer."""
        return sorted(
            site for site in direct
            if site in trackers and in_t_layer(lanes[site // n_blocks], time)
        )  # fmt: skip

    def close_direct(site: int, time: float) -> None:
        trackers.pop(site)
        direct.discard(site)
        site_free[site] = time

    # ------------------------------------------------------------ SE rounds
    def lane_round(log: list, blocks, start: float) -> None:
        blocks = sorted(set(blocks))
        if not blocks:
            return
        log.append(
            build_event(
                start_time=start,
                end_time=start + se_time,
                factories=[],
                operation="SE_q",
                aod_assignment=None,
                targets=blocks,
                move_vecs=None,
            )
        )
        for block in blocks:
            last_se[block] = start + se_time

    def join_idle(log: list, start: float, joining: list[dict]) -> None:
        """Lane patches that have idled long enough ride on a running epoch."""
        lower = max(0, SE_INTERVAL - 2)
        lane_round(
            log,
            [
                block
                for lane in joining
                for block in lane_blocks(lane)
                if start - last_se[block] >= lower - _EPS
            ],
            start,
        )

    def static_round(log: list, time: float, blocks, own: list[dict]) -> float:
        """SE round owed by lane patches (static circuit); returns its end."""
        start = se.book(time, "static", merge_se)
        lane_round(log, blocks, start)
        # Other lane patches that are due ride on the same static round.
        joining = [l for l in lanes if in_t_layer(l, start)]
        join_idle(log, start, joining + [l for l in own if l not in joining])
        return start + se_time

    def dynamic_round(time: float, patches: list, blocks=()) -> float:
        """SE round of magic generation: resource patches, and the lane patches
        ``blocks`` of a direct-injection layer; returns its end."""
        start = se.book(time, "dynamic", merge_se)
        lane_round(pool_log, blocks, start)
        if patches:
            pool_log.append(
                build_event(
                    start_time=start,
                    end_time=start + se_time,
                    factories=[p.id for p in patches],
                    operation="SE",
                    aod_assignment=None,
                    targets=[
                        None if p.qubit is None else block_at_site[p.qubit] for p in patches
                    ],
                    move_vecs=None,
                )
            )
        if merge_se:
            join_idle(pool_log, start, [l for l in lanes if in_t_layer(l, start)])
        return start + se_time

    def catch_up(log: list, group: list[dict], until: float) -> None:
        """Give every lane patch whose hard SE deadline is before ``until`` its
        round, as an SE instruction of the static circuit."""
        while True:
            due = {
                block: last_se[block] + SE_INTERVAL
                for lane in group
                for block in lane_blocks(lane)
                if last_se[block] + SE_INTERVAL < until - _EPS
            }
            if not due:
                return
            first = min(due.values())
            start = se.book(first, "static", merge_se)
            lane_round(log, [b for b, t in due.items() if t <= first + _EPS], start)
            join_idle(log, start, group)

    # ---------------------------------------------------------------- lanes
    def adopt_orphans() -> None:
        """List on a tracker every patch that names its lane site (a lane site
        is reused by the next T layer of its factory)."""
        for patch in pool.factories:
            if patch.state not in (FactoryState.TMR_AFTER_RZ, FactoryState.WAIT_FOR_RUS):
                continue
            tracker = trackers.get(patch.qubit)
            if tracker is not None and all(fid != patch.id for fid, _ in tracker.factories):
                tracker.add_factory(patch.id, patch.angle)

    def request(lane: dict) -> None:
        """Open the rotations of the lane's next T layer (once)."""
        order = lane["order"]
        for index in range(lane["index"], n_layers * repeats):
            layer = protocol.layers[index % n_layers]
            if isinstance(layer, CnotLayer):
                order = list(layer.next_order)
            elif isinstance(layer, MeasureLayer):
                order = list(protocol.initial_order)  # fresh patches next attempt
            else:
                break
        else:
            return
        if index == lane["requested"]:
            return
        lane["requested"] = index
        base = lane["lane"] * n_blocks
        site_of = {block: site for site, block in enumerate(order)}
        for site, block in enumerate(order):
            block_at_site[base + site] = base + block
        for block in layer.blocks:
            site = base + site_of[block]
            site_free[site] = 0.0
            direct.add(site) if is_direct(index) else direct.discard(site)
            trackers[site] = QubitAngleTracker(
                qubit_id=site,
                target_angle=round(layer.angle, 7),
                factory_limit=n_patches,
                code_distance=code_distance,
            )
        adopt_orphans()

    def step(group: list[dict]) -> None:
        """Run the next layer of ``group`` (lanes at the same layer and time):
        a routed layer or readout, or entering the T layer."""
        index, start = group[0]["index"], group[0]["clock"]
        if index == n_layers * repeats:
            for lane in group:
                lane["phase"] = "done"
            return
        layer = protocol.layers[index % n_layers]
        if isinstance(layer, RzLayer):
            for lane in group:
                lane["phase"] = "rz"
                lane["rz_start"] = start
                request(lane)
            return
        log: list[dict] = []
        catch_up(log, group, start)
        if isinstance(layer, CnotLayer):
            # Lanes outside the group sit still: they keep an identity order,
            # so only the group's blocks are placed and moved.
            order, next_order = list(range(n_total)), list(range(n_total))
            pairs, moved, sites = [], [], []
            for lane in group:
                base = lane["lane"] * n_blocks
                order[base : base + n_blocks] = [base + b for b in lane["order"]]
                next_order[base : base + n_blocks] = [base + b for b in layer.next_order]
                pairs += [(base + c, base + t) for c, t in layer.pairs]
                moved += [base + m for m in layer.moved]
                sites += [base + s for s in layer.sites]
            end = execute_cnot_layer(
                CnotLayer(tuple(pairs), tuple(moved), tuple(sites), tuple(next_order)),
                order=order,
                site_locations=site_locations,
                execution_log=log,
                start_time=start,
                calendar=aods,
                se_round=lambda time, blocks: static_round(log, time, blocks, group),
            )
            for lane in group:
                lane["order"] = list(layer.next_order)
            kind = "cnot"
        else:
            start = se.free(start, MEASURE_TIME)
            end = start + MEASURE_TIME
            se.occupy(start, end)
            log.append(
                build_event(
                    start_time=start,
                    end_time=end,
                    factories=[],
                    operation="measure",
                    aod_assignment=None,
                    targets=[
                        lane["lane"] * n_blocks + b for lane in group for b in layer.blocks
                    ],
                    move_vecs=None,
                )
            )
            kind = "measure"
        for lane in group:
            layers.append(
                {"kind": kind, "lane": lane["lane"], "start_time": start, "end_time": end,
                 "log": log if lane is group[0] else []}
            )  # fmt: skip
            lane["clock"] = end
            lane["index"] += 1
            if kind == "measure":
                lane["finishes"].append(end)
                lane["order"] = list(protocol.initial_order)
                for block in lane_blocks(lane):  # fresh patches
                    last_se[block] = end

    def groups(phase: str) -> list[list[dict]]:
        """Lanes in ``phase`` that move together: all of them in lockstep, one
        lane each otherwise."""
        members = [lane for lane in lanes if lane["phase"] == phase]
        if not members:
            return []
        return [members] if lane_sync else [[lane] for lane in members]

    def advance(limit: float) -> None:
        """Run every routed layer that starts before ``limit``."""
        while True:
            ready = [g for g in groups("clifford") if g[0]["clock"] < limit]
            if not ready:
                return
            step(min(ready, key=lambda g: g[0]["clock"]))

    def advance_until_a_lane_is_free() -> float | None:
        """Run routed layers in time order until a lane reaches a T layer."""
        while True:
            waiting = groups("clifford")
            if not waiting:
                return None
            group = min(waiting, key=lambda g: g[0]["clock"])
            step(group)
            if group[0]["phase"] == "rz":
                advance(group[0]["rz_start"])
                return group[0]["rz_start"]

    # ----------------------------------------------------------------- pool
    def absorb() -> None:
        """Relabel the new pool events by block."""
        nonlocal absorbed
        for event in pool_log[absorbed:]:
            if event["operation"] in ("RUS_success", "RUS_fail"):
                event["targets"] = [block_at_site[int(q)] for q in event["targets"]]
        absorbed = len(pool_log)

    def pool_moves(batches: list, time: float, move_type: str = "move") -> float:
        """Moves of resource patches (``execute_movement`` of the STAR backend,
        on the shared AOD calendar): every batch takes the earliest gap of an
        AOD that overlaps no SE epoch. Returns when the last batch ends."""
        timed = [
            (max(move_duration(x_q, y_q, x_f, y_f) for _, x_q, y_q, _, x_f, y_f in batch), i)
            for i, batch in enumerate(batches)
        ]
        if move_type == "move":
            timed.sort(reverse=True)  # longest first
        # Return moves that share a cell do not run in parallel.
        cell_done: dict[tuple[int, int], float] = {}
        end = time
        for duration, i in timed:
            batch = batches[i]
            earliest = time
            if move_type == "return_move":
                for _, x_q, y_q, _, x_f, y_f in batch:
                    for cell in ((x_f, y_f), (x_q, y_q)):
                        earliest = max(earliest, cell_done.get(cell, 0.0))
            aod, start = aods.book(earliest, duration)
            end = max(end, start + duration)
            pool_log.append(
                build_event(
                    start_time=start,
                    end_time=start + duration,
                    factories=[factory_id for _, _, _, factory_id, _, _ in batch],
                    operation=move_type,
                    aod_assignment=aod,
                    targets=None,
                    move_vecs=[
                        [f"({x_f},{y_f})", f"({x_q},{y_q})"]
                        for _, x_q, y_q, _, x_f, y_f in batch
                    ],
                )
            )
            if move_type == "return_move":
                for _, x_q, y_q, _, x_f, y_f in batch:
                    done = start + move_duration(x_f, y_f, x_q, y_q)
                    for cell in ((x_f, y_f), (x_q, y_q)):
                        cell_done[cell] = max(cell_done.get(cell, 0.0), done)
        return end

    def idle_patches() -> list:
        idle = pool.get_idle_factories()
        if static_owner is not None:
            idle = [
                p for p in idle
                if static_owner[p.id] in trackers and static_owner[p.id] not in direct
            ]  # fmt: skip
        return idle

    def uncovered_rotations(now: float) -> dict[int, QubitAngleTracker]:
        """Rotations that no held state can serve yet, factories in their T
        layer first."""
        held: dict[float, int] = {}
        for patch in pool.factories:
            if patch.state == FactoryState.WAIT_FOR_RUS:
                held[patch.angle] = held.get(patch.angle, 0) + 1
        uncovered = {}
        waiting_first = sorted(
            trackers, key=lambda q: (not in_t_layer(lanes[q // n_blocks], now), q)
        )
        for site in waiting_first:
            angle = trackers[site].target_angle
            if held.get(angle, 0) > 0:
                held[angle] -= 1
            else:
                uncovered[site] = trackers[site]
        return uncovered

    def preparation_tiers(now: float, patches: list) -> list[tuple[list, dict]]:
        """Which idle patches prepare for which rotations in a round.

        The STAR allocation divides the patches it is given over the rotations
        it is given, by demand, without looking at the states already held. It
        is therefore called on tiers:

        1. rotations of factories that are in their T layer and that no held
           state covers get the nearest patches, ``COVER_PER_ROTATION`` each
           (a preparation succeeds half of the time);
        2. the remaining patches prepare ahead, for the uncovered rotations of
           factories still in their CNOT layers, or spares when all is covered.
        """
        if static_owner is not None:
            return [(patches, trackers)]
        uncovered = uncovered_rotations(now)
        waiting = {
            q: t for q, t in uncovered.items() if in_t_layer(lanes[q // n_blocks], now)
        }
        ahead = {q: t for q, t in uncovered.items() if q not in waiting}
        if not waiting:
            return [(patches, ahead or trackers)]
        nearest = sorted(
            patches,
            key=lambda p: (
                min(move_duration(*site_locations[q], *p.location) for q in waiting),
                p.id,
            ),
        )
        count = min(len(patches), COVER_PER_ROTATION * len(waiting))
        tiers = [(nearest[:count], waiting)]
        if nearest[count:]:
            tiers.append((nearest[count:], ahead or waiting))
        return tiers

    def preempt(now: float) -> bool:
        """Discard held states to unblock a waiting factory.

        When every patch holds a state and a factory in its T layer still has
        an uncovered rotation, states that no waiting factory can use now
        (prepared ahead for a later T layer) are dropped, one per uncovered
        rotation, so their patches can prepare what is needed.
        """
        if static_owner is not None or idle_patches():
            return False
        waiting = [q for q in trackers if in_t_layer(lanes[q // n_blocks], now)]
        blocked = [q for q in uncovered_rotations(now) if q in waiting]
        usable = {trackers[q].target_angle for q in waiting}
        victims = [
            patch
            for patch in pool.factories
            if patch.state == FactoryState.WAIT_FOR_RUS and patch.angle not in usable
        ][: len(blocked)]
        for patch in victims:
            tracker = trackers.get(patch.qubit)
            if tracker is not None and any(f == patch.id for f, _ in tracker.factories):
                tracker.remove_factory(patch.id, patch.angle)
            pool.free_factory(patch.id)
        if victims:
            pool_log.append(
                build_event(
                    start_time=now,
                    end_time=now,
                    factories=[patch.id for patch in victims],
                    operation="discard",
                    aod_assignment=None,
                    targets=None,
                    move_vecs=None,
                )
            )
        return bool(victims)

    def run_round(now: float) -> float:
        """One preparation round on the idle patches; returns when it ends."""
        patches = idle_patches()
        # Direct injection: the lane patches with an open rotation prepare in
        # this round, and their whole layer follows its SE epochs.
        # A lane that already has all its states and waits for the others
        # (lockstep) keeps following them.
        seeding = direct_lanes(now) + [
            l for l in lanes if l["phase"] == "held" and is_direct(l["index"] - 1)
        ]
        seeds = direct_sites(now)
        companions = [block for lane in seeding for block in lane_blocks(lane)]
        if not merge_se:
            # Independent dispatch: lane rounds that fall due while this round
            # runs are queued as their own epochs, ahead of it.
            catch_up(
                pool_log,
                [l for l in lanes if l["phase"] in ("rz", "held") and l not in seeding],
                now + round_span,
            )
        time = now
        for _ in range(star_cfg.TMR_P):
            for patch in patches:
                patch.set_pre_tmr_state()
            time = dynamic_round(time, patches, companions)
        # The injection is not an SE operation: it waits for a gap between
        # the epochs.
        time = se.free(time, 1)
        se.occupy(time, time + 1)
        for subset, rotations in preparation_tiers(now, patches) if patches else []:
            schedule_tmr_round(
                pool,
                rotations,
                site_locations,
                code_distance=code_distance,
                tmr_assignment_method="matching",
                factories_list=[p.id for p in subset],
                prepare_lookahead_angles=False,
                static_owner=static_owner,
            )
        if patches:
            pool_log.append(
                build_event(
                    start_time=time,
                    end_time=time + 1,
                    factories=[p.id for p in patches],
                    operation="Rz",
                    aod_assignment=None,
                    targets=[p.angle for p in patches],
                    move_vecs=None,
                )
            )
        if seeds:
            pool_log.append(
                build_event(
                    start_time=time,
                    end_time=time + 1,
                    factories=[],
                    operation="Rz_q",
                    aod_assignment=None,
                    targets=[block_at_site[site] for site in seeds],
                    move_vecs=None,
                )
            )
        time += 1
        for _ in range(star_cfg.TMR_Q):
            time = dynamic_round(time, patches, companions)
        if patches:
            ids = [p.id for p in patches]
            simulate_TMR_preparation(pool, rng, ids)
            update_factory_states_post_tmr(patches, pool, trackers)
            write_tmr_result_log(pool, time, pool_log, ids)
        if seeds:
            success = (
                star_cfg.TMR_SUCCESS_RATE_OVERRIDE
                if star_cfg.TMR_SUCCESS_RATE_OVERRIDE is not None
                else calculate_success_rate(ANGLE_T, code_distance)
            )
            failed = [site for site in seeds if not rng.random() < success]
            for site in seeds:
                if site not in failed:
                    close_direct(site, time)
            if failed:
                pool_log.append(
                    build_event(
                        start_time=time,
                        end_time=time,
                        factories=[],
                        operation="TMR_fail_q",
                        aod_assignment=None,
                        targets=[block_at_site[site] for site in failed],
                        move_vecs=None,
                    )
                )
        return time

    def move_in_sites(now: float) -> list[int]:
        """Open direct-injection sites whose factories can be completed now.

        Held T states are moved in only when they fill every open site of a
        direct-injection layer, so that the factories leave for their CNOT
        layers as soon as the moves end: all factories in that layer together
        in lockstep, otherwise the factories that can be completed (fewest open
        sites first)."""
        sites = direct_sites(now)
        held = sum(
            patch.state == FactoryState.WAIT_FOR_RUS and _is_t(patch.angle)
            for patch in pool.factories
        )
        if lane_sync:
            return sites if len(sites) <= held else []
        by_lane: dict[int, list[int]] = {}
        for site in sites:
            by_lane.setdefault(site // n_blocks, []).append(site)
        chosen: list[int] = []
        for _, lane_sites in sorted(by_lane.items(), key=lambda kv: (len(kv[1]), kv[0])):
            if len(lane_sites) <= held:
                chosen += lane_sites
                held -= len(lane_sites)
        return sorted(chosen)

    def run_move_ins(now: float) -> float | None:
        """Direct injection from the pool: T states held by resource patches
        move onto open lane sites and become the lane patches. Only the move
        in is charged. Returns when the moves end (no SE round and no
        preparation starts before), or ``None`` when nothing moved."""
        if static_owner is not None:
            return None
        sites = move_in_sites(now)
        if not sites:
            return None
        others = [
            site for site, tracker in trackers.items()
            if site not in sites and not tracker.waiting_for_rus
        ]  # fmt: skip
        for site in others:
            trackers[site].waiting_for_rus = True
        pairs, batches = rus_teleportation(
            trackers,
            pool,
            site_locations,
            consider_skip_rus=0,
            n_aods=n_aods,
            total_qubits=len(sites),
        )
        for site in others:
            trackers[site].waiting_for_rus = False
        if not pairs or not batches:
            return None
        arrival = pool_moves(batches, now)
        blocks = [block_at_site[site] for site, _ in pairs]
        pool_log.append(
            build_event(
                start_time=arrival,
                end_time=arrival,
                factories=[patch for _, patch in pairs],
                operation="move_in",
                aod_assignment=None,
                targets=blocks,
                move_vecs=None,
            )
        )
        pool.free_factories([patch for _, patch in pairs])
        for (site, _), block in zip(pairs, blocks):
            close_direct(site, arrival)
            last_se[block] = arrival
        absorb()
        return arrival

    def run_teleports(now: float) -> float | None:
        """Teleport the ready states to lanes in a T layer; returns when the
        resource patches are back, or ``None`` when nothing was teleported."""
        time, back_at = now, None
        while True:
            held = [
                site
                for site, tracker in trackers.items()
                if (site in direct or not in_t_layer(lanes[site // n_blocks], time))
                and not tracker.waiting_for_rus
            ]
            for site in held:
                trackers[site].waiting_for_rus = True
            pairs, batches = rus_teleportation(
                trackers,
                pool,
                site_locations,
                consider_skip_rus=0,
                n_aods=n_aods,
                total_qubits=len(trackers),
                static_owner=static_owner,
                static_routing=static_schedule,
            )
            for site in held:
                trackers[site].waiting_for_rus = False
            if not pairs or not batches:
                return back_at
            gate = pool_moves(batches, time)
            blocks = [block_at_site[site] for site, _ in pairs]
            pool_log.append(
                build_event(
                    start_time=gate,
                    end_time=gate,
                    factories=[patch for _, patch in pairs],
                    operation="CNOT",
                    aod_assignment=None,
                    targets=blocks,
                    move_vecs=None,
                )
            )
            outcomes = simulate_RUS_injection(pairs, pool, rng)
            write_rus_result_log(pairs, outcomes, gate, pool_log)
            back = rus_post_teleportation(
                batches, pool, trivial_return=trivial_return, decompose_move=decompose_move
            )
            logged = len(pool_log)
            update_qubit_state_per_teleportation(
                pairs, outcomes, trackers, pool_log, gate, aod_id=0
            )
            s_events = [e for e in pool_log[logged:] if e["operation"] == "S"]
            for event in s_events:
                # Transversal S correction: a bare gate on the lane patch,
                # applied after the SE round of the teleportation and followed
                # by an SE round of its own (one more QEC cycle, below).
                event["aod_assignment"] = None
                event["targets"] = [block_at_site[int(q)] for q in event["targets"]]
            back_at = pool_moves(back, gate, "return_move")
            pool.free_factories([patch for _, patch in pairs])
            absorb()
            # The lane patches owe an SE round once the resource patches left.
            own = [lanes[i] for i in sorted({site // n_blocks for site, _ in pairs})]
            time = static_round(pool_log, back_at, blocks, own)
            for site, _ in pairs:
                site_free[site] = time
            corrected = {block for event in s_events for block in event["targets"]}
            if corrected:
                for event in s_events:
                    event["start_time"] = event["end_time"] = time
                done = static_round(pool_log, time, sorted(corrected), own)
                for site, _ in pairs:
                    if block_at_site[site] in corrected:
                        site_free[site] = done

    def finish_t_layers() -> bool:
        """Lanes whose rotations are done leave their T layer."""
        finished = False
        for lane in lanes:
            sites = lane_blocks(lane)
            if lane["phase"] != "rz" or any(site in trackers for site in sites):
                continue
            done = max([lane["rz_start"]] + [site_free[site] for site in sites])
            layers.append(
                {"kind": "rz", "lane": lane["lane"], "start_time": lane["rz_start"],
                 "end_time": done, "log": []}
            )  # fmt: skip
            lane["clock"] = done
            lane["index"] += 1
            lane["phase"] = "held"
            if prepare_ahead:
                request(lane)
            finished = True
        held = [lane for lane in lanes if lane["phase"] == "held"]
        if held and not (lane_sync and any(l["phase"] == "rz" for l in lanes)):
            together = max(lane["clock"] for lane in held)
            for lane in held:
                lane["phase"] = "clifford"
                if lane_sync:
                    lane["clock"] = together
        return finished

    for group in groups("clifford"):  # bring every lane to its first T layer
        if prepare_ahead:
            for lane in group:
                request(lane)
        while group[0]["phase"] == "clifford":
            step(group)

    now = 0.0
    for _ in range(_MAX_ITERATIONS):
        if all(lane["phase"] == "done" for lane in lanes):
            break
        progressed = preempt(now)
        # 0. Held states go straight onto the sites of a direct-injection
        #    layer, before the lane patches spend a round preparing in place.
        arrival = run_move_ins(now)
        if arrival is not None:
            now = max(now, arrival)
            finish_t_layers()
            progressed = True

        # 1. One preparation round on the idle patches. A round is not started
        #    when a factory with open rotations reaches its T layer before the
        #    round would end (its ready states are teleported first), unless
        #    another factory is in its T layer and waiting on this round.
        if trackers and (idle_patches() or direct_sites(now)):
            waited_on = any(in_t_layer(lanes[site // n_blocks], now) for site in trackers)
            # The routed layers that start before the round would end are laid
            # out first: SE is machine-wide, so the round takes its epochs in
            # the gaps their moves leave (and, with merged SE, shares the
            # epochs they owe).
            advance(now + round_span)
            arriving = [
                lane["rz_start"]
                for lane in lanes
                if lane["phase"] == "rz"
                and now + _EPS < lane["rz_start"] < now + round_span
            ]
            if arriving and not waited_on:
                now = min(arriving)
            else:
                now = run_round(now)
            progressed = True
        else:
            advance(now)

        # 2. Hand over what is ready to the factories that are in a T layer:
        #    move-ins for a direct-injection layer, teleportations otherwise.
        arrival = run_move_ins(now)
        if arrival is not None:
            now = max(now, arrival)
            progressed = True
        back_at = run_teleports(now)
        if back_at is not None:
            now = back_at
            progressed = True
        # 3. A factory whose rotations are all done moves on.
        progressed = finish_t_layers() or progressed

        if static_owner is not None:
            release_stale_static_factories(pool, trackers, static_owner)
        else:
            adopt_orphans()
            release_useless_factories(pool, trackers)
            reassign_factories(pool, trackers, site_locations)
        absorb()

        if progressed or (trackers and (idle_patches() or direct_sites(now))):
            continue
        # Nothing to prepare and nothing to teleport: wait for a factory.
        arrival = advance_until_a_lane_is_free()
        if arrival is None:
            if all(lane["phase"] == "done" for lane in lanes):
                break
            raise RuntimeError(
                f"factories are stalled at t={now}: "
                f"{[(l['phase'], l['index'], l['clock']) for l in lanes]}"
            )
        now = max(now, arrival)
    else:  # pragma: no cover
        raise RuntimeError(
            f"factories did not finish (t={now}): "
            f"lanes={[(l['phase'], l['index'], l['clock'], l['rz_start']) for l in lanes]}, "
            f"trackers={trackers}, "
            f"patches={[(p.id, p.state.name, p.angle, p.qubit) for p in pool.factories]}"
        )

    total = max(lane["clock"] for lane in lanes)
    pool_log.sort(key=lambda event: event["start_time"])
    layers.append({"kind": "pool", "start_time": 0.0, "end_time": total, "log": pool_log})
    return layers, _profile(layers, lanes, total, n_blocks, n_patches)


# --------------------------------------------------------------------- profile
def _busy(log: list[dict], *operations: str) -> float:
    return merge_execution_intervals(
        [(e["start_time"], e["end_time"]) for e in log if e["operation"] in operations]
    )


def _is_t(angle: float) -> bool:
    return abs(abs(angle) - ANGLE_T) < 1e-6


def _profile(layers, lanes, total, n_blocks, n_patches) -> dict:
    n_lanes = len(lanes)
    pool = next(l["log"] for l in layers if l["kind"] == "pool")
    pool = [e for e in pool if e["start_time"] <= total + _EPS]
    routed = [e for l in layers if l["kind"] == "cnot" for e in l["log"]]
    span = lambda kind: sum(  # noqa: E731
        l["end_time"] - l["start_time"] for l in layers if l["kind"] == kind
    )
    finishes = [lane["finishes"] for lane in lanes]
    first = [times[0] for times in finishes]
    n_outputs = sum(len(times) for times in finishes)
    # Steady state: time between consecutive outputs of a factory, without the
    # cold start of the first attempt.
    intervals = [b - a for times in finishes for a, b in zip(times, times[1:])]
    cycle = sum(intervals) / len(intervals) if intervals else sum(first) / n_lanes
    footprint = n_lanes * n_blocks + n_patches
    prepared = [a for e in pool if e["operation"] == "Rz" for a in e["targets"]]
    epochs = {
        round(e["start_time"], 9)
        for l in layers
        for e in l["log"]
        if e["operation"] in ("SE", "SE_q")
    }
    return {
        "total_time": total,
        "mean_lane_time": sum(first) / n_lanes,
        # Average T production time: the time a factory takes per T state it
        # delivers (its last delivery / its number of deliveries), averaged
        # over the factories.
        "mean_production_time": sum(t[-1] / len(t) for t in finishes) / n_lanes,
        "n_lanes": n_lanes,
        "n_outputs": n_outputs,
        "footprint": footprint,
        "cycles_per_attempt": cycle,
        # Output T states per QEC cycle, and patch-cycles per output T state.
        "throughput": n_lanes / cycle,
        "spacetime_per_output": footprint * cycle / n_lanes,
        "lane_times": finishes,
        # Per-factory averages over the whole run.
        "rz_layer_time": span("rz") / n_lanes,
        "cnot_layer_time": span("cnot") / n_lanes,
        "measure_time": span("measure") / n_lanes,
        # Busy time of each kind of work (parallel events counted once).
        "preparation_time": _busy(pool, "SE", "Rz"),
        "magic_move_time": _busy(pool, "move"),
        "magic_return_move_time": _busy(pool, "return_move"),
        "routed_move_time": _busy(routed, "move", "return_move"),
        "n_se_epochs": len(epochs),
        "n_preparation_attempts": len(prepared),
        "n_t_preparations": sum(_is_t(a) for a in prepared),
        "n_s_preparations": sum(not _is_t(a) for a in prepared),
        "n_discarded_states": sum(
            len(e["factories"]) for e in pool if e["operation"] == "discard"
        ),
        # Direct injection: preparations on lane patches, and states moved in.
        "n_direct_preparations": sum(
            len(e["targets"]) for e in pool if e["operation"] == "Rz_q"
        ),
        "n_move_ins": sum(len(e["targets"]) for e in pool if e["operation"] == "move_in"),
        "n_s_corrections": sum(len(e["targets"]) for e in pool if e["operation"] == "S"),
        "n_teleportations": sum(
            len(e["factories"]) for e in pool if e["operation"] == "CNOT"
        ),
        "n_logical_se": sum(
            len(e["targets"]) for l in layers for e in l["log"] if e["operation"] == "SE_q"
        ),
    }


# ----------------------------------------------------------- theoretical bound
def theoretical_bound(
    protocol: DistillationProtocol,
    n_factories: int,
    n_resource_patches: int,
    *,
    preparation_success: float,
    teleportation_success: float,
    s_correction_via_resource: bool = False,
) -> dict:
    """Ideal space-time cost of one output T state for a machine.

    No movement, no waiting, no discarded state; preparation is treated as a
    steady flow of ``1 / c`` states per patch per QEC cycle, with
    ``c = TMR_PREPARATION_TIME / p_prep`` patch-cycles per state. Per attempt
    of one factory:

    * ``D`` rotations are direct injections (a ``PrepareT`` layer that opens
      the protocol) and ``M`` are teleported; ``N = D + M``.
    * **Circuit.** With every state ready on time, each CNOT layer and each
      teleported T layer takes its SE round and the readout takes
      ``MEASURE_TIME``. A teleported T layer of ``k`` rotations takes a second
      SE round when at least one rotation needs the S correction, that is,
      with probability ``1 - p_tel ** k``; ``C`` is the expected total. A
      direct-injection layer takes no time of its own and needs no correction.
    * **Generation.** The ``R`` resource patches prepare all the time. The
      ``D`` lane patches of a factory can prepare too, but only in the window
      ``w`` before their circuit starts, and each of them is worth at most one
      state per attempt (``w <= c``). An attempt of the ``n`` factories that
      takes ``T`` cycles therefore needs ``T >= w + C`` and
      ``R T + n D w >= n N c``.

    The bound is the smallest such ``T``::

        T = C                          if n N c <= R C        (circuit-limited)
        T = n (N c + D C) / (R + n D)  if the window w = T - C is at most c
        T = n M c / R                  otherwise (the lanes supply all D)

    Without direct injection (``D = 0``) this is ``max(C, n N c / R)``.

    With ``s_correction_via_resource`` a failed teleportation also consumes
    one more state (``1 + (1 - p_tel)`` states per teleported rotation).

    The space-time cost per output is ``footprint * T / n``.
    """
    p_prep, p_tel = preparation_success, teleportation_success
    states = 1 + (1 - p_tel) if s_correction_via_resource else 1
    cost = star_cfg.TMR_PREPARATION_TIME / p_prep
    n, R = n_factories, n_resource_patches
    direct, teleported, circuit = 0, 0.0, 0.0
    for index, layer in enumerate(protocol.layers):
        if isinstance(layer, CnotLayer):
            circuit += star_cfg.SE_TIME
        elif isinstance(layer, RzLayer):
            if index == 0 and layer.source == "PrepareT":
                direct += len(layer.blocks)
                continue
            teleported += len(layer.blocks) * states
            rounds = 2 - p_tel ** len(layer.blocks)
            circuit += star_cfg.SE_TIME * rounds
        else:
            circuit += MEASURE_TIME
    demand = n * (direct + teleported) * cost  # patch-cycles per attempt round
    if demand <= R * circuit:
        cycle, window, regime = circuit, 0.0, "circuit"
    else:
        window = (demand - R * circuit) / (R + n * direct)
        if window <= cost:
            cycle, regime = window + circuit, "generation (lanes and pool)"
        else:
            cycle, window, regime = n * teleported * cost / R, cost, "generation (pool)"
    footprint = n * protocol.n_blocks + R
    return {
        "footprint": footprint,
        "n_direct_rotations": direct,
        "n_teleported_rotations": protocol.n_rotations - direct,
        "generation_limit": cycle if regime != "circuit" else demand / R,
        "circuit_limit": circuit,
        "lane_preparation_window": window,
        "regime": regime,
        "cycles_per_attempt": cycle,
        "throughput": n / cycle,
        "spacetime_per_output": footprint * cycle / n,
        "patch_cycles_of_generation_per_output": (direct + teleported) * cost,
    }
