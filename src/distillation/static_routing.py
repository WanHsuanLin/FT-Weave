"""Static routing of a protocol CNOT layer on the lane.

Nothing is solved here: which block moves, where the pair interacts and where
every block ends up are all read from the protocol (``CnotLayer``). This module
only turns that solution into timed AOD moves:

1. approach  - every moved operand travels to its interaction site;
2. CNOT      - one transversal CNOT round (it carries a syndrome extraction);
3. separate  - every block that is not on its next site travels there directly.

Moves of one step share an AOD when they keep the relative order of their
columns and rows (an AOD cannot cross or merge its tones); otherwise the step
is split into several AOD batches, which run in parallel on free AODs.
"""

from __future__ import annotations

from src.ds import move_duration
from src.execution_log.event_helpers import build_event

from .protocol import CnotLayer

Location = tuple[int, int]
Move = tuple[int, Location, Location]  # (block, source, destination)


class AodCalendar:
    """Busy intervals of every AOD, for scheduling moves out of time order.

    Lanes that run asynchronously book their routed moves in the gaps left by
    the moves already on the calendar (teleportation moves of the shared
    resource pool, routed moves of the other lanes).
    """

    def __init__(self, n_aods: int, machine=None) -> None:
        self.busy: list[list[tuple[float, float]]] = [[] for _ in range(n_aods)]
        #: Optional machine calendar (``free(earliest, duration)`` and
        #: ``occupy(start, end)``): a move never overlaps a syndrome-extraction
        #: epoch, which is a machine-wide operation.
        self.machine = machine

    def add(self, aod: int, start: float, end: float) -> None:
        if end > start:
            self.busy[aod].append((start, end))

    def _earliest(self, aod: int, earliest: float, duration: float) -> float:
        start = earliest
        for b0, b1 in sorted(self.busy[aod]):
            if b1 <= start + 1e-12:
                continue
            if b0 >= start + duration - 1e-12:
                break
            start = b1
        if self.machine is not None:
            clear = self.machine.free(start, duration)
            if clear > start + 1e-12:
                return self._earliest(aod, clear, duration)
        return start

    def book(self, earliest: float, duration: float) -> tuple[int, float]:
        """Reserve the earliest gap of ``duration``; returns (aod, start)."""
        start, aod = min(
            (self._earliest(i, earliest, duration), i) for i in range(len(self.busy))
        )
        self.add(aod, start, start + duration)
        if self.machine is not None:
            self.machine.occupy(start, start + duration)
        return aod, start

    def last_end(self, aod: int) -> float:
        return max((end for _, end in self.busy[aod]), default=0.0)


def _sign(v: float) -> int:
    return (v > 0) - (v < 0)


def _aod_compatible(a: Move, b: Move) -> bool:
    """Whether one AOD can carry both moves (tone order is preserved)."""
    (_, (ax0, ay0), (ax1, ay1)), (_, (bx0, by0), (bx1, by1)) = a, b
    return _sign(ax0 - bx0) == _sign(ax1 - bx1) and _sign(ay0 - by0) == _sign(
        ay1 - by1
    )


def batch_moves(moves: list[Move]) -> list[list[Move]]:
    """First-fit partition of ``moves`` into AOD-compatible batches."""
    batches: list[list[Move]] = []
    for move in moves:
        for batch in batches:
            if all(_aod_compatible(move, other) for other in batch):
                batch.append(move)
                break
        else:
            batches.append([move])
    return batches


def execute_static_moves(
    moves: list[Move],
    execution_log: list[dict],
    start_time: float,
    aod_free: list[float],
    operation: str,
    calendar: AodCalendar | None = None,
) -> float:
    """Write the AOD batches of one step and return the time the step ends.

    A batch waits for every earlier batch of the step that touches one of its
    cells, so a block never arrives on a site before the previous occupant has
    left it. Batches with no cell in common run in parallel on free AODs.
    """
    end_time = start_time
    cell_done: dict[Location, float] = {}
    # Departures first: a batch goes before the batches that arrive on the
    # sites it vacates. A swap has no such order and keeps the listed one (the
    # second block is lifted while the first one passes).
    pending = batch_moves(moves)
    ordered: list[list[Move]] = []
    while pending:
        for batch in pending:
            others = {src for b in pending if b is not batch for _, src, _ in b}
            if not any(dst in others for _, _, dst in batch):
                break
        else:
            batch = pending[0]
        pending.remove(batch)
        ordered.append(batch)
    for batch in ordered:
        duration = max(move_duration(*src, *dst) for _, src, dst in batch)
        cells = [cell for _, src, dst in batch for cell in (src, dst)]
        earliest = max([start_time] + [cell_done.get(c, 0.0) for c in cells])
        if calendar is not None:
            aod, start = calendar.book(earliest, duration)
        else:
            aod = min(range(len(aod_free)), key=lambda i: aod_free[i])
            start = max(earliest, aod_free[aod])
            aod_free[aod] = start + duration
        for cell in cells:
            cell_done[cell] = start + duration
        end_time = max(end_time, start + duration)
        execution_log.append(
            build_event(
                start_time=start,
                end_time=start + duration,
                factories=[],
                operation=operation,
                aod_assignment=aod,
                targets=[block for block, _, _ in batch],
                move_vecs=[
                    [f"({src[0]},{src[1]})", f"({dst[0]},{dst[1]})"]
                    for _, src, dst in batch
                ],
            )
        )
    return end_time


def execute_cnot_layer(
    layer: CnotLayer,
    *,
    order: list[int],
    site_locations: list[Location],
    execution_log: list[dict],
    start_time: float,
    calendar: AodCalendar,
    se_round,
) -> float:
    """Run one statically routed CNOT layer; returns its end time.

    ``order[s]`` is the block on lane site ``s`` when the layer starts. The
    caller adopts ``layer.next_order`` afterwards. Moves are booked in the free
    gaps of the shared AOD ``calendar``. The CNOT is a bare gate;
    ``se_round(time, blocks)`` schedules the SE round its operands owe and
    returns the time that round ends, after which the blocks separate.
    """
    location = {block: site_locations[site] for site, block in enumerate(order)}

    approach: list[Move] = []
    for mover, site in zip(layer.moved, layer.sites):
        approach.append((mover, location[mover], site_locations[site]))
        location[mover] = site_locations[site]
    now = execute_static_moves(approach, execution_log, start_time, [], "move", calendar)

    execution_log.append(
        build_event(
            start_time=now,
            end_time=now,
            factories=[],
            operation="CNOT",
            aod_assignment=None,
            targets=list(layer.pairs),
            move_vecs=None,
        )
    )
    now = se_round(now, [b for pair in layer.pairs for b in pair])

    separate: list[Move] = []
    for site, block in enumerate(layer.next_order):
        if location[block] != site_locations[site]:
            separate.append((block, location[block], site_locations[site]))
    return execute_static_moves(
        separate, execution_log, now, [], "return_move", calendar
    )
