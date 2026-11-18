"""Row-first (routing-aware) matching of ready resources to waiting qubits.

A plain minimum-distance matching ignores how the matches are routed. An AOD
batch can only carry matches that share the same (factory row, qubit row) pair
and keep their left-to-right order, so a distance-only matching that scatters
the matches over many row pairs needs many batches.

``row_first_matching`` builds the matching from whole rows instead:

1. Row level. Repeatedly pick the (factory row, qubit row) pair that serves the
   most teleportations per unit of move time and commit as many matches to it
   as both rows still allow.
2. Inside a row pair. Match factories and qubits in left-to-right order (an
   order-preserving alignment minimizing the horizontal displacement), so the
   matches never cross and the whole row pair moves as one batch.

The matching has the same size as the distance-only one (every qubit is served
while resources remain); only the choice of pairs differs.
"""

from __future__ import annotations

from src.ds import move_duration

# How the real-time compiler matches ready resources to waiting qubits:
#   "routing_aware" (default)  build both matchings below, route both, and keep
#                              the one whose forward moves need less AOD time
#   "row_first"                always the row-first matching
#   "distance"                 minimum summed move latency only
METHODS = ("routing_aware", "row_first", "distance")
_METHOD = {"teleport_assignment": "routing_aware", "return_assignment": "resolve"}

# How the optimized return move picks where each resource goes back to:
#   "resolve" (default)  re-match the resources to the vacated spots by distance
#   "keep"               every resource returns to the spot it left (the forward
#                        matching reversed); only the batching is redone, and the
#                        replayed forward batches are kept if they need less AOD time
RETURN_METHODS = ("resolve", "keep")


def set_return_assignment(method: str = "resolve") -> None:
    """Select how the optimized return move assigns return locations."""
    if method not in RETURN_METHODS:
        raise ValueError(f"unknown return assignment method: {method}")
    _METHOD["return_assignment"] = method


def get_return_assignment() -> str:
    return _METHOD["return_assignment"]


def set_teleport_assignment(method: str = "routing_aware") -> None:
    """Select how the real-time compiler matches ready resources to qubits."""
    if method not in METHODS:
        raise ValueError(f"unknown teleport assignment method: {method}")
    _METHOD["teleport_assignment"] = method


def candidate_methods() -> tuple[str, ...]:
    """Matchings to build for the active method."""
    method = _METHOD["teleport_assignment"]
    return ("distance", "row_first") if method == "routing_aware" else (method,)


def forward_move_cost(routing_batches, n_aods: int) -> tuple[float, float, int]:
    """AOD time of a set of forward-move batches.

    Each batch lasts as long as its longest move; batches are spread over the
    AODs longest first, as the executor does. Returns ``(makespan, summed
    batch time, number of batches)`` for lexicographic comparison.
    """
    durations = sorted(
        (
            max(move_duration(x_q, y_q, x_f, y_f) for _, x_q, y_q, _, x_f, y_f in batch)
            for batch in routing_batches
        ),
        reverse=True,
    )
    loads = [0.0] * max(1, n_aods)
    for d in durations:
        loads[loads.index(min(loads))] += d
    return (max(loads), sum(durations), len(durations))


def pick_routed_candidate(candidates, n_aods: int):
    """Among ``(pairs, routing_batches)`` candidates keep the one serving the
    most qubits and, among those, needing the least AOD time."""
    best = None
    for pairs, batches in candidates:
        key = (-len(pairs), *forward_move_cost(batches, n_aods))
        if best is None or key < best[0]:
            best = (key, pairs, batches)
    return (best[1], best[2]) if best else ([], [])


def get_teleport_assignment() -> str:
    return _METHOD["teleport_assignment"]


def _ordered_alignment(
    fac: list[tuple[int, int]], qub: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Order-preserving matching of ``min(len)`` items minimizing sum |dx|.

    ``fac`` / ``qub`` are ``(x, id)`` lists sorted by ``x``. Returns
    ``(qubit_id, factory_id)`` pairs.
    """
    swap = len(fac) > len(qub)
    short, long_ = (qub, fac) if swap else (fac, qub)
    n, m = len(short), len(long_)
    inf = float("inf")
    # cost[i][j]: best cost matching the first i short items within the first j long items
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    for j in range(m + 1):
        cost[0][j] = 0.0
    for i in range(1, n + 1):
        for j in range(i, m - (n - i) + 1):
            take = cost[i - 1][j - 1] + abs(short[i - 1][0] - long_[j - 1][0])
            cost[i][j] = min(take, cost[i][j - 1])
    pairs = []
    i, j = n, m
    while i > 0:
        take = cost[i - 1][j - 1] + abs(short[i - 1][0] - long_[j - 1][0])
        if j > i and cost[i][j - 1] <= take:
            j -= 1
            continue
        s, l = short[i - 1][1], long_[j - 1][1]
        pairs.append((s, l) if swap else (l, s))
        i, j = i - 1, j - 1
    return pairs


def row_first_matching(
    qubit_locations: dict[int, tuple[int, int]],
    factory_locations: dict[int, tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return ``(qubit_id, factory_id)`` pairs; see the module docstring."""
    fac_rows: dict[int, list[tuple[int, int]]] = {}
    for f, (x, y) in factory_locations.items():
        fac_rows.setdefault(y, []).append((x, f))
    qub_rows: dict[int, list[tuple[int, int]]] = {}
    for q, (x, y) in qubit_locations.items():
        qub_rows.setdefault(y, []).append((x, q))
    for rows in (fac_rows, qub_rows):
        for items in rows.values():
            items.sort()

    one_step = move_duration(0, 0, 1, 0)
    pairs: list[tuple[int, int]] = []
    while fac_rows and qub_rows:
        best = None
        for y_f, fac in fac_rows.items():
            for y_q, qub in qub_rows.items():
                served = min(len(fac), len(qub))
                move_time = move_duration(0, y_f, 0, y_q) + one_step
                key = (-served / move_time, move_time, y_f, y_q)
                if best is None or key < best[0]:
                    best = (key, y_f, y_q)
        _, y_f, y_q = best
        matched = _ordered_alignment(fac_rows[y_f], qub_rows[y_q])
        pairs.extend(matched)
        used_q = {q for q, _ in matched}
        used_f = {f for _, f in matched}
        fac_rows[y_f] = [it for it in fac_rows[y_f] if it[1] not in used_f]
        qub_rows[y_q] = [it for it in qub_rows[y_q] if it[1] not in used_q]
        if not fac_rows[y_f]:
            del fac_rows[y_f]
        if not qub_rows[y_q]:
            del qub_rows[y_q]
    return pairs
