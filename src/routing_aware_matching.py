"""Routing-aware matching of ready resources to waiting qubits.

The teleportation assignment is one minimum-weight matching per resource class
(rotation angle for STAR, all completed states for cultivation) followed by a
routing-aware refinement.

1. Matching cost. A plain minimum-distance matching is degenerate: when the
   factories lie on one side of the qubits every matching has the same summed
   row distance, and the solver returns an arbitrary one. The edge weight
   therefore adds a small quadratic penalty,

       w(f, q) = t_move(f, q) + EPSILON * (dx^2 + dy^2),

   which among equally short matchings prefers the one that spreads the
   displacement evenly (no crossings, no single very long move).

2. Refinement. An AOD batch carries the matches that share one (factory row,
   qubit row) pair, and lasts as long as its longest move. The forward AOD time
   of a matching is therefore estimated, without routing, as

       T_est(M) = sum over the row pairs used by M of the longest move in it.

   T_est only drops when the longest moves of a row pair all leave it, and the
   moves of a row pair are almost always equally long, so in practice when a
   row pair is emptied. ``refine_matching`` therefore visits the row pairs,
   fewest longest moves first, and tries to move every longest move of a row
   pair into another row pair in use: by (a) swapping its factory with another
   match of the resource class, (b) serving a waiting qubit that was left out,
   or (c) using a ready factory that was left out. Among the exchanges of a
   move the one that lengthens the other row pairs least is taken; the moves
   of a row pair are committed together when T_est has dropped and undone
   otherwise. Row pairs with more than REFINE_MAX_GROUP longest moves are
   skipped and at most REFINE_SWEEPS sweeps are made, which bounds the work.
   Finally the matches of each row pair are re-paired in left-to-right order so
   that they do not cross. The result is routed once.

   ``refine_matching_pairwise`` (method "pairwise") is the exhaustive variant
   used before: it sweeps over all pairs of matches and keeps single exchanges
   that lower T_est, fill row pairs more, or shorten the summed move time. It
   finds slightly better matchings on the separate-region layout at two to
   four times the latency.
"""

from __future__ import annotations

from src.ds import move_duration

# How the real-time compiler matches ready resources to waiting qubits:
#   "refined" (default)  quadratic-penalty matching followed by the row-pair
#                        refinement (``refine_matching``)
#   "pairwise"           quadratic-penalty matching followed by the exhaustive
#                        pairwise refinement (``refine_matching_pairwise``)
#   "quadratic"          quadratic-penalty matching only
#   "distance"           minimum summed move latency only
METHODS = ("refined", "pairwise", "quadratic", "distance")
_METHOD = {"teleport_assignment": "refined", "return_assignment": "resolve"}

# Weight of the quadratic displacement penalty in the matching cost.
EPSILON = 1e-3
# Maximum number of sweeps over all exchanges in the pairwise refinement.
PAIRWISE_PASSES = 3
# Row-pair refinement: largest group of longest moves it tries to relocate, and
# maximum number of sweeps over the row pairs.
REFINE_MAX_GROUP = 4
REFINE_SWEEPS = 2
_TOL = 1e-9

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


def set_teleport_assignment(method: str = "refined") -> None:
    """Select how the real-time compiler matches ready resources to qubits."""
    if method not in METHODS:
        raise ValueError(f"unknown teleport assignment method: {method}")
    _METHOD["teleport_assignment"] = method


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


def get_teleport_assignment() -> str:
    return _METHOD["teleport_assignment"]


def matching_cost(x_q, y_q, x_f, y_f, method: str | None = None) -> float:
    """Edge weight of the teleportation matching for the active method."""
    method = _METHOD["teleport_assignment"] if method is None else method
    cost = move_duration(x_q, y_q, x_f, y_f)
    if method != "distance":
        cost += EPSILON * ((x_q - x_f) ** 2 + (y_q - y_f) ** 2)
    return cost


def estimated_forward_time(pairs, qubit_loc, factory_loc) -> float:
    """T_est: summed longest move over the (factory row, qubit row) pairs used."""
    longest: dict[tuple[int, int], float] = {}
    for q, f in pairs:
        key = (factory_loc[f][1], qubit_loc[q][1])
        d = move_duration(*qubit_loc[q], *factory_loc[f])
        if d > longest.get(key, -1.0):
            longest[key] = d
    return sum(longest.values())


def refine_matching_pairwise(
    pairs,
    classes,
    qubit_loc,
    factory_loc,
    spare_qubits,
    spare_factories,
    qubit_rank=None,
    passes: int = PAIRWISE_PASSES,
):
    """Exhaustive pairwise refinement of a matching (see the module docstring).

    ``pairs`` is a list of ``(qubit, factory)``; ``classes[i]`` is the resource
    class of ``pairs[i]``. ``spare_qubits[c]`` / ``spare_factories[c]`` list the
    waiting qubits and ready factories of class ``c`` left out of the matching.
    With ``qubit_rank`` a matched qubit is only replaced by a spare one of equal
    or lower rank value (cultivation: not less critical). Returns the new pairs
    in the same order and classes.
    """
    cur = [[q, f] for q, f in pairs]
    spare_q = {c: list(v) for c, v in spare_qubits.items()}
    spare_f = {c: list(v) for c, v in spare_factories.items()}

    def row_pair(q, f):
        return (factory_loc[f][1], qubit_loc[q][1])

    def dur(q, f):
        return move_duration(*qubit_loc[q], *factory_loc[f])

    rows: dict[tuple[int, int], list[float]] = {}
    for q, f in cur:
        rows.setdefault(row_pair(q, f), []).append(dur(q, f))

    def better(removes, adds) -> bool:
        """Does replacing the matches ``removes`` by ``adds`` improve the estimate?"""
        touched = []
        for key, _ in removes + adds:
            if key not in touched:
                touched.append(key)
        d_est = 0.0
        d_fill = 0
        for key in touched:
            old = rows.get(key, [])
            new = list(old)
            for k, v in removes:
                if k == key:
                    new.remove(v)
            for k, v in adds:
                if k == key:
                    new.append(v)
            d_est += (max(new) if new else 0.0) - (max(old) if old else 0.0)
            d_fill += len(new) ** 2 - len(old) ** 2
        if d_est < -_TOL:
            return True
        if d_est > _TOL:
            return False
        if d_fill != 0:
            return d_fill > 0
        d_sum = 0.0
        for _, v in adds:
            d_sum += v
        for _, v in removes:
            d_sum -= v
        return d_sum < -_TOL

    def apply(removes, adds) -> None:
        for k, v in removes:
            rows[k].remove(v)
            if not rows[k]:
                del rows[k]
        for k, v in adds:
            rows.setdefault(k, []).append(v)

    n = len(cur)
    for _ in range(passes):
        improved = False
        for i in range(n):
            c = classes[i]
            for j in range(i + 1, n):
                if classes[j] != c:
                    continue
                (qi, fi), (qj, fj) = cur[i], cur[j]
                # Only exchanges that move a match into a row pair already in
                # use can save a batch; any other one opens a new row pair.
                if row_pair(qi, fj) not in rows and row_pair(qj, fi) not in rows:
                    continue
                removes = [(row_pair(qi, fi), dur(qi, fi)), (row_pair(qj, fj), dur(qj, fj))]
                adds = [(row_pair(qi, fj), dur(qi, fj)), (row_pair(qj, fi), dur(qj, fi))]
                if better(removes, adds):
                    apply(removes, adds)
                    cur[i][1], cur[j][1] = fj, fi
                    improved = True
            spares = spare_q.get(c, [])
            for k in range(len(spares)):
                q, f = cur[i]
                a = spares[k]
                if qubit_rank is not None and qubit_rank[a] > qubit_rank[q]:
                    continue
                if row_pair(a, f) not in rows:
                    continue
                removes = [(row_pair(q, f), dur(q, f))]
                adds = [(row_pair(a, f), dur(a, f))]
                if better(removes, adds):
                    apply(removes, adds)
                    spares[k] = q
                    cur[i][0] = a
                    improved = True
            spares = spare_f.get(c, [])
            for k in range(len(spares)):
                q, f = cur[i]
                b = spares[k]
                if row_pair(q, b) not in rows:
                    continue
                removes = [(row_pair(q, f), dur(q, f))]
                adds = [(row_pair(q, b), dur(q, b))]
                if better(removes, adds):
                    apply(removes, adds)
                    spares[k] = f
                    cur[i][1] = b
                    improved = True
        if not improved:
            break

    return _repair_left_to_right(cur, classes, qubit_loc, factory_loc)


def _repair_left_to_right(cur, classes, qubit_loc, factory_loc):
    """Inside each row pair and class, re-pair in left-to-right order."""
    buckets: dict[tuple, list[int]] = {}
    for i, (q, f) in enumerate(cur):
        buckets.setdefault(((factory_loc[f][1], qubit_loc[q][1]), classes[i]), []).append(i)
    for idx in buckets.values():
        qs = sorted((cur[i][0] for i in idx), key=lambda q: (qubit_loc[q][0], q))
        fs = sorted((cur[i][1] for i in idx), key=lambda f: (factory_loc[f][0], f))
        for i, q, f in zip(idx, qs, fs):
            cur[i] = [q, f]
    return [(q, f) for q, f in cur]


def refine_matching(
    pairs,
    classes,
    qubit_loc,
    factory_loc,
    spare_qubits,
    spare_factories,
    qubit_rank=None,
    max_group: int = REFINE_MAX_GROUP,
    sweeps: int = REFINE_SWEEPS,
    stat=None,
):
    """Routing-aware refinement of a matching, row pair by row pair.

    T_est only drops when the longest moves of a row pair all leave it; the
    moves of a row pair are almost always equally long, so in practice when the
    row pair is emptied. Instead of sweeping over all pairs of matches, this
    visits the row pairs, fewest longest moves first, and tries to move every
    longest move of a row pair somewhere else: by swapping its factory with
    another match of the class, or by using a spare qubit or spare factory of
    the class. A new match must land in a row pair that is in use (and, if it
    stays in the same row pair, must be shorter than the moves being removed);
    among the possible exchanges of a move, the one that lengthens the other
    row pairs least is taken. The moves of a group are committed together when
    T_est has dropped after the last one, and undone otherwise. Groups of more
    than ``max_group`` moves are skipped, which bounds the work per row pair.

    ``pairs`` is a list of ``(qubit, factory)``; ``classes[i]`` is the resource
    class of ``pairs[i]``. ``spare_qubits[c]`` / ``spare_factories[c]`` list the
    waiting qubits and ready factories of class ``c`` left out of the matching.
    With ``qubit_rank`` a matched qubit is only replaced by a spare one of equal
    or lower rank value (cultivation: not less critical). Returns the new pairs
    in the same order and classes. ``stat`` (a Counter) receives the number of
    candidate exchanges examined.
    """
    cur = [[q, f] for q, f in pairs]
    n = len(cur)
    spare_q = {c: list(v) for c, v in spare_qubits.items()}
    spare_f = {c: list(v) for c, v in spare_factories.items()}
    by_class: dict[int, list[int]] = {}
    for i, c in enumerate(classes):
        by_class.setdefault(c, []).append(i)

    def row_pair(q, f):
        return (factory_loc[f][1], qubit_loc[q][1])

    def dur(q, f):
        return move_duration(*qubit_loc[q], *factory_loc[f])

    key = [row_pair(q, f) for q, f in cur]
    d = [dur(q, f) for q, f in cur]
    members: dict[tuple[int, int], set[int]] = {}
    for i in range(n):
        members.setdefault(key[i], set()).add(i)

    def longest(k) -> float:
        return max(d[i] for i in members[k])

    def set_match(i, q, f) -> None:
        members[key[i]].discard(i)
        if not members[key[i]]:
            del members[key[i]]
        cur[i] = [q, f]
        key[i], d[i] = row_pair(q, f), dur(q, f)
        members.setdefault(key[i], set()).add(i)

    def total() -> float:
        return sum(longest(k) for k in members)

    def growth(target, limit, removed, added):
        """Change of T_est outside ``target`` when the matches ``removed`` leave
        their row pairs and the moves ``added`` (row pair, latency) are made, or
        None when a move opens a new row pair or stays in ``target`` without
        being shorter than ``limit``."""
        for k, v in added:
            if k not in members or (k == target and v >= limit - _TOL):
                return None
        delta = 0.0
        seen = []
        for k in [key[j] for j in removed] + [k for k, _ in added]:
            if k == target or k in seen:
                continue
            seen.append(k)
            new = max([d[j] for j in members[k] if j not in removed] + [v for kk, v in added if kk == k],
                      default=0.0)
            delta += new - longest(k)
        return delta

    def dissolve(target) -> bool:
        limit = longest(target)
        group = sorted(i for i in members[target] if d[i] >= limit - _TOL)
        if len(group) > max_group:
            return False
        in_group = set(group)
        before = total()
        undo = []  # (kind, ...) in application order

        def rollback() -> bool:
            for kind, a, b, c0, d0 in reversed(undo):
                set_match(a, *c0)
                if kind == "swap":
                    set_match(b, *d0)
                else:
                    (spare_q if kind == "qubit" else spare_f)[classes[a]][b] = d0
            return False

        for i in group:
            q, f = cur[i]
            c = classes[i]
            best = None  # (growth of the other row pairs, added move time, kind, index)
            n_seen = 0

            def offer(g, cost, kind, x):
                nonlocal best
                if g is None:
                    return
                if (best is None or g < best[0] - _TOL
                        or (g <= best[0] + _TOL and cost < best[1] - _TOL)):
                    best = (g, cost, kind, x)

            for j in by_class[c]:
                if j == i or j in in_group:
                    continue
                n_seen += 1
                qj, fj = cur[j]
                d1, d2 = dur(q, fj), dur(qj, f)
                offer(growth(target, limit, (i, j), [(row_pair(q, fj), d1), (row_pair(qj, f), d2)]),
                      d1 + d2 - d[i] - d[j], "swap", j)
            sq = spare_q.get(c, [])
            for k, a in enumerate(sq):
                n_seen += 1
                if qubit_rank is not None and qubit_rank[a] > qubit_rank[q]:
                    continue
                d1 = dur(a, f)
                offer(growth(target, limit, (i,), [(row_pair(a, f), d1)]), d1 - d[i], "qubit", k)
            sf = spare_f.get(c, [])
            for k, b in enumerate(sf):
                n_seen += 1
                d1 = dur(q, b)
                offer(growth(target, limit, (i,), [(row_pair(q, b), d1)]), d1 - d[i], "factory", k)
            if stat is not None:
                stat["examined"] += n_seen
            if best is None:
                return rollback()
            _, _, kind, x = best
            if kind == "swap":
                qj, fj = cur[x]
                undo.append(("swap", i, x, (q, f), (qj, fj)))
                set_match(i, q, fj)
                set_match(x, qj, f)
            elif kind == "qubit":
                undo.append(("qubit", i, x, (q, f), sq[x]))
                a, sq[x] = sq[x], q
                set_match(i, a, f)
            else:
                undo.append(("factory", i, x, (q, f), sf[x]))
                b, sf[x] = sf[x], f
                set_match(i, q, b)
        if total() < before - _TOL:
            return True
        return rollback()

    for _ in range(sweeps):
        order = []
        for k in members:
            m = longest(k)
            order.append((sum(1 for i in members[k] if d[i] >= m - _TOL), k))
        order.sort()
        improved = False
        for size, k in order:
            if size > max_group:
                break
            if k in members and len(members) > 1 and dissolve(k):
                improved = True
        if not improved:
            break
    return _repair_left_to_right(cur, classes, qubit_loc, factory_loc)
