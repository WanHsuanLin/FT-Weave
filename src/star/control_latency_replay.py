"""Replay of a recorded STAR execution with a nonzero classical control latency.

The execution log of one rotation layer (``star_layer_log`` of an ``Rz`` gate)
is retimed with the decisions of the recorded run kept as they are: every
operation keeps its resources (factories, logical qubits, AOD) and its place in
the order of operations on each of them, and starts as soon as the operations
before it on those resources have ended. Two delays are inserted:

``communication``
    Round trip between the hardware and the real-time compiler. An operation
    that depends on a measurement outcome starts no earlier than the end of the
    measured operation plus one round trip. Measured operations are the last
    syndrome-extraction round of a TMR preparation (its post-selection) and the
    teleportation CNOT. The return move does not depend on the outcome, so it
    starts at once and the round trip overlaps with it.
``solve``
    Time the real-time compiler needs for the forward teleportation decision.
    It is added before every forward move.
``dispatch``
    Time the real-time compiler needs for the preparation dispatch.
``aod_request``
    Round trip of an AOD that asks the compiler for its next job. Under the
    asynchronous policy an AOD that has finished a move reports back and is
    given its next move in reply, like a worker thread that asks for more
    work, so a move starts no earlier than the end of the previous move of
    its AOD plus this time. This is the worst case: a compiler that tracks
    the durations of the moves it issued would not need the exchange. The
    synchronous policy schedules the moves of a round together and has none.

A TMR preparation starts with three syndrome-extraction rounds that do not
depend on the angle. They are not delayed: the factory starts them as soon as
it is free (at the round boundary under the synchronous policy), and the
outcomes that decide its angle only have to reach the compiler, and the
dispatch back, before the rotation that follows these rounds. The rotation
starts no earlier than those outcomes plus one round trip plus ``dispatch``, so
this exchange costs time only when it exceeds the three rounds.

Waiting that the resources of an operation do not explain is attributed to the
operations that end at the instant it starts (the round boundary of the
synchronous policy); if there is none (a logical syndrome-extraction round due
after a fixed idle time), the wait is kept as it is.

With both delays zero the replay returns the recorded schedule. Because the
decisions are fixed, it does not capture a change of the decisions under
delay, in particular the reordering of the events of the asynchronous policy,
nor additional logical syndrome-extraction rounds caused by the longer idling.
"""

from __future__ import annotations

EPS = 1e-9
_MARKERS = {"TMR_fail", "RUS_success", "RUS_fail"}  # zero-duration result records
_QUBIT_OPS = {"CNOT", "SE_q", "RUS_success", "RUS_fail"}  # ``targets`` are logical qubits
_AOD_OPS = {"move", "return_move"}
# Operations that do not wait for a measurement outcome.
_OUTCOME_INDEPENDENT = _MARKERS | {"return_move", "SE_q"}


def _resources(entry: dict) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    factories = entry.get("factories")
    if isinstance(factories, (list, tuple)):
        out += [("f", int(f)) for f in factories]
    op = entry["operation"]
    if op in _QUBIT_OPS and entry.get("targets"):
        out += [("q", int(q)) for q in entry["targets"] if q is not None]
    if op in _AOD_OPS and entry.get("aod_assignment") is not None:
        out.append(("aod", int(entry["aod_assignment"])))
    return out


def replay_layer(log: list[dict], communication: float = 0.0, solve: float = 0.0,
                 dispatch: float = 0.0, aod_request: float = 0.0) -> float:
    """End time of one rotation layer with the delays (QEC cycles) inserted."""
    ops = [e for e in log if e["operation"] != "Barrier"]
    order = sorted(range(len(ops)), key=lambda i: (float(ops[i]["start_time"]), i))

    # Per resource: operations not yet known to have ended, and of those that
    # ended, the latest recorded end, the latest replayed end and the latest
    # replayed end of a measured operation.
    pending: dict[tuple, list[tuple[float, float, bool]]] = {}
    ended: dict[tuple, float] = {}
    ended_new: dict[tuple, float] = {}
    measured_new: dict[tuple, float] = {}
    # recorded end time -> [(replayed end, measured)], for the round boundaries
    by_end: dict[float, list[tuple[float, bool]]] = {}
    armed: dict[int, int] = {}  # factory -> SE rounds since the rotation of its preparation
    # factory -> earliest start of its next rotation (outcomes + round trip)
    rotation_ready: dict[int, float] = {}
    makespan = 0.0

    for i in order:
        entry = ops[i]
        op = entry["operation"]
        start, end = float(entry["start_time"]), float(entry["end_time"])
        resources = _resources(entry)
        dependent = op not in _OUTCOME_INDEPENDENT
        forward = op == "move"
        factories = [f for kind, f in resources if kind == "f"]
        # Angle-independent syndrome-extraction rounds that open a preparation.
        prefix = op == "SE" and bool(factories) and not any(f in armed for f in factories)
        ready = None  # when the outcomes a prefix round follows have made the round trip

        explained, own, aod_free, outcome = None, None, None, None
        for r in resources:
            queue = pending.get(r)
            if queue:
                keep = []
                for rec_end, new_end, measured in queue:
                    if rec_end <= start + EPS:
                        ended[r] = max(ended.get(r, rec_end), rec_end)
                        ended_new[r] = max(ended_new.get(r, new_end), new_end)
                        if measured:
                            measured_new[r] = max(measured_new.get(r, new_end), new_end)
                    else:
                        keep.append((rec_end, new_end, measured))
                pending[r] = keep
            if r in ended:
                explained = ended[r] if explained is None else max(explained, ended[r])
                if r[0] == "aod":
                    aod_free = ended_new[r]
                else:
                    own = ended_new[r] if own is None else max(own, ended_new[r])
            if dependent and r in measured_new:
                t = measured_new[r] + communication
                if prefix:
                    ready = t if ready is None else max(ready, t)
                else:
                    outcome = t if outcome is None else max(outcome, t)

        candidates = [t for t in (own, outcome) if t is not None]
        if explained is None or explained < start - EPS:
            # Not explained by its own resources: a round boundary, or a timer.
            boundary = by_end.get(round(start, 9))
            if boundary:
                if prefix:
                    candidates += [new_end for new_end, _ in boundary]
                    ready = max([ready or 0.0] + [
                        new_end + communication for new_end, measured in boundary if measured
                    ])
                else:
                    candidates += [
                        new_end + (communication if measured and dependent else 0.0)
                        for new_end, measured in boundary
                    ]
            else:
                base = max([t for t in (own, aod_free) if t is not None], default=0.0)
                candidates.append(base + start - (explained or 0.0))
        new_start = max(candidates, default=0.0)
        if prefix and ready is not None:
            for f in factories:
                rotation_ready[f] = max(rotation_ready.get(f, ready), ready)
        if op == "Rz":
            due = [rotation_ready.pop(f) for f in factories if f in rotation_ready]
            if due:
                new_start = max(new_start, max(due) + dispatch)
        if forward:
            new_start += solve
        if aod_free is not None:
            new_start = max(new_start, aod_free + aod_request)
        new_end = new_start + (end - start)
        makespan = max(makespan, new_end)

        # Which resources this operation measures.
        measures: set[tuple] = set()
        if op == "Rz":
            for kind, f in resources:
                if kind == "f":
                    armed[f] = 0
        elif op == "SE":
            for kind, f in resources:
                if kind == "f" and f in armed:
                    armed[f] += 1
                    if armed[f] == 2:  # post-selection of the preparation
                        measures.add((kind, f))
                        del armed[f]
        elif op == "CNOT":
            measures.update(resources)
        for r in resources:
            pending.setdefault(r, []).append((end, new_end, r in measures))
        by_end.setdefault(round(end, 9), []).append((new_end, bool(measures)))
    return makespan


def replay_circuit(circuit: list[dict], communication: float = 0.0, solve: float = 0.0,
                   dispatch: float = 0.0, aod_request: float = 0.0) -> float:
    """Increase of the execution time of a compiled circuit, summed over its
    rotation layers (the Clifford layers contain no real-time control event)."""
    increase = 0.0
    for gate in circuit:
        log = gate.get("star_layer_log")
        if gate.get("star_layer_log_type") != "rz" or not log:
            continue
        increase += (replay_layer(log, communication, solve, dispatch, aod_request)
                     - replay_layer(log))
    return increase


def count_aod_jobs(circuit: list[dict]) -> int:
    """Number of moves that follow another move of the same AOD in a rotation
    layer, i.e. the job requests of ``aod_request``."""
    n = 0
    for gate in circuit:
        log = gate.get("star_layer_log")
        if gate.get("star_layer_log_type") != "rz" or not log:
            continue
        seen: set[int] = set()
        for e in sorted(log, key=lambda e: float(e["start_time"])):
            if e["operation"] in _AOD_OPS and e.get("aod_assignment") is not None:
                aod = int(e["aod_assignment"])
                n += aod in seen
                seen.add(aod)
    return n
