"""Counters of the real-time control events of one STAR execution.

``communication``
    Real-time control events: points at which the next instruction depends on
    a measurement outcome (the post-selection of a preparation round, the
    measurements of a teleportation round), so the outcome has to travel to
    the real-time compiler and an instruction back.
``teleport_solve``
    Teleportation rounds for which the real-time compiler solves the
    assignment and forward routing. The static schedule solves none.

The controllers add to the counters; a caller resets them before a run and
reads them afterwards (``script/evaluation_control_latency.py``).
"""

from __future__ import annotations

COUNTS = {"communication": 0, "teleport_solve": 0}


def reset() -> None:
    for key in COUNTS:
        COUNTS[key] = 0


def record(kind: str) -> None:
    COUNTS[kind] += 1


def snapshot() -> dict[str, int]:
    return dict(COUNTS)
