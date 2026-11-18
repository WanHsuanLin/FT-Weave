"""Row-first / routing-aware matching of ready resources to waiting qubits."""

import numpy as np
import pytest

from src.routing_aware_matching import (
    forward_move_cost,
    get_teleport_assignment,
    pick_routed_candidate,
    row_first_matching,
    set_teleport_assignment,
)


@pytest.fixture(autouse=True)
def _restore_default():
    yield
    set_teleport_assignment("routing_aware")


def test_default_method_and_validation():
    assert get_teleport_assignment() == "routing_aware"
    with pytest.raises(ValueError):
        set_teleport_assignment("nearest")


def test_whole_row_moves_together_without_crossings():
    # factories in row 5 directly below the qubits of row 0
    qubits = {q: (q, 0) for q in range(4)}
    factories = {10 + f: (f, 5) for f in range(4)}
    pairs = dict(row_first_matching(qubits, factories))
    assert pairs == {q: 10 + q for q in range(4)}


def test_matches_keep_left_to_right_order():
    qubits = {0: (0, 0), 1: (3, 0), 2: (6, 0)}
    factories = {7: (1, 4), 8: (5, 4)}
    pairs = row_first_matching(qubits, factories)
    assert len(pairs) == 2
    by_factory_x = sorted(pairs, key=lambda p: factories[p[1]][0])
    assert [qubits[q][0] for q, _ in by_factory_x] == sorted(
        qubits[q][0] for q, _ in by_factory_x
    )
    # minimal horizontal displacement: (1 -> 0) and (5 -> 6)
    assert sorted(pairs) == [(0, 7), (2, 8)]


@pytest.mark.parametrize("seed", range(20))
def test_matching_is_maximal_and_one_to_one(seed):
    rng = np.random.default_rng(seed)
    cells = [(x, y) for x in range(6) for y in range(6)]
    q_idx = rng.choice(len(cells), size=rng.integers(1, 15), replace=False)
    f_idx = rng.choice(len(cells), size=rng.integers(1, 15), replace=False)
    qubits = {int(i): cells[i] for i in q_idx}
    factories = {100 + int(i): (cells[i][0], cells[i][1] + 6) for i in f_idx}
    pairs = row_first_matching(qubits, factories)
    assert len(pairs) == min(len(qubits), len(factories))
    assert len({q for q, _ in pairs}) == len(pairs) == len({f for _, f in pairs})
    # within every (factory row, qubit row) pair the matches never cross
    groups = {}
    for q, f in pairs:
        groups.setdefault((factories[f][1], qubits[q][1]), []).append(
            (factories[f][0], qubits[q][0])
        )
    for items in groups.values():
        items.sort()
        assert [xq for _, xq in items] == sorted(xq for _, xq in items)


def test_pick_routed_candidate_prefers_less_aod_time():
    short = [[(0, 0, 0, 0, 0, 1)], [(1, 1, 0, 1, 1, 1)]]  # two batches of 0.5
    long_ = [[(0, 0, 0, 0, 0, 4)]]  # one batch of 2.0
    assert forward_move_cost(short, 1)[0] == 1.0
    assert forward_move_cost(short, 2)[0] == 0.5
    pairs_a, pairs_b = [(0, 0), (1, 1)], [(0, 0), (1, 1)]
    assert pick_routed_candidate([(pairs_a, long_ * 2), (pairs_b, short)], 1)[1] is short
    # more served qubits wins over less AOD time
    assert pick_routed_candidate([([(0, 0)], long_), (pairs_b, long_ * 2)], 1)[0] is pairs_b
