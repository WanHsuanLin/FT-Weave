"""Routing-aware teleportation matching: quadratic cost and refinement."""

import numpy as np
import pytest

from src.ds import move_duration
from src.routing_aware_matching import (
    EPSILON,
    estimated_forward_time,
    forward_move_cost,
    get_teleport_assignment,
    matching_cost,
    refine_matching,
    set_teleport_assignment,
)
from src.star.rus.rus_assignment.rus_assignment import find_optimal_factory_assignment


@pytest.fixture(autouse=True)
def _restore_default():
    yield
    set_teleport_assignment("refined")


def test_default_method_and_validation():
    assert get_teleport_assignment() == "refined"
    with pytest.raises(ValueError):
        set_teleport_assignment("nearest")


def test_matching_cost_adds_quadratic_penalty():
    base = move_duration(0, 0, 3, 4)
    assert matching_cost(0, 0, 3, 4, "distance") == base
    assert matching_cost(0, 0, 3, 4, "quadratic") == pytest.approx(base + EPSILON * 25)
    assert matching_cost(0, 0, 3, 4, "refined") == matching_cost(0, 0, 3, 4, "quadratic")


def test_estimate_counts_each_row_pair_once():
    qubits = {0: (0, 0), 1: (1, 0), 2: (0, 1)}
    factories = {10: (0, 4), 11: (1, 4), 12: (0, 5)}
    pairs = [(0, 10), (1, 11), (2, 12)]
    # row pairs (4, 0) and (5, 1), each with a vertical move of 4 patches
    assert estimated_forward_time(pairs, qubits, factories) == 2 * move_duration(0, 0, 0, 4)


def test_forward_move_cost():
    short = [[(0, 0, 0, 0, 0, 1)], [(1, 1, 0, 1, 1, 1)]]  # two batches of 0.5
    assert forward_move_cost(short, 1)[0] == 1.0
    assert forward_move_cost(short, 2)[0] == 0.5


def test_refinement_gathers_a_factory_row_on_one_qubit_row():
    # Two factories of row 4; the matching sends them to qubit rows 0 and 1.
    qubits = {0: (0, 0), 1: (1, 1), 2: (1, 0)}
    factories = {10: (0, 4), 11: (1, 4)}
    pairs = [(0, 10), (1, 11)]
    refined = refine_matching(pairs, [0, 0], qubits, factories, {0: [2]}, {0: []})
    assert sorted(refined) == [(0, 10), (2, 11)]
    assert estimated_forward_time(refined, qubits, factories) < estimated_forward_time(
        pairs, qubits, factories
    )


def test_refinement_respects_classes_and_rank():
    qubits = {0: (0, 0), 1: (1, 1), 2: (1, 0)}
    factories = {10: (0, 4), 11: (1, 4)}
    pairs = [(0, 10), (1, 11)]
    # qubit 2 belongs to another class: it may not replace qubit 1
    assert sorted(
        refine_matching(pairs, [0, 1], qubits, factories, {0: [2], 1: []}, {0: [], 1: []})
    ) == sorted(pairs)
    # qubit 2 is less critical (higher rank value) than qubit 1: no replacement
    assert sorted(
        refine_matching(
            pairs, [0, 0], qubits, factories, {0: [2]}, {0: []}, qubit_rank={0: 0, 1: 0, 2: 1}
        )
    ) == sorted(pairs)


@pytest.mark.parametrize("seed", range(30))
def test_refinement_keeps_a_valid_matching_and_never_raises_the_estimate(seed):
    rng = np.random.default_rng(seed)
    cells = [(x, y) for x in range(6) for y in range(6)]
    q_idx = rng.choice(len(cells), size=rng.integers(1, 20), replace=False)
    f_idx = rng.choice(len(cells), size=rng.integers(1, 20), replace=False)
    qubits = {int(i): cells[i] for i in q_idx}
    factories = {100 + int(i): (cells[i][0], cells[i][1] + 6) for i in f_idx}
    pairs = find_optimal_factory_assignment(list(qubits), factories, qubits, method="quadratic")
    used_q = {q for q, _ in pairs}
    used_f = {f for _, f in pairs}
    refined = refine_matching(
        pairs,
        [0] * len(pairs),
        qubits,
        factories,
        {0: [q for q in qubits if q not in used_q]},
        {0: [f for f in factories if f not in used_f]},
    )
    assert len(refined) == len(pairs) == min(len(qubits), len(factories))
    assert len({q for q, _ in refined}) == len(refined) == len({f for _, f in refined})
    assert estimated_forward_time(refined, qubits, factories) <= estimated_forward_time(
        pairs, qubits, factories
    ) + 1e-9
    # inside every (factory row, qubit row) pair the matches do not cross
    groups = {}
    for q, f in refined:
        groups.setdefault((factories[f][1], qubits[q][1]), []).append(
            (factories[f][0], qubits[q][0])
        )
    for items in groups.values():
        items.sort()
        assert [xq for _, xq in items] == sorted(xq for _, xq in items)


def test_refinements_keep_a_valid_matching_and_never_raise_the_estimate():
    """Row-pair (default) and pairwise refinement on random instances."""
    import random

    from src.routing_aware_matching import refine_matching_pairwise

    rng = random.Random(1)
    for _ in range(100):
        n_q, n_f = rng.randint(2, 12), rng.randint(2, 12)
        qubits = {q: (rng.randint(0, 8), 2 * rng.randint(0, 3)) for q in range(n_q)}
        factories = {100 + f: (rng.randint(0, 8), 2 * rng.randint(0, 3) + 1) for f in range(n_f)}
        k = min(n_q, n_f)
        qs, fs = rng.sample(sorted(qubits), k), rng.sample(sorted(factories), k)
        pairs = list(zip(qs, fs))
        spare_q = {0: [q for q in qubits if q not in qs]}
        spare_f = {0: [f for f in factories if f not in fs]}
        before = estimated_forward_time(pairs, qubits, factories)
        for refine in (refine_matching, refine_matching_pairwise):
            out = refine(pairs, [0] * k, qubits, factories, spare_q, spare_f)
            assert len(out) == k
            assert len({q for q, _ in out}) == k and len({f for _, f in out}) == k
            assert estimated_forward_time(out, qubits, factories) <= before + 1e-9
