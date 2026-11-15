"""Static factory allocation: the baseline without dynamic angle collection."""

import numpy as np
import pytest

from src.ds import FactoryPool, get_microarchitecture
from src.star.analog_rotation_execution import factory_angle_execution


def _run(static: bool, seed: int = 0, n_side: int = 4, **overrides):
    n = n_side * n_side
    qubits, factories = get_microarchitecture(
        n, n_factories=n, qubit_layout=(n_side, n_side), placement="col_based"
    )
    kwargs = dict(
        target_qubits_angles={q: 0.00146 for q in range(0, n, 2)},
        logic_qubit_locations=qubits,
        magic_state_locations=factories,
        factory_pool=FactoryPool(num_factories=n),
        code_distance=9,
        n_aods=1,
        consider_skip_rus=0,
        trivial_return=True,
        decompose_move=False,
        prepare_lookahead_angles=False,
        rng=np.random.default_rng(seed),
        static_factory_allocation=static,
    )
    kwargs.update(overrides)
    return factory_angle_execution(**kwargs)


def _teleport_targets(log) -> dict[int, set[int]]:
    served: dict[int, set[int]] = {}
    for event in log:
        if event["operation"] == "CNOT":
            for factory, qubit in zip(event["factories"], event["targets"]):
                served.setdefault(factory, set()).add(qubit)
    return served


@pytest.mark.parametrize("seed", range(5))
def test_each_factory_serves_a_single_qubit(seed):
    _, log = _run(static=True, seed=seed)
    served = _teleport_targets(log)
    assert served
    assert all(len(qubits) == 1 for qubits in served.values())
    # Eight target qubits share sixteen factories: two factories each.
    per_qubit: dict[int, int] = {}
    first_rz = next(e for e in log if e["operation"] == "Rz")
    assert len(first_rz["factories"]) == 16
    for qubits in served.values():
        (q,) = qubits
        per_qubit[q] = per_qubit.get(q, 0) + 1
    assert all(count <= 2 for count in per_qubit.values())


def test_factories_of_finished_qubits_stay_idle():
    _, log = _run(static=True, seed=1)
    served = _teleport_targets(log)
    done_at: dict[int, float] = {}
    for event in log:
        if event["operation"] == "RUS_success":
            for q in event["targets"]:
                done_at[q] = event["start_time"]
    owner_done = {f: done_at[next(iter(qs))] for f, qs in served.items()}
    for event in log:
        if event["operation"] == "Rz":
            for factory in event["factories"]:
                if factory in owner_done:
                    assert event["start_time"] < owner_done[factory]


def test_dynamic_allocation_reuses_freed_factories():
    """Without the flag, some factory ends up serving more than one qubit."""
    assert any(
        any(len(q) > 1 for q in _teleport_targets(_run(static=False, seed=s)[1]).values())
        for s in range(5)
    )


@pytest.mark.parametrize(
    "overrides",
    [{"prepare_lookahead_angles": True}, {"consider_skip_rus": 2}],
)
def test_static_allocation_rejects_runtime_reallocation_flags(overrides):
    with pytest.raises(ValueError):
        _run(static=True, **overrides)
