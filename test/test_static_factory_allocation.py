"""Static factory allocation: the baseline without dynamic angle collection."""

import numpy as np
import pytest

from src.ds import FactoryPool, get_microarchitecture
from src.star.analog_rotation_execution import factory_angle_execution
from src.static_schedule import UNOWNED, static_factory_owners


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


# --- Fully static schedule: one factory per qubit, row-by-row masked routing ---


@pytest.mark.parametrize("placement", ["col_based", "seperate_region_row"])
@pytest.mark.parametrize("seed", range(3))
def test_static_schedule_uses_each_qubits_own_factory(placement, seed):
    n_side = 4
    n = n_side * n_side
    qubits, factories = get_microarchitecture(
        n, n_factories=n, qubit_layout=(n_side, n_side), placement=placement
    )
    _, log = _run(
        static=False,
        seed=seed,
        static_schedule=True,
        logic_qubit_locations=qubits,
        magic_state_locations=factories,
    )
    served = _teleport_targets(log)
    owners = static_factory_owners(range(0, n, 2), qubits, n)
    # Half of the qubits rotate, so each owns two factories for the whole layer
    # and is only ever served by them.
    assert sorted(owners.values()) == sorted(list(range(0, n, 2)) * 2)
    assert served and all(qs == {owners[f]} for f, qs in served.items())
    # Every forward move batch stays within one factory row.
    for event in log:
        if event["operation"] == "move":
            assert len({factories[f][1] for f in event["factories"]}) == 1


def test_static_schedule_requires_trivial_return():
    with pytest.raises(ValueError):
        _run(static=False, static_schedule=True, trivial_return=False)


# --- T-cultivation: fully static schedule ---


def _run_t(static_schedule: bool, placement: str, seed: int = 0, n_side: int = 4):
    from src.t_cultivation.t_cultivation import t_cultivation_execution

    n = n_side * n_side
    qubits, factories = get_microarchitecture(
        n, n_factories=n, qubit_layout=(n_side, n_side), placement=placement
    )
    circuit = [{"gate": "Rz", "targets": list(range(0, n, 2)), "params": {"theta": 0.00292}}]
    log = t_cultivation_execution(
        circuit=circuit,
        n_factories=n,
        logic_qubit_locations=qubits,
        magic_state_locations=factories,
        rng=np.random.default_rng(seed),
        n_aods=1,
        code_distance=9,
        trivial_return=True,
        redistribute_stage1_success=False,
        static_schedule=static_schedule,
    )
    return log, factories


@pytest.mark.parametrize("placement", ["col_based", "seperate_region_row"])
def test_t_static_schedule_uses_each_qubits_own_factory(placement):
    log, factories = _run_t(True, placement)
    served = _teleport_targets(log)
    qubits, _ = get_microarchitecture(
        16, n_factories=16, qubit_layout=(4, 4), placement=placement
    )
    owners = static_factory_owners(range(0, 16, 2), qubits, 16)
    assert served and all(qs == {owners[f]} for f, qs in served.items())
    assert len(served) > 8  # second factories are used as well
    for event in log:
        if event["operation"] == "move":
            assert len({factories[f][1] for f in event["factories"]}) == 1


def test_t_dynamic_schedule_shares_factories():
    log, _ = _run_t(False, "col_based")
    served = _teleport_targets(log)
    assert any(qs != {f} for f, qs in served.items())


def test_t_static_schedule_requires_trivial_return():
    from src.t_cultivation.t_cultivation import t_cultivation_execution

    with pytest.raises(ValueError):
        t_cultivation_execution(
            circuit=[{"gate": "Rz", "targets": [0], "params": {"theta": 0.1}}],
            n_factories=1,
            logic_qubit_locations=[(0, 0)],
            magic_state_locations=[(1, 0)],
            rng=np.random.default_rng(0),
            static_schedule=True,
        )


# --- T-cultivation: resource rematerialization ---


@pytest.mark.parametrize("placement", ["col_based", "seperate_region_row"])
@pytest.mark.parametrize("seed", range(3))
def test_t_rematerialization_completes_every_t_gate(placement, seed):
    from src.t_cultivation.t_cultivation import t_cultivation_execution

    n = 16
    qubits, factories = get_microarchitecture(
        n, n_factories=n, qubit_layout=(4, 4), placement=placement
    )
    circuit = [{"gate": "Rz", "targets": list(range(0, n, 2)), "params": {"theta": 0.00292}}]
    kwargs = dict(
        n_factories=n,
        logic_qubit_locations=qubits,
        magic_state_locations=factories,
        n_aods=1,
        code_distance=9,
        trivial_return=True,
        redistribute_stage1_success=False,
    )
    base = t_cultivation_execution(
        circuit=[dict(c) for c in circuit], rng=np.random.default_rng(seed), **kwargs
    )
    remat = t_cultivation_execution(
        circuit=[dict(c) for c in circuit],
        rng=np.random.default_rng(seed),
        rematerialize=True,
        **kwargs,
    )

    def n_teleports(log):
        return sum(len(e["targets"]) for e in log if e["operation"] == "CNOT")

    assert n_teleports(remat) == n_teleports(base) > 0


def test_t_rematerialization_excludes_static_schedule():
    from src.t_cultivation.t_cultivation import t_cultivation_execution

    with pytest.raises(ValueError):
        t_cultivation_execution(
            circuit=[{"gate": "Rz", "targets": [0], "params": {"theta": 0.1}}],
            n_factories=1,
            logic_qubit_locations=[(0, 0)],
            magic_state_locations=[(1, 0)],
            rng=np.random.default_rng(0),
            trivial_return=True,
            redistribute_stage1_success=False,
            static_schedule=True,
            rematerialize=True,
        )


# --- Compile-time owner map ---


def _grid(n_cols=4, n_rows=4):
    return [(x, y) for x in range(n_cols) for y in range(n_rows)]


def test_static_owners_one_to_one_when_every_qubit_is_a_target():
    owners = static_factory_owners(range(16), _grid(), 16)
    assert owners == {i: i for i in range(16)}


def test_static_owners_two_per_qubit_keep_rows_for_horizontal_bonds():
    locs = _grid()
    targets = [i for i, (x, _y) in enumerate(locs) if x % 2 == 1]  # odd columns
    owners = static_factory_owners(targets, locs, 16)
    for q in targets:
        mine = [f for f, o in owners.items() if o == q]
        assert len(mine) == 2 and q in mine
        # both factories lie in the qubit's own row
        assert {locs[f][1] for f in mine} == {locs[q][1]}


def test_static_owners_two_per_qubit_keep_columns_for_vertical_bonds():
    locs = _grid()
    targets = [i for i, (_x, y) in enumerate(locs) if y % 2 == 1]  # odd rows
    owners = static_factory_owners(targets, locs, 16)
    for q in targets:
        mine = [f for f, o in owners.items() if o == q]
        assert len(mine) == 2 and q in mine
        assert {locs[f][0] for f in mine} == {locs[q][0]}
        assert all(abs(locs[f][1] - locs[q][1]) <= 1 for f in mine)


def test_static_owners_leave_unmatched_factories_idle():
    owners = static_factory_owners([0], _grid(), 16)
    assert owners[0] == 0
    assert all(o in (0, UNOWNED) for o in owners.values())
