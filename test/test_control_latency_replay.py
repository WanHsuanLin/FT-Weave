"""Replay of a recorded STAR execution with control latency
(src/star/control_latency_replay.py)."""

import numpy as np
import pytest

from src.error_model import PhysicalErrorModel
from src.star.config import update_config
from src.star.control_latency_replay import replay_circuit, replay_layer
from src.star.tfim_star import generate_one_layer_2d_tfim_circuit_star


def _run(parallel: bool):
    update_config(LOGICAL_SE_INTERVAL=10)
    config = {
        "n_aods": 4,
        "consider_skip_rus": 2,
        "trivial_return": False,
        "decompose_move": not parallel,
        "tmr_assignment_method": "matching",
        "prepare_lookahead_angles": False,
        "rng": np.random.default_rng(42),
        "save_log": False,
    }
    if parallel:
        config["n_aods_se"] = 4
    circuit, _, _ = generate_one_layer_2d_tfim_circuit_star(
        n_qubits=16,
        qubit_layout=(4, 4),
        placement="col_based",
        J=1.0,
        h=1.0,
        dt=2 * PhysicalErrorModel("lookahead").get_error_rate("p_ph"),
        code_distance=9,
        config=config,
        parallel_execution=parallel,
        analyze_result=True,
    )
    return circuit


@pytest.mark.parametrize("parallel", [False, True])
def test_replay_reproduces_the_recorded_schedule_and_delays_never_shorten_it(parallel):
    circuit = _run(parallel)
    layers = [g["star_layer_log"] for g in circuit if g.get("star_layer_log_type") == "rz"]
    assert layers
    for log in layers:
        recorded = max(float(e["end_time"]) for e in log)
        assert replay_layer(log) == pytest.approx(recorded, abs=1e-9)
    assert replay_circuit(circuit) == 0.0
    small = replay_circuit(circuit, communication=0.004, solve=0.004)
    large = replay_circuit(circuit, communication=1.0, solve=0.004)
    assert 0.0 < small < large
    # A round trip cannot add more than one delay per measured operation.
    n_measured = sum(e["operation"] in ("CNOT", "SE") for log in layers for e in log)
    assert large <= n_measured * 1.004


def _op(operation, start, end, factories=None, targets=None, aod=None):
    return {"operation": operation, "start_time": start, "end_time": end,
            "factories": factories, "targets": targets, "aod_assignment": aod}


def test_round_trip_after_a_teleportation_is_hidden_by_the_opening_rounds():
    # A teleportation, then the next preparation of the same factory: three
    # angle-independent rounds, the rotation, and two more rounds.
    log = [
        _op("CNOT", 0.0, 1.0, factories=[0], targets=[0]),
        _op("SE", 1.0, 2.0, factories=[0]),
        _op("SE", 2.0, 3.0, factories=[0]),
        _op("SE", 3.0, 4.0, factories=[0]),
        _op("Rz", 4.0, 5.0, factories=[0]),
        _op("SE", 5.0, 6.0, factories=[0]),
        _op("SE", 6.0, 7.0, factories=[0]),
    ]
    assert replay_layer(log) == pytest.approx(7.0)
    # The outcome and the dispatch travel during the three opening rounds.
    assert replay_layer(log, communication=2.0) == pytest.approx(7.0)
    assert replay_layer(log, communication=3.0, dispatch=0.0) == pytest.approx(7.0)
    # Beyond them the rotation waits.
    assert replay_layer(log, communication=3.5) == pytest.approx(7.5)
    assert replay_layer(log, communication=3.0, dispatch=0.25) == pytest.approx(7.25)


def test_aod_job_request_delays_the_next_move_of_the_same_aod():
    log = [
        _op("move", 0.0, 1.0, factories=[0], aod=0),
        _op("move", 1.0, 2.0, factories=[1], aod=0),
        _op("move", 0.0, 1.0, factories=[2], aod=1),
    ]
    assert replay_layer(log) == pytest.approx(2.0)
    assert replay_layer(log, communication=0.5) == pytest.approx(2.0)
    assert replay_layer(log, aod_request=0.5) == pytest.approx(2.5)
