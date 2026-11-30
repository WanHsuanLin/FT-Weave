"""Surface-code 15-to-1 distillation executed with the STAR backend."""

import contextlib
import io
import json
import math

import numpy as np
import pytest

from src.distillation import (
    DEFAULT_PROTOCOL_PATH,
    PROTOCOL_PATHS,
    SE_INTERVAL,
    CnotLayer,
    MeasureLayer,
    RzLayer,
    SeCalendar,
    footprint_layout,
    load_protocol,
    simulate_factories,
    theoretical_bound,
    to_star_circuit,
)
from src.distillation.static_routing import AodCalendar, batch_moves
from src.ds import QubitAngleTracker, set_transport_model
from src.star.config import get_config, update_config

STATIC = dict(static_schedule=True, prepare_ahead=False, merge_se=False)
VANILLA = dict(merge_se=False)
MERGED = dict(merge_se=True)
ROUTED = dict(merge_se=True, trivial_return=False, decompose_move=True)
ASYNC = dict(merge_se=True, trivial_return=False, decompose_move=True, lane_sync=False)
SETTINGS = [STATIC, VANILLA, MERGED, ROUTED, ASYNC]
MODEL_KEYS = (
    "TMR_SUCCESS_RATE_OVERRIDE",
    "TELEPORTATION_SUCCESS_RATE",
    "S_CORRECTION_VIA_RESOURCE",
)


@pytest.fixture
def s_as_resource(distillation_model):
    update_config(S_CORRECTION_VIA_RESOURCE=True)
    yield


@pytest.fixture
def distillation_model():
    saved = get_config()
    update_config(TMR_SUCCESS_RATE_OVERRIDE=0.5, TELEPORTATION_SUCCESS_RATE=0.5)
    set_transport_model("kinematic", code_distance=9)
    yield
    set_transport_model("linear")
    update_config(**{key: saved[key] for key in MODEL_KEYS})


def _run(options, seed=0, n_aods=2, variant="5patch", **machine):
    with contextlib.redirect_stdout(io.StringIO()):
        return simulate_factories(
            load_protocol(PROTOCOL_PATHS[variant]),
            code_distance=9,
            n_aods=n_aods,
            rng=np.random.default_rng(seed),
            **options,
            **machine,
        )


def _events(layers):
    return [e for layer in layers for e in layer["log"]]


# ------------------------------------------------------------------- protocol
def test_five_patch_protocol_is_the_15_to_1_star_circuit():
    protocol = load_protocol()
    assert protocol.n_blocks == 5
    assert protocol.initial_order == (1, 3, 4, 2, 0)
    assert protocol.output_blocks == (4,)
    kinds = [type(layer) for layer in protocol.layers]
    assert kinds.count(RzLayer) == 3 and kinds.count(CnotLayer) == 10
    assert kinds[-1] is MeasureLayer and protocol.layers[-1].blocks == (0, 1, 2, 3)
    assert protocol.n_rotations == 15

    # Each rotation is a Z rotation on a product of the initial blocks. The 15
    # rotations of a 15-to-1 circuit act on 15 distinct products.
    parity = [1 << b for b in range(5)]
    rotations = []
    for instruction in to_star_circuit(protocol):
        if instruction["gate"] == "Rz":
            assert instruction["params"]["theta"] == pytest.approx(math.pi / 4)
            rotations += [parity[b] for b in instruction["targets"]]
        else:
            for control, target in instruction["targets"]:
                parity[target] ^= parity[control]
    assert len(set(rotations)) == 15


def test_sixteen_patch_protocol():
    protocol = load_protocol(PROTOCOL_PATHS["16patch"])
    assert protocol.n_blocks == 16 and protocol.n_rotations == 15
    assert protocol.output_blocks == (0,)
    kinds = [type(layer) for layer in protocol.layers]
    assert kinds == [CnotLayer] * 4 + [RzLayer, MeasureLayer]
    # No routing is written: the control visits the target and returns, so the
    # blocks never change site.
    for layer in protocol.layers[:4]:
        assert layer.moved == tuple(control for control, _ in layer.pairs)
        assert layer.next_order == tuple(range(16))
    # On the 4 x 4 block every layer is one rigid shift: one AOD pass.
    sites, _ = footprint_layout(16, 1, 4)
    for layer in protocol.layers[:4]:
        moves = [(c, sites[c], sites[t]) for c, t in layer.pairs]
        assert len(batch_moves(moves)) == 1


def test_routing_keeps_stationary_operand_on_the_interaction_site():
    protocol = load_protocol()
    order = list(protocol.initial_order)
    for layer in protocol.layers:
        if not isinstance(layer, CnotLayer):
            continue
        for (control, target), mover, site in zip(layer.pairs, layer.moved, layer.sites):
            stationary = target if mover == control else control
            assert order[site] == stationary
        assert sorted(layer.next_order) == [0, 1, 2, 3, 4]
        order = list(layer.next_order)
    assert order == [2, 1, 0, 4, 3]


def test_inconsistent_routing_is_rejected(tmp_path):
    with open(DEFAULT_PROTOCOL_PATH) as f:
        raw = json.load(f)
    raw["layers"][1][0]["site"] = 4
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="stationary block"):
        load_protocol(str(path))


# ------------------------------------------------------------ building blocks
def test_aod_batches_never_cross_or_merge():
    swap = [(0, (0, 0), (1, 0)), (1, (1, 0), (0, 0))]
    assert len(batch_moves(swap)) == 2
    shift = [(0, (0, 0), (1, 0)), (1, (1, 0), (3, 0))]
    assert len(batch_moves(shift)) == 1
    split = [(0, (2, 0), (1, 0)), (1, (2, 0), (3, 0))]
    assert len(batch_moves(split)) == 2


def test_aod_calendar_books_gaps():
    calendar = AodCalendar(1)
    calendar.add(0, 1.0, 2.0)
    assert calendar.book(0.0, 0.5) == (0, 0.0)  # fits before
    assert calendar.book(0.4, 0.8) == (0, 2.0)  # too long for the gap left


def test_se_epochs_never_overlap_and_merge_by_stream():
    se = SeCalendar(1.0)
    assert se.book(0.0, "dynamic", merge=False) == 0.0
    # Independent dispatch: the static round queues behind the dynamic one.
    assert se.book(0.3, "static", merge=False) == 1.0
    # A stream rides on its own epoch that is about to start.
    assert se.book(0.6, "static", merge=False) == 1.0
    assert len(se.epochs) == 2
    # Merged: a request rides on an epoch of the other stream.
    merged = SeCalendar(1.0)
    merged.book(1.0, "dynamic", merge=True)
    assert merged.book(0.5, "static", merge=True) == 1.0
    assert merged.book(0.0, "static", merge=True) == 0.0  # a free slot comes first
    starts = sorted(start for start, _ in merged.epochs)
    assert all(b - a >= 1.0 - 1e-9 for a, b in zip(starts, starts[1:]))


def test_layouts():
    sites, patches = footprint_layout(5, 2, 10, "alternating")
    assert sites == [(s, 0) for s in range(5)] + [(s, 2) for s in range(5)]
    assert patches == [(s, 1) for s in range(5)] + [(s, 3) for s in range(5)]
    sites, patches = footprint_layout(5, 2, 10, "split")
    assert sites == [(s, 0) for s in range(5)] + [(s, 1) for s in range(5)]
    assert patches == [(s, 2) for s in range(5)] + [(s, 3) for s in range(5)]
    # One factory with one resource row: the two layouts are the same machine.
    assert footprint_layout(5, 1, 5, "split") == footprint_layout(5, 1, 5, "alternating")
    # One factory, three resource rows: the lane sits between them.
    sites, patches = footprint_layout(5, 1, 15, "alternating")
    assert {y for _, y in sites} == {1} and {y for _, y in patches} == {0, 2, 3}
    # Sixteen-patch factory: a 4 x 4 block, resource patches around it.
    sites, patches = footprint_layout(16, 1, 9)
    assert set(sites) == {(x, y) for x in range(4) for y in range(4)}
    assert len(set(patches)) == 9 and not set(patches) & set(sites)
    # Two sixteen-patch factories side by side.
    sites, patches = footprint_layout(16, 2, 8)
    assert len(set(sites)) == 32 and {x for x, _ in sites[16:]} == {5, 6, 7, 8}
    assert set(patches) == {(4, y) for y in range(4)} | {(9, y) for y in range(4)}
    with pytest.raises(ValueError):
        footprint_layout(5, 2, 10, "checkerboard")


def test_failed_t_teleportation_default_is_an_s_gate():
    tracker = QubitAngleTracker(
        qubit_id=1, target_angle=round(math.pi / 4, 7), factory_limit=5, code_distance=9
    )
    success, insert_s = tracker.update_rus_state(False)
    assert not success and insert_s and tracker.target_angle == 0.0


def test_s_correction_as_a_resource_state(s_as_resource):
    """T fails -> teleport an S state; S fails -> Z (Pauli frame)."""
    tracker = QubitAngleTracker(
        qubit_id=1, target_angle=round(math.pi / 4, 7), factory_limit=5, code_distance=9
    )
    assert tracker.get_angle_level(1) == pytest.approx(math.pi / 2, abs=1e-6)
    assert tracker.get_angle_level(2) == 0.0
    success, insert_s = tracker.update_rus_state(False)
    assert not success and not insert_s
    assert tracker.target_angle == pytest.approx(math.pi / 2, abs=1e-6)
    success, insert_s = tracker.update_rus_state(False)
    assert not insert_s and tracker.target_angle == 0.0


# ------------------------------------------------------------------ scheduler
def _check_machine_invariants(layers, n_aods):
    events = _events(layers)
    # SE is one shared resource: epochs have one length and never overlap.
    starts = sorted({round(e["start_time"], 9) for e in events if e["operation"] in ("SE", "SE_q")})
    assert all(b - a >= 1.0 - 1e-6 for a, b in zip(starts, starts[1:]))
    # SE is a global operation: no move, injection or readout runs during an
    # epoch.
    for event in events:
        if event["operation"] in ("move", "return_move", "Rz", "Rz_q", "measure"):
            assert not [
                start for start in starts
                if start < event["end_time"] - 1e-9 and start + 1.0 > event["start_time"] + 1e-9
            ], event["operation"]  # fmt: skip
    # No AOD carries two moves at once.
    moves = sorted(
        (e["aod_assignment"], e["start_time"], e["end_time"])
        for e in events
        if e["operation"] in ("move", "return_move")
    )
    assert all(aod < n_aods for aod, _, _ in moves)
    for (aod0, _, end0), (aod1, start1, _) in zip(moves, moves[1:]):
        assert aod0 != aod1 or start1 >= end0 - 1e-9
    # Gates are bare.
    for event in events:
        if event["operation"] == "CNOT":
            assert event["end_time"] == event["start_time"]


@pytest.mark.parametrize("options", SETTINGS)
@pytest.mark.parametrize("n_factories", [1, 2, 3])
@pytest.mark.parametrize("layout", ["alternating", "split"])
def test_every_setting(distillation_model, options, n_factories, layout):
    for seed in range(3):
        layers, profile = _run(options, seed, n_factories=n_factories, layout=layout)
        _check_machine_invariants(layers, 2)
        for lane in range(n_factories):
            own = sorted(
                (l for l in layers if l.get("lane") == lane),
                key=lambda l: (l["start_time"], l["end_time"]),
            )
            assert [l["kind"] for l in own] == (
                ["rz"] + ["cnot"] * 4 + ["rz"] + ["cnot"] * 4 + ["rz"] + ["cnot"] * 2
                + ["measure"]
            )
            for before, after in zip(own, own[1:]):
                assert after["start_time"] >= before["end_time"] - 1e-9
            assert own[-1]["end_time"] == pytest.approx(profile["lane_times"][lane][0])
        # One T teleportation per rotation; a failed one costs a transversal
        # S, never a second resource state.
        # (The five rotations of the opening layer are direct injections.)
        n_rotations = 10 * n_factories
        assert profile["n_teleportations"] == n_rotations
        assert profile["n_s_preparations"] == 0
        assert profile["n_s_corrections"] <= n_rotations
        assert profile["n_t_preparations"] >= n_rotations
        assert profile["footprint"] == 10 * n_factories
        # The S follows the SE round of the teleportation and is followed by
        # an SE round of its own: a correction costs one more QEC cycle.
        events = list(_events(layers))
        rounds = [e for e in events if e["operation"] == "SE_q"]
        for event in events:
            if event["operation"] == "S":
                assert event["end_time"] == event["start_time"]
                for block in event["targets"]:
                    own_rounds = [r for r in rounds if block in r["targets"]]
                    assert any(abs(r["end_time"] - event["start_time"]) < 1e-9 for r in own_rounds)
                    assert any(r["start_time"] >= event["start_time"] - 1e-9 for r in own_rounds)


def test_s_resource_option_still_runs(s_as_resource):
    layers, profile = _run(ROUTED, n_factories=2)
    _check_machine_invariants(layers, 2)
    assert 30 <= profile["n_teleportations"] <= 60
    assert profile["n_s_corrections"] == 0


def test_lockstep_factories_share_every_layer_and_aod_pass(distillation_model):
    layers, profile = _run(ROUTED, n_factories=3)
    routed = [l for l in layers if l["kind"] == "cnot"]
    for lane in (1, 2):
        assert [l["start_time"] for l in routed if l["lane"] == lane] == [
            l["start_time"] for l in routed if l["lane"] == 0
        ]
    first = next(l for l in routed if l["log"])
    approach = [e for e in first["log"] if e["operation"] == "move"]
    assert len(approach) == 1 and len(approach[0]["targets"]) == 3  # one AOD pass
    assert profile["mean_lane_time"] == pytest.approx(profile["total_time"])


def test_async_factories_leave_their_t_layer_on_their_own(distillation_model):
    apart = 0
    for seed in range(10):
        layers, _ = _run(ASYNC, seed, n_factories=2)
        ends = sorted(
            (l["end_time"], l["lane"]) for l in layers if l["kind"] == "rz"
        )
        first_layer = [l for l in layers if l["kind"] == "rz" and l["start_time"] == 0.0]
        a, b = (l["end_time"] for l in first_layer)
        apart += abs(a - b) > 1e-6
        # Each lane starts its first routed layer when its own T layer ends.
        for layer in first_layer:
            routed = min(
                l["start_time"]
                for l in layers
                if l["kind"] == "cnot" and l["lane"] == layer["lane"]
            )
            assert routed == pytest.approx(layer["end_time"])
        assert ends
    assert apart >= 3


def test_static_schedule_is_on_demand_and_real_time_prepares_ahead(distillation_model):
    def first_preparation_of_later_layers(options):
        layers, _ = _run(options, n_factories=2)
        starts = sorted({l["start_time"] for l in layers if l["kind"] == "rz"})[1:]
        pool = next(l["log"] for l in layers if l["kind"] == "pool")
        leads = []
        for start in starts:
            before = [
                e for e in pool if e["operation"] == "Rz" and e["end_time"] <= start + 1e-9
            ]
            ends = sorted({l["end_time"] for l in layers if l["kind"] == "rz"})
            previous = max(t for t in ends if t <= start)
            leads.append(any(e["start_time"] >= previous for e in before))
        return leads

    assert first_preparation_of_later_layers(STATIC) == [False, False]
    assert first_preparation_of_later_layers(MERGED) == [True, True]


def test_static_schedule_never_shares_a_resource_patch(distillation_model):
    for seed in range(5):
        layers, _ = _run(STATIC, seed, n_factories=3)
        for event in _events(layers):
            if event["operation"] == "CNOT" and event["factories"]:
                for patch, block in zip(event["factories"], event["targets"]):
                    assert patch // 5 == block // 5


def test_merging_se_needs_fewer_epochs_and_less_time(distillation_model):
    vanilla = [_run(VANILLA, seed, n_factories=2)[1] for seed in range(40)]
    merged = [_run(MERGED, seed, n_factories=2)[1] for seed in range(40)]
    mean = lambda rows, key: np.mean([r[key] for r in rows])  # noqa: E731
    assert mean(merged, "n_se_epochs") < mean(vanilla, "n_se_epochs")
    assert mean(merged, "total_time") < mean(vanilla, "total_time")


def test_lane_patches_get_their_se_rounds(distillation_model):
    for options in SETTINGS:
        worst = 0.0
        for seed in range(6):
            layers, _ = _run(options, seed, n_factories=2)
            last = {b: 0.0 for b in range(10)}
            for event in sorted(_events(layers), key=lambda e: e["start_time"]):
                if event["operation"] != "SE_q":
                    continue
                for block in event["targets"]:
                    worst = max(worst, event["start_time"] - last[block])
                    last[block] = event["end_time"]
        # The hard bound, plus queueing behind other epochs and moves.
        assert worst <= SE_INTERVAL + 4.0


@pytest.mark.parametrize("patches", [4, 9, 14])
def test_sixteen_patch_factory(distillation_model, patches):
    for seed in range(3):
        layers, profile = _run(
            ROUTED, seed, variant="16patch", n_resource_patches=patches, repeats=2
        )
        _check_machine_invariants(layers, 2)
        assert profile["footprint"] == 16 + patches
        assert profile["n_outputs"] == 2
        assert profile["n_teleportations"] == 30


@pytest.mark.parametrize("n_factories,patches", [(1, 15), (2, 10), (3, 5), (3, 15)])
@pytest.mark.parametrize("options", [ROUTED, ASYNC])
def test_any_number_of_resource_patches(distillation_model, options, n_factories, patches):
    for seed in range(3):
        layers, profile = _run(
            options, seed, n_factories=n_factories, n_resource_patches=patches, repeats=3
        )
        _check_machine_invariants(layers, 2)
        assert profile["n_outputs"] == 3 * n_factories
        assert all(len(times) == 3 for times in profile["lane_times"])
        bound = theoretical_bound(
            load_protocol(), n_factories, patches,
            preparation_success=0.5, teleportation_success=0.5,
        )  # fmt: skip
        assert profile["footprint"] == bound["footprint"]


def test_static_schedule_needs_one_patch_per_lane_patch(distillation_model):
    with pytest.raises(ValueError):
        _run(STATIC, n_factories=2, n_resource_patches=5)


def test_theoretical_bound():
    protocol = load_protocol()
    bound = theoretical_bound(
        protocol, 1, 5, preparation_success=0.5, teleportation_success=0.5
    )
    # 15 rotations x 6 cycles / 0.5 = 180 patch-cycles per output; the five
    # rotations of the opening layer are direct injections.
    assert bound["patch_cycles_of_generation_per_output"] == pytest.approx(180)
    assert bound["n_direct_rotations"] == 5
    # 10 CNOT layers + 2 teleported T layers + readout, one cycle each, and a
    # second cycle per teleported layer when any of its five rotations needs
    # the S correction (probability 1 - 0.5 ** 5).
    circuit = 10 + 2 * (2 - 0.5**5) + 1
    assert bound["circuit_limit"] == pytest.approx(circuit)
    # The five lane patches prepare for w cycles, the five resource patches
    # all the time: 5 (w + C) + 5 w = 180.
    window = (180 - 5 * circuit) / 10
    assert bound["lane_preparation_window"] == pytest.approx(window)
    assert bound["cycles_per_attempt"] == pytest.approx(window + circuit)
    assert bound["spacetime_per_output"] == pytest.approx(10 * (window + circuit))
    # Plenty of resource patches: the circuit is the limit.
    rich = theoretical_bound(
        protocol, 1, 25, preparation_success=0.5, teleportation_success=0.5
    )
    assert rich["cycles_per_attempt"] == pytest.approx(circuit)
    assert rich["regime"] == "circuit"
    # Few resource patches: the lanes supply all five direct states (a window
    # of one state, 12 cycles) and the pool the ten teleported ones.
    poor = theoretical_bound(
        protocol, 3, 5, preparation_success=0.5, teleportation_success=0.5
    )
    assert poor["lane_preparation_window"] == pytest.approx(12)
    assert poor["cycles_per_attempt"] == pytest.approx(3 * 10 * 12 / 5)
    # No direct injection in the 16-patch factory: max(circuit, n N c / R).
    large = theoretical_bound(
        load_protocol(PROTOCOL_PATHS["16patch"]), 1, 4,
        preparation_success=0.5, teleportation_success=0.5,
    )  # fmt: skip
    assert large["n_direct_rotations"] == 0
    assert large["cycles_per_attempt"] == pytest.approx(15 * 12 / 4)
    # S as a resource state: 1.5 states per teleported rotation, a second
    # round per teleported T layer.
    costly = theoretical_bound(
        protocol, 1, 5, preparation_success=0.5, teleportation_success=0.5,
        s_correction_via_resource=True,
    )  # fmt: skip
    assert costly["circuit_limit"] == pytest.approx(10 + 2 * (2 - 0.5**5) + 1)
    assert costly["cycles_per_attempt"] == pytest.approx(15 * 12 / 5)


def test_direct_injection_of_the_opening_layer(distillation_model):
    """The five T states of the opening ``PrepareT`` layer are not teleported:
    lane patches prepare in place, and real-time control also moves in states
    held by resource patches."""
    for seed in range(5):
        layers, profile = _run(STATIC, seed, n_factories=2, repeats=2)
        # Static: every lane patch prepares itself, nothing moves in.
        assert profile["n_move_ins"] == 0
        assert profile["n_direct_preparations"] >= 2 * 2 * 5
        opening = [l for l in layers if l["kind"] == "rz" and l["start_time"] == 0.0]
        pool = next(l["log"] for l in layers if l["kind"] == "pool")
        first_end = max(l["end_time"] for l in opening)
        assert not [
            e for e in pool
            if e["operation"] in ("CNOT", "move") and e["start_time"] < first_end - 1e-9
        ]  # fmt: skip
        # The layer ends with a preparation round: a multiple of six cycles.
        assert (first_end / 6) == pytest.approx(round(first_end / 6))

        layers, profile = _run(ROUTED, seed, n_factories=2, repeats=2)
        _check_machine_invariants(layers, 2)
        # Ten of the fifteen rotations of an attempt are teleported; a failed
        # teleportation is corrected by a transversal S, not a second state.
        assert profile["n_teleportations"] == 2 * 2 * 10
        assert profile["n_move_ins"] > 0
        pool = next(l["log"] for l in layers if l["kind"] == "pool")
        closed = sum(len(e["targets"]) for e in pool if e["operation"] == "move_in")
        failed = sum(len(e["targets"]) for e in pool if e["operation"] == "TMR_fail_q")
        # Every opening rotation is closed by a move-in or an own success.
        assert closed + profile["n_direct_preparations"] - failed == 2 * 2 * 5
        # States move in only when they complete the layer: no preparation in
        # place follows a move-in before the readout, and no SE round or
        # preparation runs on the machine while the states move.
        events = [e for l in layers for e in l["log"]]
        readouts = sorted(e["start_time"] for e in events if e["operation"] == "measure")
        for move_in in (e for e in pool if e["operation"] == "move_in"):
            arrival = move_in["start_time"]
            readout = next(t for t in readouts if t > arrival)
            assert not [
                e for e in pool
                if e["operation"] == "Rz_q" and arrival - 1e-9 <= e["start_time"] < readout
            ]  # fmt: skip
            start = max(
                e["start_time"] for e in pool
                if e["operation"] == "move" and e["end_time"] <= arrival + 1e-9
                and set(e["factories"]) & set(move_in["factories"])
            )  # fmt: skip
            assert not [
                e for e in events
                if e["operation"] in ("SE", "SE_q", "Rz", "Rz_q")
                and e["start_time"] < arrival - 1e-9 and e["end_time"] > start + 1e-9
            ]  # fmt: skip


def test_simulation_never_beats_the_bound(distillation_model):
    for variant, n, patches in [
        ("16patch", 1, 4), ("16patch", 2, 8), ("5patch", 3, 5), ("5patch", 2, 20)
    ]:  # fmt: skip
        protocol = load_protocol(PROTOCOL_PATHS[variant])
        bound = theoretical_bound(
            protocol, n, patches, preparation_success=0.5, teleportation_success=0.5
        )
        cost = np.mean(
            [
                _run(ROUTED, seed, variant=variant, n_factories=n,
                     n_resource_patches=patches, repeats=4)[1]["spacetime_per_output"]
                for seed in range(20)
            ]
        )  # fmt: skip
        assert cost >= bound["spacetime_per_output"]


def test_kinematic_model_matches_the_nature_transport_point():
    """Bluvstein et al., Nature 604, 451 (2022): atom loss sets in when an atom
    moves 55 um in 200 us under constant jerk."""
    p = set_transport_model("kinematic", code_distance=1, site_spacing_m=55e-6)
    try:
        assert p["one_step_leg_s"] == pytest.approx(200e-6)
        # Constant jerk, a(t) = j t on [-T/2, T/2]: D = j T^3 / 12 and the peak
        # acceleration is 6 D / T^2. At fixed heating (D / T^2 constant) the
        # move time is sqrt(6 D / a_peak), the same sqrt(D) law.
        a_peak = 6 * 55e-6 / 200e-6**2
        for distance in (12e-6, 108e-6, 432e-6):
            leg = 2 * math.sqrt(distance / 5500.0)
            assert leg == pytest.approx(math.sqrt(6 * distance / a_peak))
    finally:
        set_transport_model("linear")
