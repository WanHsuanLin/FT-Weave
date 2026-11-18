"""Factory protocols for surface-code distillation.

A protocol file holds only the circuit: a name, the initial block order on the
lane sites, the output blocks and the gate layers. Every block is one
surface-code patch holding one logical qubit, so the protocol is a STAR
circuit on ``n_blocks`` logical qubits:

* ``PrepareT`` / ``TGate`` layers (``{"type", "block"}``) are ``Rz(pi/4)``
  layers, served by the STAR analog-rotation factories (a failed
  teleportation is corrected by an S gate).
* ``TransversalCNOT`` layers (``{"type", "control", "target"}`` and optionally
  ``"moved"``, ``"site"``) carry their own static routing: ``moved`` names the
  operand that travels, ``site`` the lane site where the pair interacts, and
  the layer's ``MoveBlock`` entries (``{"type", "block", "site"}``) give the
  site every block occupies once the layer has separated. That routing is
  adopted as written. Without ``moved`` the control visits the target and
  returns.
* The final ``MeasureZ`` / ``MeasureX`` layer (``{"type", "block"}``) is the
  verification readout.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

DEFAULT_PROTOCOL_PATH = os.path.join(os.path.dirname(__file__), "15-to-1-5patch.json")
#: The two 15-to-1 variants: five patches (rotations spread over three T
#: layers) and sixteen patches (fifteen measured patches plus the output, all
#: rotations in one T layer).
PROTOCOL_PATHS = {
    "5patch": DEFAULT_PROTOCOL_PATH,
    "16patch": os.path.join(os.path.dirname(__file__), "15-to-1-16patch.json"),
}

ANGLE_T = math.pi / 4


@dataclass(frozen=True)
class RzLayer:
    """``Rz(angle)`` on every listed block (``PrepareT`` or ``TGate``)."""

    blocks: tuple[int, ...]
    angle: float
    source: str  # "PrepareT" or "TGate"


@dataclass(frozen=True)
class CnotLayer:
    """Transversal CNOTs with the routing written in the protocol.

    ``pairs[i] = (control, target)``; ``moved[i]`` is the block that travels to
    lane site ``sites[i]``, where the other operand sits. ``next_order[s]`` is
    the block on lane site ``s`` after the layer has separated.
    """

    pairs: tuple[tuple[int, int], ...]
    moved: tuple[int, ...]
    sites: tuple[int, ...]
    next_order: tuple[int, ...]


@dataclass(frozen=True)
class MeasureLayer:
    blocks: tuple[int, ...]
    basis: str  # "Z" or "X"


Layer = RzLayer | CnotLayer | MeasureLayer


@dataclass(frozen=True)
class DistillationProtocol:
    name: str
    n_blocks: int
    #: ``initial_order[s]`` is the block on lane site ``s`` at the start.
    initial_order: tuple[int, ...]
    output_blocks: tuple[int, ...]
    layers: tuple[Layer, ...]

    @property
    def n_rotations(self) -> int:
        return sum(len(l.blocks) for l in self.layers if isinstance(l, RzLayer))


def _cnot_layer(ops: list[dict], order: list[int], where: str) -> CnotLayer:
    """Read one CNOT layer and check its routing against the current order."""
    site_of = {block: site for site, block in enumerate(order)}
    pairs, moved, sites = [], [], []
    for op in ops:
        if op["type"] != "TransversalCNOT":
            continue
        control, target = int(op["control"]), int(op["target"])
        if op.get("moved") is None:
            # No routing written: the control visits the target and returns.
            mover, site = control, site_of[target]
        else:
            mover = control if op["moved"] == "control" else target
            site = int(op["site"])
        stationary = target if mover == control else control
        if site_of[stationary] != site:
            raise ValueError(
                f"{where}: CNOT {control}->{target} interacts at lane site {site}, "
                f"but its stationary block {stationary} is on site {site_of[stationary]}"
            )
        pairs.append((control, target))
        moved.append(mover)
        sites.append(site)
    busy = [b for pair in pairs for b in pair]
    if len(set(busy)) != len(busy):
        raise ValueError(f"{where}: a block takes part in two CNOTs of one layer")

    # Blocks named by a MoveBlock end on that site; the others stay (a moved
    # operand returns to the site it came from).
    next_site = dict(site_of)
    for op in ops:
        if op["type"] == "MoveBlock":
            next_site[int(op["block"])] = int(op["site"])
    if sorted(next_site.values()) != list(range(len(order))):
        raise ValueError(f"{where}: after its MoveBlocks two blocks share a site")
    next_order = [0] * len(order)
    for block, site in next_site.items():
        next_order[site] = block
    return CnotLayer(tuple(pairs), tuple(moved), tuple(sites), tuple(next_order))


def load_protocol(path: str | None = None) -> DistillationProtocol:
    """Load a factory protocol JSON as a surface-code STAR distillation circuit."""
    with open(path or DEFAULT_PROTOCOL_PATH) as f:
        raw = json.load(f)
    raw_layers = raw["layers"]

    n_blocks = 1 + max(
        int(op[key])
        for layer in raw_layers
        for op in layer
        for key in ("block", "control", "target")
        if key in op
    )
    order = [int(b) for b in raw.get("initial_block_order") or range(n_blocks)]
    if sorted(order) != list(range(n_blocks)):
        raise ValueError("initial_block_order must list every block exactly once")
    initial_order = tuple(order)

    layers: list[Layer] = []
    for index, ops in enumerate(raw_layers):
        where = f"layer {index}"
        types = {op["type"] for op in ops}
        if types <= {"PrepareT"} or types <= {"TGate"}:
            layers.append(
                RzLayer(
                    blocks=tuple(int(op["block"]) for op in ops),
                    angle=ANGLE_T,
                    source=next(iter(types)),
                )
            )
        elif types <= {"RzGate"}:
            for op in ops:
                if any(not math.isclose(a, ANGLE_T) for a in op["angles"]):
                    raise ValueError(f"{where}: only pi/4 RzGate layers are supported")
            layers.append(
                RzLayer(tuple(int(op["block"]) for op in ops), ANGLE_T, "TGate")
            )
        elif types <= {"TransversalCNOT", "MoveBlock"} and "TransversalCNOT" in types:
            layer = _cnot_layer(ops, order, where)
            layers.append(layer)
            order = list(layer.next_order)
        elif types <= {"MeasureZ"} or types <= {"MeasureX"}:
            if index != len(raw_layers) - 1:
                raise ValueError(f"{where}: the readout must be the last layer")
            layers.append(
                MeasureLayer(
                    blocks=tuple(int(op["block"]) for op in ops),
                    basis="Z" if types == {"MeasureZ"} else "X",
                )
            )
        else:
            raise ValueError(f"{where}: unsupported operations {sorted(types)}")

    return DistillationProtocol(
        name=raw.get("name", "distillation"),
        n_blocks=n_blocks,
        initial_order=initial_order,
        output_blocks=tuple(int(b) for b in raw["output_blocks"]),
        layers=tuple(layers),
    )


def to_star_circuit(protocol: DistillationProtocol) -> list[dict]:
    """The protocol as layer instructions of the Clifford+Rz circuit IR.

    Every block starts in ``|+>``; the readout layer is not part of the IR. The
    routing is dropped here (see ``CnotLayer`` for it).
    """
    circuit: list[dict] = []
    for layer in protocol.layers:
        if isinstance(layer, RzLayer):
            circuit.append(
                {
                    "gate": "Rz",
                    "targets": list(layer.blocks),
                    "params": {"theta": layer.angle},
                }
            )
        elif isinstance(layer, CnotLayer):
            circuit.append({"gate": "CNOT", "targets": list(layer.pairs), "params": {}})
    return circuit
