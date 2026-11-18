"""Fully static (compile-time) factory assignment shared by STAR and T-cultivation.

The static baseline fixes, once per rotation layer, which factories work for
which logical qubit, so that neither resource assignment nor routing needs a
runtime algorithm: the runtime only supplies the mask of factories that hold a
resource, and the predefined row-by-row moves are activated accordingly.
"""

from __future__ import annotations

UNOWNED = -1


def static_factory_owners(
    target_qubits,
    logic_qubit_locations: list[tuple[int, int]],
    n_factories: int,
) -> dict[int, int]:
    """Map every factory to the qubit it serves for the whole layer.

    Factory ``i`` sits at the layout position matching logical qubit ``i``.

    * Every target qubit keeps its own factory (one-to-one).
    * If the layer needs fewer resources than there are factories
      (``n_factories // n_targets >= 2``, e.g. a ZZ layer rotates half of the
      qubits), the factories of the non-target qubits are handed out as well,
      up to ``n_factories // n_targets`` factories per target. The mapping
      preserves rows: a spare factory goes to the nearest target in its own
      row, or, when its row holds no target, to the target of its own column in
      the nearest row. A row of factories therefore serves a row of qubits and
      the row-by-row moves stay conflict free.

    Factories left without a qubit map to ``UNOWNED`` and stay idle.
    """
    targets = sorted(int(q) for q in target_qubits)
    owners = {f: UNOWNED for f in range(n_factories)}
    if not targets:
        return owners
    if targets[-1] >= n_factories:
        raise ValueError("the static schedule needs one factory per logical qubit")
    for q in targets:
        owners[q] = q
    per_qubit = n_factories // len(targets)
    if per_qubit < 2:
        return owners

    extra = {q: per_qubit - 1 for q in targets}
    target_set = set(targets)
    for f in range(min(n_factories, len(logic_qubit_locations))):
        if f in target_set:
            continue
        x_f, y_f = logic_qubit_locations[f]
        best = None
        for q in targets:
            if extra[q] <= 0:
                continue
            x_q, y_q = logic_qubit_locations[q]
            if y_q == y_f:
                key = (0, abs(x_q - x_f), q)
            elif x_q == x_f:
                key = (1, abs(y_q - y_f), q)
            else:
                continue  # would break the row-to-row pattern
            if best is None or key < best[0]:
                best = (key, q)
        if best is not None:
            owners[f] = best[1]
            extra[best[1]] -= 1
    return owners
