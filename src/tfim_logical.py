from numbers import Real


def lattice_index(x, y, L):
    return x + y * L


def _rz_params(targets, theta) -> dict:
    """Rz params for half-angle(s) ``theta``: a scalar shared by all targets,
    or a sequence giving one value per target (nonuniform workload)."""
    if isinstance(theta, Real):
        return {"theta": 2 * theta}
    assert len(theta) == len(targets)
    return {"angles": {int(q): 2 * float(t) for q, t in zip(targets, theta)}}


def _require_uniform(theta) -> None:
    if not isinstance(theta, Real):
        raise NotImplementedError(
            "Per-qubit angles are only supported for the logical circuit."
        )


def add_zz_layer(qc: list, pairs, theta, logical=False):
    """
    Add ZZ layer using CZ and H decomposition of CX.

    CX-RZ-CX  →  H CZ RX CZ H

    ``theta`` is a scalar, or one value per pair (applied to the pair's target).
    """
    targets = [j for i, j in pairs]
    if logical:
        qc.append(
            {
                "gate": "CNOT",
                "targets": pairs,
                "params": {},
            }
        )
        qc.append(
            {
                "gate": "Rz",
                "targets": targets,
                "params": _rz_params(targets, theta),
            }
        )
        qc.append(
            {
                "gate": "CNOT",
                "targets": pairs,
                "params": {},
            }
        )
    else:
        _require_uniform(theta)
        qc.append(
            {
                "gate": "H",
                "targets": targets,
                "params": {},
            }
        )
        qc.append(
            {
                "gate": "CZ",
                "targets": pairs,
                "params": {},
            }
        )
        qc.append(
            {
                "gate": "Rx",
                "targets": targets,
                "params": {"theta": 2 * theta},
            }
        )
        qc.append(
            {
                "gate": "CZ",
                "targets": pairs,
                "params": {},
            }
        )
        qc.append(
            {
                "gate": "H",
                "targets": targets,
                "params": {},
            }
        )


def add_transverse_field_layer(qc: list, n_qubits: int, theta: float, logical=False):
    """
    Add transverse field (X) layer.

    For logical: H-Rz-H decomposition
    For physical: Rx gate
    """
    targets = [q for q in range(n_qubits)]
    if logical:
        qc.append(
            {
                "gate": "H",
                "targets": targets,
                "params": {},
            }
        )
        qc.append(
            {
                "gate": "Rz",
                "targets": targets,
                "params": _rz_params(targets, theta),
            }
        )
        qc.append(
            {
                "gate": "H",
                "targets": targets,
                "params": {},
            }
        )
    else:
        _require_uniform(theta)
        qc.append(
            {
                "gate": "Rx",
                "targets": targets,
                "params": {"theta": 2 * theta},
            }
        )


def cancel_hadamard(qc: list) -> list:
    """
    Merge consecutive H instructions and cancel out pairs on the same qubits.
    Two H gates applied to the same qubit cancel out.

    Example:
        {H, targets:[0, 1, 2]}, {H, targets:[0, 1, 3]}, {H, targets:[3, 4]}
        -> {H, targets:[2, 4]}

    Args:
        qc: List of instruction dictionaries

    Returns:
        New list of instructions with consecutive H gates merged and cancelled
    """
    new_qc = []
    i = 0

    while i < len(qc):
        if qc[i]["gate"] != "H":
            new_qc.append(qc[i])
            i += 1
        else:
            # Collect all consecutive H gates
            h_targets = set(qc[i]["targets"])
            j = i + 1

            while j < len(qc) and qc[j]["gate"] == "H":
                # XOR operation: add new targets, remove duplicates (cancellation)
                current_targets = set(qc[j]["targets"])
                h_targets = h_targets.symmetric_difference(current_targets)
                j += 1

            # Add merged H instruction if there are remaining targets
            if h_targets:
                new_qc.append(
                    {
                        "gate": "H",
                        "targets": sorted(list(h_targets)),
                        "params": {},
                    }
                )

            i = j

    return new_qc


def generate_one_layer_2d_tfim_circuit_cz(
    n_qubits: int,
    qubit_layout: tuple,
    J,
    h,
    dt,
    logical=False,
    periodic=True,
    order=1,
    disorder: float = 0.0,
    disorder_rng=None,
    angle_range: tuple[float, float] | None = None,
):
    """
    2D TFIM circuit using CZ-native interactions.
    Internal H gates from CX decomposition are cancelled.

    With periodic=True, couplings wrap around both lattice dimensions.
    For the even/odd ZZ matching schedule to keep each Rz sublayer at N/2
    targets, the lattice must be even-by-even.

    Args:
        n_qubits: Number of qubits
        qubit_layout: Tuple of (rows, cols) for the qubit lattice
        J: ZZ coupling strength
        h: Transverse field strength
        dt: Time step
        logical: Whether to use logical (CNOT-based) gates
        periodic: Whether to use periodic boundary conditions
        order: Trotter order (1 for first-order, 2 for second-order)
        disorder: Width W of the random coefficients. With W > 0 every bond
            gets J_ij = J * (1 + u_ij) and every site h_i = h * (1 + u_i),
            u ~ Uniform(-W, W), so all rotation angles are distinct while the
            circuit structure and the mean angle are unchanged. Logical only.
        disorder_rng: numpy Generator for the coefficients (required if W > 0
            or ``angle_range`` is given).
        angle_range: ``(lo, hi)``. Every Rz rotation angle is drawn uniformly
            from this range instead of following from J, h and dt: one angle
            per bond and one per site (shared by both half X layers of the
            second-order step). This corresponds to couplings
            ``J_ij = theta_ij / (2 dt)`` and fields ``h_i = theta_i / dt``
            (second order). Logical only; excludes ``disorder``.
    """

    qc: list[dict] = []

    theta_zz = J * dt
    theta_x = h * dt

    horizontal_even = []
    horizontal_odd = []
    vertical_even = []
    vertical_odd = []
    row, col = qubit_layout

    if periodic and (row % 2 != 0 or col % 2 != 0):
        raise ValueError(
            "Periodic scheduling requires an even-by-even lattice so each ZZ Rz layer acts on half the qubits."
        )

    for x in range(col):
        for y in range(row):

            if periodic or y < row - 1:
                q1 = lattice_index(x, y, col)
                q2 = lattice_index(x, (y + 1) % row, col)
                if y % 2 == 0:
                    vertical_even.append((q1, q2))
                else:
                    vertical_odd.append((q1, q2))

            if periodic or x < col - 1:
                q1 = lattice_index(x, y, col)
                q2 = lattice_index((x + 1) % col, y, col)
                if x % 2 == 0:
                    horizontal_even.append((q1, q2))
                else:
                    horizontal_odd.append((q1, q2))

    theta_x_half = theta_x / 2
    zz_thetas = {
        "he": theta_zz,
        "ho": theta_zz,
        "ve": theta_zz,
        "vo": theta_zz,
    }
    if angle_range is not None:
        if disorder > 0:
            raise ValueError("give either disorder or angle_range")
        if disorder_rng is None:
            raise ValueError("angle_range requires disorder_rng")
        lo, hi = angle_range

        def _half_angles(n):
            # The Rz angle is twice the value passed to the layer builders.
            return disorder_rng.uniform(lo, hi, size=n) / 2

        theta_x_half = _half_angles(n_qubits)
        theta_x = 2 * theta_x_half
        zz_thetas = {
            "he": _half_angles(len(horizontal_even)),
            "ho": _half_angles(len(horizontal_odd)),
            "ve": _half_angles(len(vertical_even)),
            "vo": _half_angles(len(vertical_odd)),
        }
    elif disorder > 0:
        if disorder_rng is None:
            raise ValueError("disorder > 0 requires disorder_rng")

        def _scale(n):
            return 1.0 + disorder_rng.uniform(-disorder, disorder, size=n)

        # One field per site (shared by both half X layers), one coupling per bond.
        site_scale = _scale(n_qubits)
        theta_x = theta_x * site_scale
        theta_x_half = theta_x_half * site_scale
        zz_thetas = {
            "he": theta_zz * _scale(len(horizontal_even)),
            "ho": theta_zz * _scale(len(horizontal_odd)),
            "ve": theta_zz * _scale(len(vertical_even)),
            "vo": theta_zz * _scale(len(vertical_odd)),
        }

    if order == 2:
        # Second-order Trotter: symmetric decomposition
        # exp(-i*dt*H) ≈ exp(-i*dt/2*H_x) exp(-i*dt*H_zz) exp(-i*dt/2*H_x)
        # First half of transverse field layer
        add_transverse_field_layer(qc, n_qubits, theta_x_half, logical)

        # Full ZZ layers
        add_zz_layer(qc, horizontal_even, zz_thetas["he"], logical)
        add_zz_layer(qc, horizontal_odd, zz_thetas["ho"], logical)
        add_zz_layer(qc, vertical_even, zz_thetas["ve"], logical)
        add_zz_layer(qc, vertical_odd, zz_thetas["vo"], logical)

        # Second half of transverse field layer
        add_transverse_field_layer(qc, n_qubits, theta_x_half, logical)

    else:
        # First-order Trotter (default)
        # ZZ layers (CZ-native)
        add_zz_layer(qc, horizontal_even, zz_thetas["he"], logical)
        add_zz_layer(qc, horizontal_odd, zz_thetas["ho"], logical)
        add_zz_layer(qc, vertical_even, zz_thetas["ve"], logical)
        add_zz_layer(qc, vertical_odd, zz_thetas["vo"], logical)

        # Transverse field layer
        add_transverse_field_layer(qc, n_qubits, theta_x, logical)

    qc = cancel_hadamard(qc)
    return qc
