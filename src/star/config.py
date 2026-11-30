"""
Configuration module for transversal star compilation.

Manages all configuration constants and provides functions to update them.
"""

import numpy as np

# ============================================================================
# CONFIGURATION CONSTANTS
# ============================================================================
TMR_P = 3
TMR_Q = 2
TMR_PREPARATION_TIME = TMR_P + TMR_Q + 1  # 2 SE + Rz + 3 SE
CNOT_TIME = 1
SE_TIME = 1
TELEPORTATION_SUCCESS_RATE = 0.5
LOOKAHEAD_THRESHOLD = 2  # Max factories working on same angle
LOOKAHEAD_LEVEL = 2
PRECISION = 8
LARGE_ANGLE_LIMIT = round(np.pi / 2, PRECISION)  # time to inject S gate
THRESHOLD_HIGH_TMR = 5
THRESHOLD_HIGH_RUS = 5
ANGLE_S = np.pi / 2
ANGLE_T = np.pi / 4
LOGICAL_SE_INTERVAL: int | None = None
# TMR preparation success probability. ``None`` (default) uses the
# angle- and distance-dependent model ``simulation.calculate_success_rate``;
# a float fixes it for every preparation (used by the illustrative timeline
# figures 3, 5, 6 and 7, which were drawn with 0.8).
TMR_SUCCESS_RATE_OVERRIDE: float | None = None
# How a correction of exactly pi/2 is applied. ``False`` (default, the Trotter
# evaluation): an S gate on the logical qubit, one SE cycle, no resource.
# ``True`` (distillation): the S is itself an analog-rotation resource state,
# prepared on a factory and teleported like any other angle; if that
# teleportation fails the remaining correction is a Z (Pauli frame, free).
S_CORRECTION_VIA_RESOURCE: bool = False
# Syndrome extraction after a teleportation CNOT. ``False`` (default, the
# Trotter evaluation): the CNOT takes ``CNOT_TIME`` and contains its SE round.
# ``True`` (distillation): the CNOT is a bare gate; the resource patch returns
# and the post-CNOT SE round of the target qubits then runs together with the
# first SE round of the next preparation, so it costs the factories no time.
ALIGN_CNOT_SE: bool = False
# How idle factories are divided among the waiting qubits each round.
# ``True`` (default): in proportion to the expected number of preparation
# attempts, 1 / success rate of the qubit's angle. ``False``: uniformly, one
# share per waiting qubit, ignoring the success rate (real-time baseline).
SUCCESS_RATE_AWARE_ALLOCATION: bool = True
# Weight of a qubit whose teleportation outcome is still pending when the idle
# factories are divided (asynchronous policy only; under the synchronous policy
# no qubit is pending at a preparation round). 1.0 (default, the evaluation):
# the same share as any waiting qubit. The published figure 7 was drawn with
# 2.0, which gives such a qubit a double share.
PENDING_QUBIT_DEMAND_WEIGHT: float = 1.0
# Rule of resource rematerialization (``consider_skip_rus=2``) for declining a
# teleportation round. ``"delay"`` (default, the evaluation): decline when the
# delay the round imposes on the qubits still waiting for a resource state
# exceeds the delay that declining imposes on the qubits it would serve,
#     n_waiting * T_teleport > REMATERIALIZATION_DELAY_WEIGHT * n_served * T_prepare,
# provided the previous declined round has since gained a resource state. The
# weight 0.5 counts a declined qubit as waiting half a preparation round on
# average.
# ``"threshold"`` (the illustrative timeline figures 3, 5, 6 and 7): decline
# when the round takes longer than one preparation round and serves fewer than
# 10% of the qubits.
REMATERIALIZATION_RULE: str = "delay"
REMATERIALIZATION_DELAY_WEIGHT: float = 0.5


def update_config(**kwargs):
    """
    Update configuration constants.

    Parameters:
        **kwargs: Configuration key-value pairs to update.
                 Valid keys: TMR_P, TMR_Q, CNOT_TIME, SE_TIME,
                            INITIALIZATION_SUCCESS_RATE, LOOKAHEAD_THRESHOLD,
                            LOOKAHEAD_LEVEL, PRECISION

    Example:
        update_config(TMR_P=4, INITIALIZATION_SUCCESS_RATE=0.7)

    Note:
        - TMR_PREPARATION_TIME is automatically recalculated if TMR_P or TMR_Q change
        - LARGE_ANGLE_LIMIT is automatically recalculated if PRECISION changes
    """
    global TMR_P, TMR_Q, TMR_PREPARATION_TIME, CNOT_TIME, SE_TIME
    global TELEPORTATION_SUCCESS_RATE, LOOKAHEAD_THRESHOLD, LOOKAHEAD_LEVEL
    global PRECISION, LARGE_ANGLE_LIMIT, LOGICAL_SE_INTERVAL
    global TMR_SUCCESS_RATE_OVERRIDE, S_CORRECTION_VIA_RESOURCE, ALIGN_CNOT_SE
    global SUCCESS_RATE_AWARE_ALLOCATION, PENDING_QUBIT_DEMAND_WEIGHT
    global REMATERIALIZATION_RULE, REMATERIALIZATION_DELAY_WEIGHT

    valid_keys = {
        "TMR_P",
        "TMR_Q",
        "CNOT_TIME",
        "SE_TIME",
        "TELEPORTATION_SUCCESS_RATE",
        "LOOKAHEAD_THRESHOLD",
        "LOOKAHEAD_LEVEL",
        "PRECISION",
        "LOGICAL_SE_INTERVAL",
        "TMR_SUCCESS_RATE_OVERRIDE",
        "S_CORRECTION_VIA_RESOURCE",
        "ALIGN_CNOT_SE",
        "SUCCESS_RATE_AWARE_ALLOCATION",
        "PENDING_QUBIT_DEMAND_WEIGHT",
        "REMATERIALIZATION_RULE",
        "REMATERIALIZATION_DELAY_WEIGHT",
    }

    # Validate keys
    invalid_keys = set(kwargs.keys()) - valid_keys
    if invalid_keys:
        raise ValueError(f"Invalid configuration keys: {invalid_keys}")

    # Update the provided values
    if "TMR_P" in kwargs:
        TMR_P = kwargs["TMR_P"]
    if "TMR_Q" in kwargs:
        TMR_Q = kwargs["TMR_Q"]
    if "CNOT_TIME" in kwargs:
        CNOT_TIME = kwargs["CNOT_TIME"]
    if "SE_TIME" in kwargs:
        SE_TIME = kwargs["SE_TIME"]
    if "TELEPORTATION_SUCCESS_RATE" in kwargs:
        TELEPORTATION_SUCCESS_RATE = kwargs["TELEPORTATION_SUCCESS_RATE"]
    if "LOOKAHEAD_THRESHOLD" in kwargs:
        LOOKAHEAD_THRESHOLD = kwargs["LOOKAHEAD_THRESHOLD"]
    if "LOOKAHEAD_LEVEL" in kwargs:
        LOOKAHEAD_LEVEL = kwargs["LOOKAHEAD_LEVEL"]
    if "PRECISION" in kwargs:
        PRECISION = kwargs["PRECISION"]
    if "LOGICAL_SE_INTERVAL" in kwargs:
        LOGICAL_SE_INTERVAL = kwargs["LOGICAL_SE_INTERVAL"]
    if "TMR_SUCCESS_RATE_OVERRIDE" in kwargs:
        TMR_SUCCESS_RATE_OVERRIDE = kwargs["TMR_SUCCESS_RATE_OVERRIDE"]
    if "SUCCESS_RATE_AWARE_ALLOCATION" in kwargs:
        SUCCESS_RATE_AWARE_ALLOCATION = kwargs["SUCCESS_RATE_AWARE_ALLOCATION"]
    if "PENDING_QUBIT_DEMAND_WEIGHT" in kwargs:
        PENDING_QUBIT_DEMAND_WEIGHT = kwargs["PENDING_QUBIT_DEMAND_WEIGHT"]
    if "REMATERIALIZATION_RULE" in kwargs:
        if kwargs["REMATERIALIZATION_RULE"] not in ("threshold", "delay"):
            raise ValueError("REMATERIALIZATION_RULE must be 'threshold' or 'delay'")
        REMATERIALIZATION_RULE = kwargs["REMATERIALIZATION_RULE"]
    if "REMATERIALIZATION_DELAY_WEIGHT" in kwargs:
        REMATERIALIZATION_DELAY_WEIGHT = kwargs["REMATERIALIZATION_DELAY_WEIGHT"]
    if "S_CORRECTION_VIA_RESOURCE" in kwargs:
        S_CORRECTION_VIA_RESOURCE = kwargs["S_CORRECTION_VIA_RESOURCE"]
    if "ALIGN_CNOT_SE" in kwargs:
        ALIGN_CNOT_SE = kwargs["ALIGN_CNOT_SE"]

    # Recalculate dependent constants
    TMR_PREPARATION_TIME = TMR_P + TMR_Q + 1
    LARGE_ANGLE_LIMIT = round(np.pi / 2, PRECISION)


def get_config():
    """
    Get current configuration as a dictionary.

    Returns:
        dict: All current configuration values
    """
    return {
        "TMR_P": TMR_P,
        "TMR_Q": TMR_Q,
        "TMR_PREPARATION_TIME": TMR_PREPARATION_TIME,
        "CNOT_TIME": CNOT_TIME,
        "SE_TIME": SE_TIME,
        "TELEPORTATION_SUCCESS_RATE": TELEPORTATION_SUCCESS_RATE,
        "LOOKAHEAD_THRESHOLD": LOOKAHEAD_THRESHOLD,
        "LOOKAHEAD_LEVEL": LOOKAHEAD_LEVEL,
        "PRECISION": PRECISION,
        "LARGE_ANGLE_LIMIT": LARGE_ANGLE_LIMIT,
        "LOGICAL_SE_INTERVAL": LOGICAL_SE_INTERVAL,
        "TMR_SUCCESS_RATE_OVERRIDE": TMR_SUCCESS_RATE_OVERRIDE,
        "S_CORRECTION_VIA_RESOURCE": S_CORRECTION_VIA_RESOURCE,
        "ALIGN_CNOT_SE": ALIGN_CNOT_SE,
    }


def reset_config():
    """Reset all configuration constants to their default values."""
    update_config(
        TMR_P=3,
        TMR_Q=2,
        CNOT_TIME=1,
        SE_TIME=1,
        TELEPORTATION_SUCCESS_RATE=1,
        LOOKAHEAD_THRESHOLD=2,
        LOOKAHEAD_LEVEL=2,
        PRECISION=8,
        LOGICAL_SE_INTERVAL=None,
    )
