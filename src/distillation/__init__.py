"""Surface-code magic-state distillation executed with the STAR backend."""

from .protocol import (
    DEFAULT_PROTOCOL_PATH,
    PROTOCOL_PATHS,
    CnotLayer,
    DistillationProtocol,
    MeasureLayer,
    RzLayer,
    load_protocol,
    to_star_circuit,
)
from .scheduler import (
    LAYOUTS,
    MEASURE_TIME,
    SE_INTERVAL,
    SeCalendar,
    footprint_layout,
    simulate_factories,
    theoretical_bound,
)

__all__ = [
    "DEFAULT_PROTOCOL_PATH",
    "LAYOUTS",
    "MEASURE_TIME",
    "PROTOCOL_PATHS",
    "SE_INTERVAL",
    "CnotLayer",
    "DistillationProtocol",
    "MeasureLayer",
    "RzLayer",
    "SeCalendar",
    "footprint_layout",
    "load_protocol",
    "simulate_factories",
    "theoretical_bound",
    "to_star_circuit",
]
