"""Shared interface and evaluation for symbolic fuel-flow models."""

from typing import Any, Protocol

import casadi as ca

import numpy as np


class FuelFlowOverride(Protocol):
    actype: str

    def enroute(
        self, mass: Any, tas: Any, alt: Any, vs: Any = 0, *, dT: Any = 0
    ) -> Any: ...


def _evaluate(function: Any, *values: Any) -> Any:
    """Keep scalar, array and symbolic evaluations on the same expression."""
    if any(isinstance(value, (ca.MX, ca.SX, ca.DM)) for value in values):
        return function(*values)
    arrays = np.broadcast_arrays(*[np.asarray(value, dtype=float) for value in values])
    if not arrays[0].size:
        return np.empty(arrays[0].shape)
    result = np.asarray(function(*[a.reshape(1, -1) for a in arrays]))
    result = result.reshape(arrays[0].shape)
    return float(result) if result.ndim == 0 else result
