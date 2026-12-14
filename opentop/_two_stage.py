"""Estimate step-climb capacity from an ordinary fuel-optimal trajectory."""

from dataclasses import dataclass
from math import floor, isfinite
from typing import Any, cast

from openap.aero import ft

from ._options import TrajectoryResult
from ._step_climb import StepClimbOptions
from .cruise import Cruise
from .full import CompleteFlight


@dataclass(frozen=True, slots=True)
class StepClimbPlan:
    """The reference and constrained results, including unsuccessful solves."""

    reference: TrajectoryResult
    constrained: TrajectoryResult | None = None
    gain_ft: float | None = None
    estimated_steps: int | None = None
    capacity: int | None = None
    active_steps: int | None = None

    @property
    def success(self) -> bool:
        return self.constrained is not None and self.constrained.success


def _estimate_steps(gain_ft: float, spacing_ft: float) -> int:
    """Nearest whole step, rounding ties upward. Descents need no climb."""
    return floor(max(gain_ft, 0.0) / spacing_ft + 0.5)


def optimize_step_climbs(
    optimizer: CompleteFlight | Cruise,
    *,
    spacing_ft: float = 2000.0,
    **kwargs: Any,
) -> StepClimbPlan:
    """Run an ordinary fuel solve, then warm-start a stepped fuel solve.

    Pass a configured optimizer and common trajectory keywords. An initial
    guess applies only to the reference. The second solve uses variable
    intervals. The spacing estimates a slot count, not a required step height.
    The mesh and dwell constraints may reduce capacity, and slots can be idle.
    A rejected reference stops the calculation before the second solve.
    """
    if not isinstance(optimizer, (CompleteFlight, Cruise)):
        raise TypeError("expected a CompleteFlight or Cruise optimizer")
    if not isfinite(spacing_ft) or spacing_ft <= 0:
        raise ValueError("spacing_ft must be finite and positive")
    reserved = {"objective", "step_climb", "result_object"} & kwargs.keys()
    if reserved:
        raise ValueError(f"two-stage optimization sets {sorted(reserved)}")
    if kwargs.get("variable_timestep") is False:
        raise ValueError("step climbs require variable timesteps")
    if isinstance(optimizer, Cruise):
        if optimizer.allow_descent:
            raise ValueError("step climbs require allow_descent=False")
        first, last = 0, optimizer.nodes
    else:
        first, last = optimizer._phase_node_indices(
            climb_nodes=kwargs.get("climb_nodes"),
            descent_nodes=kwargs.get("descent_nodes"),
        )
    reference = cast(
        TrajectoryResult, optimizer.trajectory(result_object=True, **kwargs)
    )
    if not reference.success:
        return StepClimbPlan(reference)
    heights = reference.df["h"]
    gain = float(heights.iloc[last] - heights.iloc[first]) / ft
    count = _estimate_steps(gain, spacing_ft)
    kwargs["initial_guess"] = reference.df
    constrained = cast(
        TrajectoryResult,
        optimizer.trajectory(
            result_object=True, step_climb=StepClimbOptions(max_steps=count), **kwargs
        ),
    )
    diagnostics = optimizer.step_climb_diagnostics or {}
    return StepClimbPlan(
        reference,
        constrained,
        gain,
        count,
        diagnostics.get("capacity"),
        diagnostics.get("step_count") if constrained.success else None,
    )
