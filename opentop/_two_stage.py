"""Estimate step-climb capacity from an ordinary fuel-optimal trajectory."""

from dataclasses import dataclass
from math import ceil, floor, isfinite, pi
from typing import Any, cast

from openap.aero import ft

from ._continuous_step import LevelSearch, step_timestep_defaults
from ._options import TrajectoryResult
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
    levels_ft: tuple[int, ...] = ()

    @property
    def success(self) -> bool:
        return self.constrained is not None and self.constrained.success


def _estimate_steps(gain_ft: float, spacing_ft: float) -> int:
    """Nearest whole step, rounding ties upward. Descents need no climb."""
    return floor(max(gain_ft, 0.0) / spacing_ft + 0.5)


def _level_sequences(
    low: float,
    high: float,
    start: float,
    end: float,
    east: bool,
    spacing: float,
    maximum: int,
) -> tuple[tuple[int, ...], ...]:
    """Rank by endpoint fit and retain a level option near cruise entry."""
    grid = []
    for k in range(max(1, ceil(low / 1000)), floor(high / 1000) + 1):
        if k <= 41:
            allowed = spacing == 1000 or k % 2 == int(east)
        else:
            allowed = k % 4 == (1 if east else 3)
        if allowed:
            grid.append(k * 1000)
    if not grid:
        raise ValueError("no eligible cruise flight level within altitude bounds")
    sequences = []
    for n in range(min(maximum, len(grid) - 1), -1, -1):
        choices = [tuple(grid[i : i + n + 1]) for i in range(len(grid) - n)]
        choices.sort(key=lambda seq: (seq[0] - start) ** 2 + (seq[-1] - end) ** 2)
        sequences.extend(choices[:2])
    # The midpoint can be too high at the initial mass on a long route.
    entry_level = (max((h for h in grid if h <= start), default=grid[0]),)
    if entry_level not in sequences:
        sequences.append(entry_level)
    return tuple(sequences)


def optimize_step_climbs(
    optimizer: CompleteFlight | Cruise,
    *,
    spacing_ft: float = 2000.0,
    **kwargs: Any,
) -> StepClimbPlan:
    """Compare discrete cruise levels using a non-descending reference.

    Both stages use variable intervals. By default, use the initial course
    to select odd/even thousands through FL410. With spacing_ft=1000, allow
    both directions' levels there and default to a 20 s minimum interval.
    Above FL410 use directional 4000 ft spacing. This is a planning heuristic,
    without route-specific clearance or airspace constraints. For each count
    through the rounded estimate plus one, try the two nearest sequences of
    consecutive allowed levels. Also test level flight near cruise entry.
    Only the reference uses a supplied guess.
    """
    if not isinstance(optimizer, (CompleteFlight, Cruise)):
        raise TypeError("expected a CompleteFlight or Cruise optimizer")
    if not isfinite(spacing_ft) or spacing_ft not in (1000, 2000):
        raise ValueError("spacing_ft must be 1000 or 2000")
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
        kwargs["monotone_cruise"] = True
        kwargs.setdefault("initialization", "auto")
    kwargs["variable_timestep"] = True
    dt_min, dt_max = step_timestep_defaults(
        optimizer, kwargs.get("dt_min"), kwargs.get("dt_max")
    )
    if spacing_ft == 1000 and kwargs.get("dt_min") is None:
        dt_min = min(dt_min, 20.0)
    kwargs.update(dt_min=dt_min, dt_max=dt_max)
    kwargs.setdefault("exact_hessian", True)
    reference = cast(
        TrajectoryResult, optimizer.trajectory(result_object=True, **kwargs)
    )
    if not reference.success:
        return StepClimbPlan(reference)
    heights = reference.df["h"]
    gain = float(heights.iloc[last] - heights.iloc[first]) / ft
    estimate = _estimate_steps(gain, spacing_ft)
    lower = optimizer.x_lb[2] / ft
    upper = optimizer.x_ub[2] / ft
    if isinstance(optimizer, CompleteFlight) and upper >= 15000:
        lower = max(lower, 15000)
    maximum = min(estimate + 1, (last - first - 1) // 4)
    if getattr(optimizer, "fix_alt", False):
        maximum = 0
    sequences = _level_sequences(
        lower,
        upper,
        float(heights.iloc[first]) / ft,
        float(heights.iloc[last]) / ft,
        optimizer._compute_bearing_psi() % (2 * pi) < pi,
        spacing_ft,
        maximum,
    )
    kwargs.pop("monotone_cruise", None)
    kwargs["initial_guess"] = reference.df
    constrained = cast(
        TrajectoryResult,
        optimizer.trajectory(
            result_object=True,
            step_climb=LevelSearch(max_steps=estimate + 1, sequences=sequences),
            **kwargs,
        ),
    )
    diagnostics = optimizer.step_climb_diagnostics or {}
    return StepClimbPlan(
        reference,
        constrained,
        gain,
        estimate,
        diagnostics.get("capacity"),
        diagnostics.get("step_count") if constrained.success else None,
        diagnostics.get("levels_ft", ()) if constrained.success else (),
    )
