from importlib.metadata import version

from . import rad, tools, vis
from ._lift import LiftLimit
from ._path_validation import PhysicalValidationOptions
from ._step_climb import StepClimbOptions
from ._two_stage import StepClimbPlan, optimize_step_climbs
from .aerox import AeroXFuelFlow
from .base import Base
from .climb import Climb
from .cruise import Cruise
from .descent import Descent
from .fleet import (
    FlightSpec,
    MultiAircraft,
    MultiAircraftResult,
    PairSeparationReport,
    SeparationConfig,
)
from .full import CompleteFlight
from .neural import AcropoleFuelFlow, NeuralFuelFlow, PhysicsCorrectedFuelFlow
from .routes import (
    OptimizedRouteOption,
    RouteChoiceResult,
    RouteNetwork,
    RouteNetworkSelection,
    RouteOptimizationConfig,
    RouteOption,
    optimize_routes,
)
from .routing import RouteSelectionConfig

__all__ = [
    "AcropoleFuelFlow",
    "AeroXFuelFlow",
    "Base",
    "Climb",
    "CompleteFlight",
    "Cruise",
    "Descent",
    "FlightSpec",
    "LiftLimit",
    "MultiAircraft",
    "MultiAircraftResult",
    "NeuralFuelFlow",
    "OptimizedRouteOption",
    "PairSeparationReport",
    "PhysicalValidationOptions",
    "PhysicsCorrectedFuelFlow",
    "RouteChoiceResult",
    "RouteNetwork",
    "RouteNetworkSelection",
    "RouteOptimizationConfig",
    "RouteOption",
    "RouteSelectionConfig",
    "SeparationConfig",
    "StepClimbOptions",
    "StepClimbPlan",
    "optimize_routes",
    "optimize_step_climbs",
    "rad",
    "tools",
    "vis",
]

__version__ = version("opentop")
