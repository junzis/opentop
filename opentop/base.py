from __future__ import annotations

import warnings
from functools import cached_property
from itertools import pairwise
from math import pi
from typing import TYPE_CHECKING, Any, Callable, ClassVar

import casadi as ca
import openap
import openap.casadi as oc
from openap.aero import fpm, ft, kts

import numpy as np
import pandas as pd

try:
    from . import tools
except ImportError:
    warnings.warn("cfgrib and sklearn are required for wind integration")

from . import _dynamics, _objectives, _trajectory
from ._lift import LiftOption, resolve_lift_limit
from ._path_validation import resolve_validation, solve_validated
from ._performance import build_numeric_fuelflow, build_performance_models
from ._physical_constraints import clean_rows, fuel_row
from ._transcription import AircraftTranscription
from ._types import LatLon, Symbolic

if TYPE_CHECKING:
    from ._fuel import FuelFlowOverride
    from ._options import TrajectoryResult


class Base:
    BADA4_MIN_FUELFLOW_KG_S: ClassVar[float] = 0.05
    MASS_CONSTRAINT_TOL_KG: ClassVar[float] = 1e-3
    MAX_TURN_RATE: ClassVar[float] = 0.5 * np.pi / 180
    MAX_VERTICAL_ACCELERATION: ClassVar[float] = 5 * fpm
    VARIABLE_TIMESTEP_MIN_FACTOR: ClassVar[float] = 0.65
    VARIABLE_TIMESTEP_MAX_FACTOR: ClassVar[float] = 1.65

    # Attributes set by subclass init_conditions — declared here for pyright.
    # Runtime values are always assigned before _build_opti is called.
    x_lb: list
    x_ub: list
    x_0_lb: list
    x_0_ub: list
    x_f_lb: list
    x_f_ub: list
    u_lb: list
    u_ub: list
    u_0_lb: list
    u_0_ub: list
    u_f_lb: list
    u_f_ub: list
    x_guess: "np.ndarray"
    u_guess: list

    # Typed as Any so post-solve accesses (.stats(), .value()) don't need guards.
    # _last_solution is None before solve() and an OptiSol/OptiDebug after.
    _last_solution: Any = None

    def __init__(
        self,
        actype: str,
        origin: str | LatLon,
        destination: str | LatLon,
        m0: float = 0.85,
        engine: str | None = None,
        use_synonym: bool = False,
        dT: float = 0.0,
        performance_model: str = "openap",
        bada_path: str | None = None,
        payload: float | None = None,
        fuel_model: FuelFlowOverride | None = None,
        *,
        lift_limit: LiftOption = "auto",
        thrust_fraction: float = 0.95,
    ) -> None:
        """OpenAP trajectory optimizer.

        Args:
            actype (str): ICAO aircraft type code
            origin (str | LatLon): ICAO or IATA code of airport, or tuple (lat, lon)
            destination (str | LatLon): ICAO or IATA code of airport, or tuple
                (lat, lon)
            m0 (float, optional): Initial mass in kg or an MTOW fraction in
                (0, 1]. Defaults to 0.85. Mass above MTOW raises ValueError.
            engine (str | None, optional): Engine type. Defaults to aircraft's default
                engine.
            use_synonym (bool, optional): Use aircraft type synonym. Defaults to False.
            dT (float, optional): Temperature shift from standard ISA. Default = 0.
            performance_model: One of "openap", "aerox", "bada3", or "bada4".
            bada_path: Path to BADA data when using BADA performance models.
            payload: Payload mass in kg. When provided, initial mass is optimized
                between OEW + payload and the aircraft's fuel/MTOW limit; m0 is used
                as the initial mass guess.
            fuel_model: Optional fuel-flow override for still-air optimization.
                Overrides fuel flow while retaining the selected force models.
                engine configures the baseline models and emissions, not the
                override's training parameters or its correction models.
            lift_limit: "auto" uses the clean maneuver model where available.
                Pass LiftLimit() to require coverage or "legacy" for lift drag.
            thrust_fraction: Fraction of rated thrust available for level drag.
        """
        if isinstance(origin, str):
            ap1 = openap.nav.airport(origin)
            self.lat1, self.lon1 = ap1["lat"], ap1["lon"]  # type: ignore[index]  # openap stubs lack dict return type
        else:
            self.lat1, self.lon1 = origin

        if isinstance(destination, str):
            ap2 = openap.nav.airport(destination)
            self.lat2, self.lon2 = ap2["lat"], ap2["lon"]  # type: ignore[index]  # openap stubs lack dict return type
        else:
            self.lat2, self.lon2 = destination

        self.actype = actype
        self.performance_model = performance_model.lower()
        self.bada_path = bada_path
        self.use_synonym = use_synonym
        self.fuel_model = fuel_model
        if (
            fuel_model is not None
            and fuel_model.actype != actype.upper().split("-", 1)[0]
        ):
            raise ValueError("fuel_model aircraft type must match the optimizer.")
        models = build_performance_models(
            self.actype,
            engine=engine,
            use_synonym=self.use_synonym,
            performance_model=self.performance_model,
            bada_path=self.bada_path,
            fuel_model=fuel_model,
        )
        self.performance_model = models.name
        self.lift_limit = resolve_lift_limit(lift_limit, actype, self.performance_model)
        if not 0 < thrust_fraction <= 1:
            raise ValueError("thrust_fraction must be in (0, 1]")
        self.thrust_fraction = thrust_fraction
        self.aircraft = models.aircraft
        self.engtype = models.engtype
        self.engine = models.engine

        self.oew = self.aircraft["oew"]
        self.mlw = self.aircraft["mlw"]
        self.fuel_max = self.aircraft["mfc"]
        self.payload = payload
        self.mass_min = self._mass_min(payload)
        if not np.isfinite(m0) or m0 <= 0:
            raise ValueError("m0 must be finite and positive")
        mass_guess = float(m0 * self.aircraft["mtow"] if m0 <= 1 else m0)
        if mass_guess > self.aircraft["mtow"]:
            raise ValueError("initial mass must not exceed MTOW")
        if payload is None and mass_guess < self.mass_min:
            raise ValueError("initial mass must not be below OEW + payload")
        self.mass_init_lb, self.mass_init_ub = self._mass_init_bounds(mass_guess)
        self.mass_init = min(max(mass_guess, self.mass_init_lb), self.mass_init_ub)
        if payload is not None:
            warnings.warn(
                "payload is provided; m0 is used only as the initial mass guess "
                "and does not fix the initial mass.",
                stacklevel=2,
            )
        self.mach_max = self.aircraft["mmo"]
        self.dT = dT

        native_actype = actype.split("-", 1)[0]
        self.thrust = models.thrust
        self.wrap = openap.WRAP(native_actype, use_synonym=self.use_synonym)
        self.drag = models.drag
        self.fuelflow = models.fuelflow if fuel_model is None else fuel_model
        self.emission = models.emission

        self.wind = None
        self._projection_center: tuple[float, float] | None = None

        # Check cruise range
        self.range = oc.geo.distance(self.lat1, self.lon1, self.lat2, self.lon2)
        max_range = self.wrap.cruise_range()["maximum"] * 1.2
        if self.range > max_range * 1000:
            warnings.warn("The destination is likely out of maximum cruise range.")

        self.debug = False
        self._last_solution = None
        self.objective_value: float | None = None
        self.step_climb_penalty: float | None = None
        self.step_climb_stats: list[dict[str, Any]] = []
        self.step_climb_diagnostics: dict[str, Any] | None = None
        self.physical_validation_diagnostics: dict[str, Any] | None = None
        self.grid_cost_value: float | None = None
        self.setup()

    @cached_property
    def _numeric_fuelflow(self) -> Any:
        """Resolve numeric fuel once, sharing the override with symbolic dynamics."""
        if self.fuel_model is not None or self.performance_model == "aerox":
            return self.fuelflow
        return build_numeric_fuelflow(
            self.actype,
            engtype=self.engtype,
            use_synonym=self.use_synonym,
            performance_model=self.performance_model,
            bada_path=self.bada_path,
        )

    def _mass_min(self, payload: float | None) -> float:
        """Minimum physically allowed mass for the optimized trajectory."""
        if payload is None:
            return self.oew
        if payload < 0:
            raise ValueError("payload must be non-negative")

        mass_min = self.oew + payload
        if mass_min > self.aircraft["mtow"]:
            raise ValueError("OEW + payload must not exceed MTOW")
        return mass_min

    def _mass_init_bounds(self, mass_guess: float) -> tuple[float, float]:
        """Initial-mass bounds in kg; fixed unless payload is supplied."""
        if self.payload is None:
            return mass_guess, mass_guess

        mass_init_ub = min(self.aircraft["mtow"], self.mass_min + self.fuel_max)
        if mass_init_ub <= self.mass_min:
            raise ValueError("payload leaves no feasible fuel capacity")
        return self.mass_min, mass_init_ub

    @property
    def stats(self) -> dict:
        """Solver stats dict from the most recent solve."""
        if self._last_solution is None:
            raise RuntimeError(
                "No solver stats available — call trajectory() or"
                " multi_start_trajectory() first."
            )
        stats = dict(self._last_solution.stats())
        diagnostics = getattr(self, "physical_validation_diagnostics", None)
        if diagnostics is not None:
            stats["physical_validation"] = diagnostics
        return stats

    @property
    def success(self) -> bool:
        """Whether the most recent solve succeeded."""
        if self._last_solution is None:
            raise RuntimeError(
                "No solver result available — call trajectory() or"
                " multi_start_trajectory() first."
            )
        return bool(self._last_solution.stats()["success"])

    def proj(
        self, lon: Any, lat: Any, inverse: bool = False, symbolic: bool = False
    ) -> Any:
        """Project between lon/lat and local cartesian coordinates.

        Uses azimuthal equidistant projection centered between origin
        and destination.

        Args:
            lon: Longitude (forward) or x coordinate (inverse).
            lat: Latitude (forward) or y coordinate (inverse).
            inverse: If True, convert (x, y) back to (lon, lat).
            symbolic: If True, use CasADi symbolic math.

        Returns:
            tuple: (x, y) in meters, or (lon, lat) if inverse.
        """
        projection_center = getattr(self, "_projection_center", None)
        if projection_center is None:
            lat0 = (self.lat1 + self.lat2) / 2
            lon0 = (self.lon1 + self.lon2) / 2
        else:
            lat0, lon0 = projection_center

        if symbolic:
            geo, trig = oc.geo, ca
        else:
            geo, trig = openap.aero, np

        if not inverse:
            bearings = geo.bearing(lat0, lon0, lat, lon) / 180 * np.pi
            distances = geo.distance(lat0, lon0, lat, lon)
            return distances * trig.sin(bearings), distances * trig.cos(bearings)
        else:
            x, y = lon, lat
            distances = trig.sqrt(x**2 + y**2)
            bearing = trig.arctan2(x, y) * 180 / np.pi
            lat, lon = geo.latlon(lat0, lon0, distances, bearing)
            return lon, lat

    def _compute_bbox(
        self, margin_m: float = 10_000, waypoints: Any = None
    ) -> tuple[float, float, float, float]:
        """Compute projected bounding box around origin/destination with margin.

        Returns (x_min, x_max, y_min, y_max) in projected meters.
        """
        xp_0, yp_0 = self.proj(self.lon1, self.lat1)
        xp_f, yp_f = self.proj(self.lon2, self.lat2)
        xs = [xp_0, xp_f]
        ys = [yp_0, yp_f]
        for lat, lon in self._normalize_waypoints(waypoints):
            xp, yp = self.proj(lon, lat)
            xs.append(xp)
            ys.append(yp)

        x_min = min(xs) - margin_m
        x_max = max(xs) + margin_m
        y_min = min(ys) - margin_m
        y_max = max(ys) + margin_m
        return x_min, x_max, y_min, y_max

    def _compute_bearing_psi(self) -> float:
        """Great-circle bearing from origin to destination, in radians."""
        hdg = oc.geo.bearing(self.lat1, self.lon1, self.lat2, self.lon2)
        return hdg * np.pi / 180

    def _endpoint_headings(self, waypoints: Any = None) -> tuple[float, float]:
        """Use projected route tangents at endpoints for waypoint flights."""
        psi = self._compute_bearing_psi()
        route = self._normalize_waypoints(waypoints)
        if not route:
            return psi, psi
        coordinates = np.array(
            [
                self.proj(self.lon1, self.lat1),
                *[self.proj(lon, lat) for lat, lon in route],
                self.proj(self.lon2, self.lat2),
            ]
        )
        legs = np.diff(coordinates, axis=0)
        legs = legs[np.linalg.norm(legs, axis=1) > 1e-6]
        if not len(legs):
            return psi, psi
        bearings = np.arctan2(legs[[0, -1], 0], legs[[0, -1], 1])
        # A southwest course may be returned as a negative angle. Keep both
        # endpoint headings on the same branch as the interior heading bounds.
        bearings = psi + (bearings - psi + np.pi) % (2 * np.pi) - np.pi
        return float(bearings[0]), float(bearings[1])

    def initial_guess(self, flight: pd.DataFrame | None = None) -> np.ndarray:
        """Generate initial guess for the optimizer.

        Args:
            flight: Existing trajectory to use as initial guess.
                If None, uses straight-line interpolation at cruise altitude.
                Optional mach, vertical_rate (ft/min), and heading (degrees)
                columns initialize controls. Supplied times initialize duration
                and variable interval lengths, clipped to the configured bounds.

        Returns:
            np.ndarray: Array of shape (nodes+1, 5) with columns
                [xp, yp, h, mass, ts].
        """
        return _dynamics.great_circle_init(
            self.lat1,
            self.lon1,
            self.lat2,
            self.lon2,
            n_nodes=self.nodes,
            mass_init=self.mass_init,
            aircraft=self.aircraft,
            proj=self.proj,
            flight=flight,
        )

    def enable_wind(self, windfield: pd.DataFrame) -> None:
        """Enable wind field integration using polynomial regression model.

        Args:
            windfield: DataFrame with columns [longitude, latitude, h, ts, u, v].
        """
        if self.fuel_model is not None:
            raise ValueError("Fuel model overrides currently require still air.")
        self.wind = tools.PolyWind(
            windfield, self.proj, self.lat1, self.lon1, self.lat2, self.lon2
        )

    def collocation_coeff(self):
        """Compute Legendre collocation coefficients.

        Returns:
            tuple: (C, D, B) where C is the derivative matrix,
                D is the continuity vector, B is the quadrature vector.
        """
        return _dynamics.collocation_coeff(self.polydeg)

    def xdot(self, x, u) -> ca.MX:
        """State derivatives for the equations of motion.

        Args:
            x: State vector [xp (m), yp (m), h (m), mass (kg), ts (s)].
            u: Control vector [mach, vs (m/s), heading (rad)].

        Returns:
            ca.MX: State derivatives [dx, dy, dh, dm, dt].
        """
        return _dynamics.xdot(
            x,
            u,
            fuelflow=self.fuelflow,
            dT=self.dT,
            wind=self.wind,
        )

    def setup(
        self,
        nodes: int | None = None,
        polydeg: int = 3,
        debug: bool = False,
        max_nodes: int = 120,
        max_iter: int = 3000,
        tol: float = 1e-6,
        acceptable_tol: float = 1e-4,
        ipopt_kwargs: dict[str, Any] | None = None,
        expand: bool | None = None,
    ) -> None:
        """Configure the optimizer discretization and solver settings.

        Args:
            nodes: Number of collocation intervals. Explicit values are honored.
                The default is auto-computed from distance (~1 per 50 km,
                clamped to [20, max_nodes]).
            polydeg: Collocation polynomial degree. Default 3 (Legendre).
            debug: Print solver output. Default False.
            max_nodes: Upper limit for auto-computed nodes. Default 120.
            max_iter: IPOPT maximum iterations. Default 3000.
            tol: IPOPT convergence tolerance. Default 1e-6.
            acceptable_tol: IPOPT acceptable tolerance. Default 1e-4.
            ipopt_kwargs: Additional IPOPT options as {key: value}.
                Keys are passed as "ipopt.{key}".
            expand: Expand CasADi graphs before solving. None enables expansion
                automatically for OpenAP fuel problems with built-in PolyWind,
                without grid costs, reference tracks or external fuel models.
                False disables it; True explicitly requests it for any problem.
        """
        if ipopt_kwargs is None:
            ipopt_kwargs = {}
        if nodes is not None:
            if nodes < 1:
                raise ValueError("nodes must be positive")
            self.nodes = nodes
        else:
            self.nodes = int(self.range / 50_000)  # node every 50km
            self.nodes = max(20, self.nodes)
            self.nodes = min(max_nodes, self.nodes)

        self.polydeg = polydeg

        self.debug = debug

        if debug:
            print("Calculating optimal trajectory...")
            ipopt_print = 5
            print_time = 1
        else:
            ipopt_print = 0
            print_time = 0

        self.solver_options = {
            # Convert Opti bounded() constraints to IPOPT variable bounds (lbx/ubx)
            "detect_simple_bounds": True,
            "print_time": print_time,
            "calc_lam_p": False,
            "ipopt.print_level": ipopt_print,
            "ipopt.sb": "yes",
            "ipopt.max_iter": max_iter,
            "ipopt.fixed_variable_treatment": "relax_bounds",
            "ipopt.tol": tol,
            "ipopt.acceptable_tol": acceptable_tol,
            "ipopt.mu_strategy": "adaptive",
        }

        for key, value in ipopt_kwargs.items():
            self.solver_options[f"ipopt.{key}"] = value
        if expand is not None:
            self.solver_options["expand"] = bool(expand)

    def init_model(self, objective, *, function_name: str = "f", **kwargs):
        """Build the symbolic dynamics function for the given objective.

        Creates self.x (states), self.u (controls), and self.func_dynamics.
        Must be called after self.ts_final and self.dt are set.

        Args:
            objective: Objective name (str), "ci:N" format, or callable(x, u, dt).
            **kwargs: Passed to the objective function.
        """
        if self.fuel_model is not None and self.wind is not None:
            raise ValueError("Fuel model overrides currently require still air.")
        # Model variables — CasADi stubs incorrectly type MX.sym(str) as MX.sym(MX)
        xp = ca.MX.sym("xp")  # type: ignore[arg-type]
        yp = ca.MX.sym("yp")  # type: ignore[arg-type]
        h = ca.MX.sym("h")  # type: ignore[arg-type]
        m = ca.MX.sym("m")  # type: ignore[arg-type]
        ts = ca.MX.sym("ts")  # type: ignore[arg-type]

        mach = ca.MX.sym("mach")  # type: ignore[arg-type]
        vs = ca.MX.sym("vs")  # type: ignore[arg-type]
        psi = ca.MX.sym("psi")  # type: ignore[arg-type]

        self.x = ca.vertcat(xp, yp, h, m, ts)
        self.u = ca.vertcat(mach, vs, psi)

        interval_dt = ca.MX.sym("dt")  # type: ignore[arg-type]
        # self.ts_final and self.dt are set by _build_opti() before this call

        # Handle objective function. User callables expect `self.obj_*`
        # helpers (see tests/test_full_flight.py), so they run as-is. String
        # specs go through the pure-function registry with model context
        # injected here.
        if isinstance(objective, Callable):
            self.objective = objective
            L = self.objective(self.x, self.u, interval_dt, **kwargs)
        else:
            resolved = _objectives.resolve_objective(objective)
            ctx = self._objective_ctx()
            ctx.update(kwargs)
            self.objective = lambda x, u, dt, **kw: resolved(x, u, dt, **{**ctx, **kw})
            L = resolved(self.x, self.u, interval_dt, **ctx)

        # Continuous time dynamics
        self.func_dynamics = ca.Function(
            function_name,
            [self.x, self.u, interval_dt],
            [self.xdot(self.x, self.u), L],
            ["x", "u", "dt"],
            ["xdot", "L"],
            {"allow_free": True},
        )

        self.func_grid_cost = None
        if kwargs.get("interpolant") is not None:
            grid_L = _objectives.obj_grid_cost(
                self.x,
                self.u,
                interval_dt,
                proj=self.proj,
                interpolant=kwargs["interpolant"],
                n_dim=kwargs.get("n_dim"),
                time_dependent=kwargs.get("time_dependent", True),
                symbolic=True,
            )
            self.func_grid_cost = ca.Function(
                f"grid_{function_name}",
                [self.x, self.u, interval_dt],
                [grid_L],
                ["x", "u", "dt"],
                ["L"],
                {"allow_free": True},
            )

    def _build_opti(self, objective, ts_final_guess, **kwargs):
        """Build CasADi Opti problem with direct collocation structure.

        Creates the Opti instance, free final time variable, calls init_model,
        and builds the collocation equations, variable bounds, and initial guesses.

        Must be called after init_conditions() which sets the bound attributes.

        Args:
            objective: Objective function name or callable.
            ts_final_guess: Initial guess for total flight time (seconds).
            **kwargs: Solver construction options and objective options.

        Returns:
            tuple: (X, U) where X is list of state MX vars at each node boundary
                   (length nodes+1), U is list of boundary control MX vars
                   (length nodes+1).
        """
        opti = ca.Opti()
        transcription = self._add_transcription(
            opti,
            objective,
            ts_final_guess,
            minimize=True,
            **kwargs,
        )
        self._last_transcription = transcription
        return transcription.X, transcription.U

    def _add_transcription(
        self,
        opti: ca.Opti,
        objective: Any,
        ts_final_guess: float,
        *,
        minimize: bool = False,
        name_prefix: str = "flight",
        **kwargs: Any,
    ) -> AircraftTranscription:
        """Add one aircraft's direct-collocation transcription to ``opti``.

        Unlike :meth:`_build_opti`, this method can target an existing shared
        Opti stack and does not set an objective unless ``minimize`` is true.
        """
        self._opti = opti
        # Recompute for each problem; an earlier wind/fuel solve must not enable
        # expansion for a later custom objective or an SX-incompatible spline.
        self._auto_expand = (
            isinstance(objective, str)
            and objective == "fuel"
            and getattr(self, "performance_model", None) == "openap"
            and type(getattr(self, "wind", None)) is tools.PolyWind
            and kwargs.get("interpolant") is None
            and getattr(self, "track_ref", None) is None
            and getattr(self, "fuel_model", None) is None
        )

        # Grid-cost interpolants (bspline) need IPOPT's exact Hessian for
        # numerical stability. For string objective specs this is driven by
        # the registry's `requires_exact_hessian` flag; for user-supplied
        # callables (which might internally call obj_grid_cost) the same
        # effect is triggered by the presence of an `interpolant` kwarg.
        needs_exact_hessian = False
        if not isinstance(objective, Callable):
            try:
                resolved = _objectives.resolve_objective(objective)
                needs_exact_hessian = getattr(resolved, "requires_exact_hessian", False)
            except (ValueError, TypeError):
                # Defer the error until init_model so the message matches the
                # existing dispatch path.
                pass
        if kwargs.get("interpolant") is not None:
            needs_exact_hessian = True
        if kwargs.get("exact_hessian", False):
            needs_exact_hessian = True
        if needs_exact_hessian:
            self.solver_options["ipopt.hessian_approximation"] = "exact"

        # Free final time — must be set before init_model
        self.ts_final = opti.variable()
        self._opti.subject_to(self.ts_final >= 0)
        self._opti.set_initial(self.ts_final, ts_final_guess)
        self.dt = self.ts_final / self.nodes
        variable_timestep = bool(
            kwargs.get("variable_timestep", kwargs.get("waypoints") is not None)
        )
        self._variable_timestep = variable_timestep
        self._interval_dts: list[Any] = []
        model_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key
            not in {
                "waypoints",
                "waypoint_tolerance_m",
                "waypoint_node_indices",
                "variable_timestep",
                "dt_min",
                "dt_max",
                "route_margin_m",
                "physical_validation",
                "initialization",
                "initialization_phase_indices",
            }
        }

        # Build dynamics function (captures self.dt with free ts_final)
        safe_prefix = "".join(
            character if character.isalnum() or character == "_" else "_"
            for character in name_prefix
        )
        self.init_model(
            objective,
            function_name=f"dynamics_{safe_prefix}",
            **model_kwargs,
        )
        # A subclass may override init_model without building the grid probe
        # (see tests/test_continuous_controls.py), so read it defensively.
        grid_cost_fn = getattr(self, "func_grid_cost", None)

        C, D, B = self.collocation_coeff()
        nstates = self.x.shape[0]

        X = []  # States at node boundaries (length: nodes + 1)
        Xc_store = []  # Collocation states per interval
        U = []  # Shared boundary controls (length: nodes + 1)
        roots = ca.collocation_points(self.polydeg, "legendre")
        J = 0  # Objective accumulator
        J_grid = 0  # Grid-cost accumulator, same quadrature, never rescaled

        state_guess = np.array(self.x_guess, dtype=float, copy=True)
        default_seed = None
        if (
            kwargs.get("initial_guess") is None
            and kwargs.get("initialization") == "auto"
            and kwargs.get("initialization_phase_indices") is not None
        ):
            from ._initialization import build_full_flight_seed

            default_seed = build_full_flight_seed(
                self,
                kwargs["initialization_phase_indices"],
                collocation_roots=tuple(roots),
                variable_timestep=variable_timestep,
                dt_min=kwargs.get("dt_min"),
                dt_max=kwargs.get("dt_max"),
            )
            state_guess = default_seed.X.T.copy()
            ts_final_guess = float(default_seed.dts.sum())
            self._opti.set_initial(self.ts_final, ts_final_guess)
            self.initialization_diagnostics = default_seed.diagnostics
        if kwargs.get("initial_guess") is None and default_seed is None:
            # Use the flight-duration seed instead of the generic six-hour grid.
            state_guess[:, 4] = np.linspace(
                state_guess[0, 4], state_guess[0, 4] + ts_final_guess, self.nodes + 1
            )

        # Warm starts must seed controls and time variables as well as states.
        initial_flight = kwargs.get("initial_guess")
        control_guesses = {}
        supplied_dts = None
        if default_seed is not None:
            control_guesses = {j: default_seed.U[j] for j in range(3)}
            supplied_dts = default_seed.dts
        if initial_flight is not None:
            for column, index, factor in (
                ("mach", 0, 1.0),
                ("vertical_rate", 1, fpm),
                ("heading", 2, pi / 180),
            ):
                if column not in initial_flight:
                    continue
                values = np.asarray(initial_flight[column], dtype=float) * factor
                if values.shape != (self.nodes + 1,) or not np.isfinite(values).all():
                    raise ValueError(
                        f"initial_guess {column} must contain nodes + 1 finite values"
                    )
                if column == "heading":
                    psi = self.u_guess[2]
                    values = psi + (values - psi + pi) % (2 * pi) - pi
                control_guesses[index] = values
            if "ts" in initial_flight or "timestamp" in initial_flight:
                supplied_dts = np.diff(state_guess[:, 4])
                if not np.isfinite(supplied_dts).all() or (supplied_dts <= 0).any():
                    raise ValueError(
                        "initial_guess times must be finite and increasing"
                    )
                self._opti.set_initial(self.ts_final, float(supplied_dts.sum()))

        if variable_timestep:
            dt_min, dt_max, interval_guess = self._variable_timestep_bounds(
                ts_final_guess, dt_min=kwargs.get("dt_min"), dt_max=kwargs.get("dt_max")
            )
            if supplied_dts is not None:
                supplied_dts = np.clip(supplied_dts, dt_min, dt_max)
                # The time states and the free interval lengths must describe
                # the same mesh, including after a warm start hits a bound.
                state_guess[1:, 4] = state_guess[0, 4] + np.cumsum(supplied_dts)
                self._opti.set_initial(self.ts_final, float(supplied_dts.sum()))

        # Initial state
        Xk = self._opti.variable(nstates)
        self._opti.subject_to(self._opti.bounded(self.x_0_lb, Xk, self.x_0_ub))  # type: ignore[arg-type]  # CasADi stubs wrong: bounded(lb, expr, ub) accepts lists
        self._opti.set_initial(Xk, state_guess[0])
        X.append(Xk)

        # Sharing each boundary control makes the interpolant continuous.
        for k in range(self.nodes + 1):
            Uk = self._opti.variable(self.u.shape[0])
            U.append(Uk)
            if k == 0:
                u_lb, u_ub = self.u_0_lb, self.u_0_ub
            elif k == self.nodes:
                u_lb, u_ub = self.u_f_lb, self.u_f_ub
            else:
                u_lb, u_ub = self.u_lb, self.u_ub
            self._opti.subject_to(self._opti.bounded(u_lb, Uk, u_ub))  # type: ignore[arg-type]  # CasADi stubs reject valid list bounds
            control_guess = np.array(self.u_guess, dtype=float, copy=True)
            for index, values in control_guesses.items():
                control_guess[index] = np.clip(values[k], u_lb[index], u_ub[index])
            self._opti.set_initial(Uk, control_guess)

        for k in range(self.nodes):
            if variable_timestep:
                interval_dt = self._opti.variable()
                self._opti.subject_to(self._opti.bounded(dt_min, interval_dt, dt_max))  # type: ignore[arg-type]
                self._opti.set_initial(
                    interval_dt,
                    interval_guess if supplied_dts is None else float(supplied_dts[k]),
                )
                self._interval_dts.append(interval_dt)
            else:
                interval_dt = self.dt

            # Collocation points within this interval
            Xc = []
            for j in range(self.polydeg):
                Xkj = self._opti.variable(nstates)
                Xc.append(Xkj)
                self._opti.subject_to(self._opti.bounded(self.x_lb, Xkj, self.x_ub))  # type: ignore[arg-type]  # CasADi stubs wrong
                tau = roots[j]
                self._opti.set_initial(
                    Xkj,
                    default_seed.Xc[k, :, j]
                    if default_seed is not None
                    else (1 - tau) * state_guess[k] + tau * state_guess[k + 1],
                )
            Xc_store.append(Xc)

            # Collocation equations and quadrature
            Xk_end = D[0] * Xk
            for j in range(1, self.polydeg + 1):
                xpc = C[0, j] * Xk
                for r in range(self.polydeg):
                    xpc = xpc + C[r + 1, j] * Xc[r]

                Uc = (1 - roots[j - 1]) * U[k] + roots[j - 1] * U[k + 1]
                fj, qj = self.func_dynamics(Xc[j - 1], Uc, interval_dt)  # type: ignore[misc]  # CasADi Function.__call__ return is opaque to pyright
                self._constrain_performance_model_domain(fj)
                self._opti.subject_to(interval_dt * fj == xpc)

                Xk_end = Xk_end + D[j] * Xc[j - 1]
                J = J + B[j] * qj
                if grid_cost_fn is not None:
                    J_grid = J_grid + B[j] * grid_cost_fn(Xc[j - 1], Uc, interval_dt)

            # State at end of interval
            Xk = self._opti.variable(nstates)
            X.append(Xk)

            if k < self.nodes - 1:
                x_lb, x_ub = self.x_lb, self.x_ub
            else:
                x_lb, x_ub = self.x_f_lb, self.x_f_ub

            self._opti.subject_to(self._opti.bounded(x_lb, Xk, x_ub))  # type: ignore[arg-type]  # CasADi stubs wrong
            self._opti.set_initial(Xk, state_guess[k + 1])

            # Continuity constraint
            self._opti.subject_to(Xk_end == Xk)

        if variable_timestep:
            self._opti.subject_to(
                ca.sum1(ca.vertcat(*self._interval_dts)) == self.ts_final
            )

        # Optional: rescale the objective by its value at the initial guess
        # so IPOPT sees f(x0) ≈ 1. Important for objectives whose natural
        # magnitude is far from O(1) — for example climate-metric objectives
        # combining contrail ATR20 (~1e-12 K/s) and CO2 (~7e-15 K/kg·s),
        # where IPOPT's default termination tolerances would otherwise be
        # satisfied at any feasible point. The physical objective_value is
        # multiplied back in _solve so callers see the unscaled number.
        self._objective_rescale = 1.0
        if kwargs.get("auto_rescale_objective", False):
            x_init = self._opti.debug.value(self._opti.x, self._opti.initial())
            j_at_init = ca.Function(
                f"objective_at_initial_{safe_prefix}", [self._opti.x], [J]
            )
            f0 = float(j_at_init(x_init))  # type: ignore[arg-type]  # CasADi Function.__call__ return type is opaque to pyright
            # Only skip rescaling if f0 is essentially zero to avoid
            # divide-by-zero. Otherwise rescale by abs(f0) in either
            # direction — crucial for climate-metric objectives where
            # the natural magnitude is far below 1.
            if abs(f0) > 1e-30:
                self._objective_rescale = abs(f0)
        objective_raw = J
        objective_scaled = J / self._objective_rescale
        # Never divided by _objective_rescale: J_grid is a physical integral of
        # the grid field, not the quantity handed to IPOPT.
        self._grid_cost_expr = J_grid if grid_cost_fn is not None else None

        if minimize:
            self._opti.minimize(objective_scaled)

        transcription = AircraftTranscription(
            optimizer=self,
            opti=opti,
            X=X,
            Xc=Xc_store,
            U=U,
            ts_final=self.ts_final,
            interval_dts=(
                list(self._interval_dts)
                if variable_timestep
                else [self.dt for _ in range(self.nodes)]
            ),
            objective_raw=objective_raw,
            objective_scaled=objective_scaled,
            grid_cost_raw=self._grid_cost_expr,
            objective_scale=self._objective_rescale,
            objective_kwargs=dict(kwargs),
            projection_center=getattr(self, "_projection_center", None),
            collocation_roots=tuple(roots),
        )
        if kwargs.get("h_max") is not None:
            transcription.constrain_altitude_ceiling(float(self.x_ub[2]))
        return transcription

    def _interval_dt(self, k: int) -> Any:
        if getattr(self, "_variable_timestep", False):
            return self._interval_dts[k]
        return self.dt

    def _control_change_rate(self, U: list[Any], k: int, component: int) -> Any:
        """Return the constant control slope within interval k, per second."""
        return (U[k + 1][component] - U[k][component]) / self._interval_dt(k)

    def _variable_timestep_bounds(
        self,
        ts_final_guess: float,
        *,
        dt_min: float | None = None,
        dt_max: float | None = None,
    ) -> tuple[float, float, float]:
        interval_guess = ts_final_guess / self.nodes
        if dt_min is None:
            dt_min = max(5.0, self.VARIABLE_TIMESTEP_MIN_FACTOR * interval_guess)
        if dt_max is None:
            dt_max = min(
                self.x_f_ub[4],
                max(dt_min, self.VARIABLE_TIMESTEP_MAX_FACTOR * interval_guess),
            )
        if not (np.isfinite(dt_min) and np.isfinite(dt_max) and 0 < dt_min <= dt_max):
            raise ValueError(
                "variable timestep bounds must be finite, positive, and ordered "
                "with dt_min <= dt_max"
            )
        return dt_min, dt_max, min(max(interval_guess, dt_min), dt_max)

    def _normalize_waypoints(self, waypoints: Any = None) -> list[LatLon]:
        if waypoints is None:
            return []
        normalized = []
        for waypoint in waypoints:
            if len(waypoint) != 2:
                raise ValueError("waypoints must be (lat, lon) pairs")
            lat, lon = float(waypoint[0]), float(waypoint[1])
            if not -90 <= lat <= 90:
                raise ValueError(f"waypoint latitude out of range: {lat}")
            if not -180 <= lon <= 180:
                raise ValueError(f"waypoint longitude out of range: {lon}")
            normalized.append((lat, lon))
        return normalized

    def _filter_waypoints(
        self,
        waypoints: list[LatLon] | None,
        waypoint_node_indices: list[int] | None,
        minimum_spacing_m: float,
    ) -> tuple[list[LatLon] | None, list[int] | None]:
        """Thin ordered constraints using projected distance, preserving endpoints.

        Retain the first point at least the requested distance from the last
        retained point. Remove trailing points too close to the destination.
        The dynamics mesh and explicit node assignments remain unchanged.
        """
        if not np.isfinite(minimum_spacing_m) or minimum_spacing_m < 0:
            raise ValueError("waypoint_min_spacing_m must be finite and nonnegative")
        original = self._normalize_waypoints(waypoints)
        # Validate all explicit assignments before thinning can hide an error.
        if waypoint_node_indices is not None:
            if not original and waypoint_node_indices:
                raise ValueError("waypoint_node_indices must match number of waypoints")
            self._waypoint_node_indices(original, waypoint_node_indices)
        retained = list(range(len(original)))
        if minimum_spacing_m > 0:
            retained = []
            previous = self.proj(self.lon1, self.lat1)
            positions = [self.proj(lon, lat) for lat, lon in original]
            for i, position in enumerate(positions):
                if (
                    np.hypot(position[0] - previous[0], position[1] - previous[1])
                    >= minimum_spacing_m
                ):
                    retained.append(i)
                    previous = position
            destination = self.proj(self.lon2, self.lat2)
            while retained:
                position = positions[retained[-1]]
                if (
                    np.hypot(position[0] - destination[0], position[1] - destination[1])
                    >= minimum_spacing_m
                ):
                    break
                retained.pop()
        filtered = [original[i] for i in retained]
        indices = (
            [waypoint_node_indices[i] for i in retained]
            if waypoint_node_indices is not None
            else None
        )
        self.active_waypoints = filtered
        self.active_waypoint_node_indices = indices
        retained_set = set(retained)
        self.skipped_waypoints = [
            p for i, p in enumerate(original) if i not in retained_set
        ]
        self.retained_waypoint_positions = retained
        return (filtered if waypoints is not None else None), indices

    def _waypoint_node_indices(
        self, waypoints: list[LatLon], waypoint_node_indices: Any = None
    ) -> list[int]:
        if not waypoints:
            return []
        if len(waypoints) >= self.nodes:
            raise ValueError("number of waypoints must be smaller than optimizer nodes")

        if waypoint_node_indices is None:
            xp_0, yp_0 = self.proj(self.lon1, self.lat1)
            xp_f, yp_f = self.proj(self.lon2, self.lat2)
            points = [(xp_0, yp_0)]
            points.extend(self.proj(lon, lat) for lat, lon in waypoints)
            points.append((xp_f, yp_f))
            segment_lengths = [
                float(np.hypot(x_b - x_a, y_b - y_a))
                for (x_a, y_a), (x_b, y_b) in pairwise(points)
            ]
            total_length = sum(segment_lengths)
            if total_length <= 0:
                return list(range(1, len(waypoints) + 1))

            indices = []
            cumulative = 0.0
            for i, segment_length in enumerate(segment_lengths[:-1]):
                cumulative += segment_length
                raw_index = round(cumulative / total_length * self.nodes)
                lower = indices[-1] + 1 if indices else 1
                upper = self.nodes - (len(waypoints) - i)
                indices.append(max(lower, min(upper, raw_index)))
            return indices

        indices = [int(index) for index in waypoint_node_indices]
        if len(indices) != len(waypoints):
            raise ValueError("waypoint_node_indices must match number of waypoints")
        if any(index <= 0 or index >= self.nodes for index in indices):
            raise ValueError("waypoint_node_indices must be interior node indices")
        if any(b <= a for a, b in pairwise(indices)):
            raise ValueError("waypoint_node_indices must be strictly increasing")
        return indices

    def _constrain_waypoints(
        self,
        X: list[Any],
        waypoints: Any = None,
        *,
        waypoint_tolerance_m: float = 2_000.0,
        waypoint_node_indices: Any = None,
    ) -> None:
        normalized = self._normalize_waypoints(waypoints)
        if not normalized:
            return
        if waypoint_tolerance_m <= 0:
            raise ValueError("waypoint_tolerance_m must be positive")

        indices = self._waypoint_node_indices(normalized, waypoint_node_indices)
        for index, (lat, lon) in zip(indices, normalized):
            xp, yp = self.proj(lon, lat)
            # The route seed can lie exactly on a waypoint, where the distance
            # gradient is zero and IPOPT cannot infer a useful initial scale.
            # Express the same disk in tolerance units, not square metres.
            dx = (X[index][0] - xp) / waypoint_tolerance_m
            dy = (X[index][1] - yp) / waypoint_tolerance_m
            self._opti.subject_to(dx**2 + dy**2 <= 1)

    def _constrain_performance_model_domain(self, xdot: ca.MX) -> None:
        """Keep symbolic dynamics inside model-valid regions.

        BADA4 fuel-flow polynomials can become negative at low-Mach/high-altitude
        states. The mass derivative is ``-fuel_flow`` in kg/s, so constraining
        ``-xdot[3]`` at collocation points prevents IPOPT from exploiting those
        nonphysical regions in both dynamics and objective integration.
        """
        if self.performance_model == "bada4":
            fuel_row(self, xdot).constrain(self._opti)

    def _effective_solver_options(self) -> dict[str, Any]:
        """Return build-specific defaults without changing requested options."""
        options = self.solver_options.copy()
        if getattr(self, "_objective_rescale", 1.0) > 1 and self.lift_limit is not None:
            # Dividing a large objective by its initial value can leave tiny
            # gradients in the wider feasible region. Preserve stationarity
            # accuracy without changing the objective or feasibility tolerances.
            options.setdefault("ipopt.nlp_scaling_obj_target_gradient", 1.0)
        if getattr(self, "_auto_expand", False):
            options.setdefault("expand", True)
        return options

    def _solve(self, X, U, **kwargs):
        """Solve and validate the physical contract registered by the phase."""
        options = resolve_validation(kwargs.get("physical_validation", True))
        return solve_validated(self, lambda: self._solve_once(X, U, **kwargs), options)

    def _reject_solution(self, status):
        from ._path_validation import RejectedPhysicalSolution

        self._last_solution = RejectedPhysicalSolution(self._last_solution, status)
        if self.step_climb_diagnostics is not None:
            self.step_climb_diagnostics.update(success=False, rejection_status=status)

    def _solve_once(self, X, U, **kwargs):
        """Solve the Opti NLP and extract trajectory DataFrame.

        Args:
            X: List of state MX variables from _build_opti.
            U: List of control MX variables from _build_opti.
            **kwargs: Passed through to to_trajectory().

        Returns:
            pd.DataFrame: Trajectory DataFrame.
        """
        self._last_solver_options = self._effective_solver_options()
        self._opti.solver("ipopt", self._last_solver_options)

        try:
            sol = self._opti.solve()
        except RuntimeError as e:
            if self.debug:
                warnings.warn(f"Solver failed: {e}")
            sol = self._opti.debug

        self._last_solution = sol
        # Report the physical objective independently of optional regularizers.
        self.objective_value = float(sol.value(self._last_transcription.objective_raw))
        grid_expr = getattr(self, "_grid_cost_expr", None)
        self.grid_cost_value = (
            None if grid_expr is None else float(sol.value(grid_expr))
        )
        ts_final_val = float(sol.value(self.ts_final))
        # CasADi types value() as float even for matrix-valued expressions.
        x_opt = np.asarray(sol.value(ca.horzcat(*X)), dtype=float)
        u_opt = np.asarray(sol.value(ca.horzcat(*U)), dtype=float)

        return self.to_trajectory(ts_final_val, x_opt, u_opt, **kwargs)

    def _thrust_climb(self, tas: Any, alt: Any) -> Any:
        if self.performance_model == "openap":
            return self.thrust.climb(tas, alt, 0, dT=self.dT)
        return self.thrust.climb(tas, alt, dT=self.dT)

    def _available_thrust(self, tas: Any, alt: Any, phase: str) -> Any:
        if phase == "descent" or (
            phase == "cruise" and self.performance_model == "aerox"
        ):
            return self.thrust.cruise(tas, alt, dT=self.dT)
        return self._thrust_climb(tas, alt)

    def _clean_drag_polar_params(self, tas: Any, alt: Any) -> dict[str, Any]:
        if hasattr(self.drag, "clean_drag_polar_params"):
            return self.drag.clean_drag_polar_params(tas=tas, alt=alt, dT=self.dT)
        polar = self.drag.polar["clean"]
        return {"cd0": polar["cd0"], "cd2": polar["k"], "cd6": 0.0}

    def _lift_margin_drag(
        self, mass: Any, tas: Any, alt: Any, margin: float = 0.8
    ) -> Any:
        if self.performance_model == "aerox":
            # At the same dynamic pressure, 1/margin times the weight gives
            # CL/margin in the full AeroX geometry and wave-drag expression.
            return self.drag.clean(mass / margin, tas, alt, dT=self.dT)
        h = alt * ft
        v = tas * kts
        area = self.drag.S if hasattr(self.drag, "S") else self.aircraft["wing"]["area"]
        rho = oc.aero.density(h, dT=self.dT)
        qS = 0.5 * rho * v**2 * area
        cl_margin = mass * oc.aero.g0 / (qS * margin + 1e-10)
        params = self._clean_drag_polar_params(tas, alt)
        cd = (
            params["cd0"]
            + params["cd2"] * cl_margin**2
            + params.get("cd6", 0.0) * cl_margin**6
        )
        return cd * qS

    def _constrain_clean_performance(
        self,
        opti: ca.Opti,
        mass: Any,
        tas: Any,
        alt: Any,
        thrust_max: Any,
        *,
        lift_drag_margin: float = 0.9,
    ) -> Any:
        rows, drag = clean_rows(
            self,
            mass,
            tas,
            alt,
            thrust_max,
            lift_drag_margin=lift_drag_margin,
            buffer=getattr(self, "_physical_path_buffer", 0.0),
        )
        for row in rows:
            row.constrain(opti)
        return drag

    def _calc_emission(self, x, u, symbolic=True):
        """Compute emission species from state and control vectors.

        Returns:
            tuple: (co2, h2o, sox, soot, nox) emission rates.
        """
        _, _, h, m = x[0], x[1], x[2], x[3]
        mach, vs, _ = u[0], u[1], u[2]

        if symbolic:
            fuelflow = self.fuelflow
            emission = self.emission
            v = oc.aero.mach2tas(mach, h, dT=self.dT)
        else:
            fuelflow = self._numeric_fuelflow
            emission = openap.Emission(
                self.actype.split("-", 1)[0],
                self.engtype,
                use_synonym=self.use_synonym,
            )
            v = openap.aero.mach2tas(mach, h, dT=self.dT)  # type: ignore[arg-type]  # openap stubs type dT as int; float is correct

        ff = fuelflow.enroute(m, v / kts, h / ft, vs / fpm, dT=self.dT)
        co2 = emission.co2(ff)
        h2o = emission.h2o(ff)
        sox = emission.sox(ff)
        soot = emission.soot(ff)
        nox = emission.nox(ff, v / kts, h / ft, dT=self.dT)

        return co2, h2o, sox, soot, nox

    # Preserved for back-compat on `Base._CLIMATE_COEFF`; authoritative copy
    # lives in opentop._objectives.
    _CLIMATE_COEFF: ClassVar[dict] = _objectives._CLIMATE_COEFF

    def _objective_ctx(self):
        """Build the model context dict pure objectives need as kwargs."""
        return {
            "fuelflow": self.fuelflow,
            "dT": self.dT,
            "actype": self.actype,
            "engtype": self.engtype,
            "use_synonym": self.use_synonym,
            "performance_model": self.performance_model,
            "bada_path": self.bada_path,
            "fuel_model": self._numeric_fuelflow,
            "proj": self.proj,
            "calc_emission": self._calc_emission,
        }

    def obj_fuel(
        self,
        x: Symbolic,
        u: Symbolic,
        dt: Symbolic,
        symbolic: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Fuel burn objective: fuelflow * dt. Delegates to _objectives."""
        ctx = self._objective_ctx()
        ctx.update(kwargs)
        return _objectives.obj_fuel(x, u, dt, symbolic=symbolic, **ctx)

    def obj_time(self, x: ca.MX, u: ca.MX, dt: ca.MX, **kwargs: Any) -> ca.MX:
        """Minimum time objective. Delegates to _objectives."""
        return _objectives.obj_time(x, u, dt, **kwargs)

    def obj_ci(
        self,
        x: ca.MX,
        u: ca.MX,
        dt: ca.MX,
        ci: float,
        time_price: float = 25,
        fuel_price: float = 0.8,
        **kwargs: Any,
    ) -> ca.MX:
        """Cost index objective blending time and fuel costs.

        Args:
            ci: Cost index (0-100). 0 = fuel only, 100 = time only.
            time_price: Cost of time in EUR/min. Default 25.
            fuel_price: Cost of fuel in EUR/L. Default 0.8.
        """
        ctx = self._objective_ctx()
        ctx.update(kwargs)
        return _objectives.obj_ci(
            x,
            u,
            dt,
            ci=ci,
            time_price=time_price,
            fuel_price=fuel_price,
            **ctx,
        )

    def _obj_climate(
        self, x: ca.MX, u: ca.MX, dt: ca.MX, metric: str, **kwargs: Any
    ) -> ca.MX:
        """Climate impact objective using GWP/GTP metric coefficients."""
        ctx = self._objective_ctx()
        ctx.update(kwargs)
        return _objectives.obj_climate(x, u, dt, metric=metric, **ctx)

    def obj_grid_cost(self, x: ca.MX, u: ca.MX, dt: ca.MX, **kwargs: Any) -> ca.MX:
        """Grid-based cost objective using a CasADi interpolant.

        Args:
            **kwargs:
                interpolant: CasADi interpolant function.
                symbolic: Use symbolic computation. Default True.
                n_dim: Input dimension, 3 (lon,lat,h) or 4 (+ts).
                    Auto-detected from the interpolant by default.
                time_dependent: Multiply cost by dt. Default True.
        """
        return _objectives.obj_grid_cost(x, u, dt, proj=self.proj, **kwargs)

    def to_trajectory(
        self, ts_final: float, x_opt: np.ndarray, u_opt: np.ndarray, **kwargs: Any
    ) -> pd.DataFrame:
        """Convert optimization results to a trajectory DataFrame.

        Args:
            ts_final: Final timestamp
            x_opt: Optimized states
            u_opt: Optimized controls
            **kwargs: Additional arguments including:
                - interpolant: Grid cost interpolant function
                - time_dependent: Whether grid cost is time dependent (default True)
                - n_dim: Dimension of grid cost, 3 or 4 (auto-detected from
                  interpolant if not provided)

        Returns:
            pd.DataFrame: Trajectory with columns including fuel_cost and grid_cost
        """
        # Historically to_trajectory accepted arbitrary kwargs (via
        # kwargs.get) and silently ignored unknowns; preserve that contract
        # by passing only the recognised ones through to the pure helper.
        df, X, U, dt = _trajectory.to_dataframe(
            ts_final,
            x_opt,
            u_opt,
            proj=self.proj,
            nodes=self.nodes,
            dT=self.dT,
            wind=self.wind,
            actype=self.actype,
            engtype=self.engtype,
            use_synonym=self.use_synonym,
            performance_model=self.performance_model,
            bada_path=self.bada_path,
            fuel_model=self._numeric_fuelflow,
            interpolant=kwargs.get("interpolant", None),
            time_dependent=kwargs.get("time_dependent", True),
            n_dim=kwargs.get("n_dim"),
        )
        # Preserve historical side effects for downstream callers/tests.
        self.X = X
        self.U = U
        self.dt = dt
        return df

    def _make_result(self, df: pd.DataFrame | None) -> TrajectoryResult:
        """Package a trajectory DataFrame into a TrajectoryResult.

        Used when trajectory(result_object=True). ``df`` may be None (from a
        rejected solve); it is coerced to an empty DataFrame in the result.
        """
        from ._options import build_result

        stats = dict(self.stats) if getattr(self, "_last_solution", None) else {}
        obj = (
            float(self.objective_value)
            if self.objective_value is not None
            else float("nan")
        )
        return build_result(df, stats, obj, self.grid_cost_value)

    def multi_start_trajectory(
        self,
        objective: str | Callable = "fuel",
        **kwargs: Any,
    ) -> tuple[pd.DataFrame | None, list[dict]]:
        from . import _multi_start

        return _multi_start.run_multi_start(self, objective, **kwargs)
