from __future__ import annotations

import warnings
from math import pi
from typing import TYPE_CHECKING, Any, Callable

import casadi as ca
import openap.casadi as oc
from openap.aero import fpm, ft, kts

import numpy as np
import pandas as pd

from ._continuous_step import ContinuousStepClimb, step_timestep_defaults
from ._lift import LiftOption
from ._path_validation import PhysicalValidationOptions
from ._physical_constraints import cruise_energy_row
from ._step_climb import (
    SparseAscent,
    StepClimbOptions,
    resolve_step_climb,
    validate_step_climb_objective,
)
from ._track import constrain_track, project_track, validate_track
from ._transcription import AircraftTranscription
from ._types import LatLon
from .base import Base

if TYPE_CHECKING:
    from ._fuel import FuelFlowOverride
    from ._options import TrajectoryResult


class Cruise(Base):
    """Cruise phase trajectory optimizer."""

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
        *,
        h_min: float | None = None,
        h_max: float | None = None,
        payload: float | None = None,
        fuel_model: FuelFlowOverride | None = None,
        mach_value: float | None = None,
        lift_limit: LiftOption = "auto",
        thrust_fraction: float = 0.95,
    ) -> None:
        super().__init__(
            actype,
            origin,
            destination,
            m0=m0,
            engine=engine,
            use_synonym=use_synonym,
            dT=dT,
            performance_model=performance_model,
            bada_path=bada_path,
            payload=payload,
            fuel_model=fuel_model,
            lift_limit=lift_limit,
            thrust_fraction=thrust_fraction,
        )

        self._clean_cruise_only = h_min is None or h_min >= 4000 * ft
        self.fix_mach = False
        self.fix_alt = False
        self.fix_track = False
        self.allow_descent = False
        self.h_min = h_min
        self.h_max = h_max
        self.track_ref = None
        self._track_coordinates = None
        self._track_tolerance_m = 1000.0
        self.mach_value = mach_value

    def fix_mach_number(self):
        """Constrain Mach number to be constant during cruise."""
        self.fix_mach = True

    def fix_cruise_altitude(self):
        """Constrain altitude to be constant (no climb/descent)."""
        self.fix_alt = True

    def follow_track(self, lat: Any, lon: Any, *, tolerance_m: float = 1000.0) -> None:
        """Constrain the ground track to a cubic spline through recorded points.

        Coordinates must be matching finite 1D arrays with at least four points
        and no consecutive duplicates. Endpoints within 1 km are snapped to the
        flight origin/destination. Boundary nodes lie on the spline; interior
        collocation and quarter-interval samples may deviate by ``tolerance_m``
        (default 1,000 m). This is a sampled constraint, not a continuous guarantee;
        use more nodes for sharply curved tracks. Turn-rate limits remain active.
        """
        if not np.isfinite(tolerance_m) or tolerance_m <= 0:
            raise ValueError("track tolerance_m must be finite and positive")
        if self.fix_track:
            raise ValueError("follow_track cannot be combined with fix_track_angle")
        coordinates = validate_track(
            lat, lon, (self.lat1, self.lon1), (self.lat2, self.lon2)
        )
        track_ref = project_track(*coordinates, self.proj)
        self._track_coordinates = coordinates
        self.track_ref = track_ref
        self._track_tolerance_m = float(tolerance_m)

    def fix_track_angle(self):
        """Constrain heading to be constant (great circle track)."""
        if self._track_coordinates is not None:
            raise ValueError("fix_track_angle cannot be combined with follow_track")
        self.fix_track = True

    def allow_cruise_descent(self):
        """Allow descending during cruise (step descent)."""
        self.allow_descent = True

    def init_conditions(self, **kwargs: Any) -> None:
        """Initialize direct collocation bounds and guesses."""

        if self._track_coordinates is not None:
            # MultiAircraft temporarily changes the optimizer projection.
            self.track_ref = project_track(*self._track_coordinates, self.proj)

        # Convert lat/lon to Cartesian coordinates.
        xp_0, yp_0 = self.proj(self.lon1, self.lat1)
        xp_f, yp_f = self.proj(self.lon2, self.lat2)
        x_min, x_max, y_min, y_max = self._compute_bbox(
            margin_m=kwargs.get("route_margin_m", 10_000),
            waypoints=kwargs.get("waypoints"),
        )

        if self.track_ref is not None:
            x_ref, y_ref, length = self.track_ref
            samples = np.linspace(0, length, max(1000, self.nodes * 10))
            track_x = np.asarray(x_ref(samples)).ravel()
            track_y = np.asarray(y_ref(samples)).ravel()
            margin = kwargs.get("route_margin_m", 10_000)
            x_min, x_max = (
                min(x_min, track_x.min() - margin),
                max(x_max, track_x.max() + margin),
            )
            y_min, y_max = (
                min(y_min, track_y.min() - margin),
                max(y_max, track_y.max() + margin),
            )

        ts_min = 0
        route_length = self.track_ref[2] if self.track_ref else self.range
        ts_max = max(5, route_length / 1000 / 500) * 3600

        h_max = kwargs.get(
            "h_max",
            self.h_max
            if self.h_max is not None
            else self.aircraft["limits"]["ceiling"],
        )
        h_min = kwargs.get(
            "h_min", self.h_min if self.h_min is not None else 15_000 * ft
        )

        if not (np.isfinite(h_min) and np.isfinite(h_max) and 0 < h_max):
            raise ValueError("altitude bounds must be finite with h_max > 0")
        h_max = min(h_max, self.aircraft["limits"]["ceiling"])
        if "h_min" not in kwargs and self.h_min is None:
            if h_min > h_max:
                h_min = min(100 * ft, h_max)
        if h_min > h_max:
            raise ValueError("h_min must not exceed h_max")

        self._clean_cruise_only = h_min >= 4000 * ft
        psi = self._compute_bearing_psi()

        # Initial conditions - Lower upper bounds
        self.x_0_lb = [xp_0, yp_0, h_min, self.mass_init_lb, ts_min]
        self.x_0_ub = [xp_0, yp_0, h_max, self.mass_init_ub, ts_min]

        # Final conditions - Lower and upper bounds
        self.x_f_lb = [xp_f, yp_f, h_min, self.mass_min, ts_min]
        self.x_f_ub = [xp_f, yp_f, h_max, self.mass_init_ub, ts_max]

        # States - Lower and upper bounds
        self.x_lb = [x_min, y_min, h_min, self.mass_min, ts_min]
        self.x_ub = [x_max, y_max, h_max, self.mass_init_ub, ts_max]

        # Control init - lower and upper bounds
        self.u_0_lb = [0.5, -500 * fpm, psi - pi / 4]
        self.u_0_ub = [self.mach_max, 500 * fpm, psi + pi / 4]

        # Control final - lower and upper bounds
        self.u_f_lb = [0.5, -500 * fpm, psi - pi / 4]
        self.u_f_ub = [self.mach_max, 500 * fpm, psi + pi / 4]

        # Control - Lower and upper bound
        self.u_lb = [0.5, -500 * fpm, psi - pi / 2]
        self.u_ub = [self.mach_max, 500 * fpm, psi + pi / 2]

        if self.track_ref is not None:
            # Permit headings along curved routes, including a wrap through north.
            headings = np.unwrap(np.arctan2(np.diff(track_x), np.diff(track_y)))
            headings += 2 * pi * round((psi - headings[0]) / (2 * pi))
            self.u_0_lb[2], self.u_0_ub[2] = headings[0] - pi / 4, headings[0] + pi / 4
            self.u_f_lb[2], self.u_f_ub[2] = (
                headings[-1] - pi / 4,
                headings[-1] + pi / 4,
            )
            self.u_lb[2], self.u_ub[2] = (
                headings.min() - pi / 4,
                headings.max() + pi / 4,
            )

        # Initial guess - states
        initial_guess = kwargs.get("initial_guess", None)
        self.x_guess = (
            self.initial_guess(initial_guess)
            if initial_guess is not None
            else self.initial_guess()
        )

        if self.track_ref is not None and initial_guess is None:
            x_ref, y_ref, length = self.track_ref
            progress = np.linspace(0, length, self.nodes + 1)
            self.x_guess[:, 0] = np.asarray(x_ref(progress)).ravel()
            self.x_guess[:, 1] = np.asarray(y_ref(progress)).ravel()

        # Initial guess - controls
        self.u_guess = [0.7, 0, psi]

    def _add_formulation(
        self,
        opti: ca.Opti,
        objective: str | Callable = "fuel",
        *,
        max_fuel: float | None = None,
        initial_guess: pd.DataFrame | None = None,
        h_min: float | None = None,
        h_max: float | None = None,
        interpolant: Any = None,
        n_dim: int | None = None,
        time_dependent: bool = False,
        auto_rescale_objective: bool = False,
        exact_hessian: bool = False,
        waypoints: list[LatLon] | None = None,
        waypoint_tolerance_m: float = 2_000.0,
        waypoint_node_indices: list[int] | None = None,
        variable_timestep: bool | None = None,
        dt_min: float | None = None,
        dt_max: float | None = None,
        route_margin_m: float = 10_000.0,
        name_prefix: str = "flight",
        minimize: bool = False,
        step_climb: bool | StepClimbOptions = False,
    ) -> AircraftTranscription:
        """Add this cruise phase to an existing CasADi Opti stack."""
        step_options = resolve_step_climb(step_climb)
        validate_step_climb_objective(step_options, objective)
        if (
            step_options is not None
            and step_options.method == "continuous"
            and variable_timestep is False
        ):
            raise ValueError(
                "continuous step_climb requires variable_timestep=True; "
                "use method='legacy' for fixed interval times"
            )
        if step_options is not None:
            variable_timestep = True if variable_timestep is None else variable_timestep
            dt_min, dt_max = step_timestep_defaults(
                self, dt_min, dt_max, method=step_options.method
            )
        if step_options is not None and not minimize:
            raise ValueError("step_climb requires a single-aircraft trajectory solve")
        if step_options is not None and self.allow_descent:
            raise ValueError("step_climb cannot be combined with allow_cruise_descent")
        kwargs = {
            "initial_guess": initial_guess,
            "interpolant": interpolant,
            "n_dim": n_dim,
            "time_dependent": time_dependent,
            "auto_rescale_objective": auto_rescale_objective,
            "exact_hessian": exact_hessian or self._track_coordinates is not None,
            "waypoints": waypoints,
            "waypoint_tolerance_m": waypoint_tolerance_m,
            "waypoint_node_indices": waypoint_node_indices,
            "variable_timestep": waypoints is not None
            if variable_timestep is None
            else variable_timestep,
            "dt_min": dt_min,
            "dt_max": dt_max,
            "route_margin_m": route_margin_m,
        }
        if dt_max is None:
            kwargs.pop("dt_max")
        init_kwargs = dict(kwargs)
        if h_min is not None:
            init_kwargs["h_min"] = h_min
        if h_max is not None:
            init_kwargs["h_max"] = h_max
        if h_max is not None or self.h_max is not None:
            kwargs["h_max"] = h_max if h_max is not None else self.h_max
        self.init_conditions(**init_kwargs)
        if step_options is not None:
            for bounds in (self.u_0_ub, self.u_f_ub, self.u_ub):
                bounds[1] = step_options.max_climb_rate_fpm * fpm

        transcription = self._add_transcription(
            opti,
            objective,
            ts_final_guess=(self.track_ref[2] if self.track_ref else self.range) / 200,
            minimize=minimize,
            name_prefix=name_prefix,
            **kwargs,
        )
        X, U = transcription.X, transcription.U
        transcription.physical_contract = "cruise_step" if step_options else "cruise"
        if step_options is not None and step_options.method == "continuous":
            self._auto_expand = (
                self.performance_model == "openap"
                and (self.wind is None or self._auto_expand)
                and interpolant is None
                and getattr(self, "track_ref", None) is None
                and self.fuel_model is None
            )
        if self.track_ref is not None and initial_guess is None:
            x_ref, y_ref, length = self.track_ref
            progress = np.linspace(0, length, self.nodes + 1)
            step = min(1.0, length / 1000)
            before, after = (
                np.maximum(0, progress - step),
                np.minimum(length, progress + step),
            )
            dx = np.asarray(x_ref(after) - x_ref(before)).ravel()
            dy = np.asarray(y_ref(after) - y_ref(before)).ravel()
            headings = np.unwrap(np.arctan2(dx, dy))
            headings += 2 * pi * round((self.u_guess[2] - headings[0]) / (2 * pi))
            for control, heading in zip(U, headings):
                opti.set_initial(control[2], heading)

        # Nonlinear performance constraints need checks inside each interval.
        performance_points = (
            [(k, tau) for k in range(self.nodes) for tau in (0.25, 0.5, 0.75)]
            if step_options is not None
            else ()
        )
        for state, control in transcription.path_points(performance_points):
            v = oc.aero.mach2tas(control[0], state[2], dT=self.dT)
            tas, alt = v / kts, state[2] / ft
            thrust_max = self._available_thrust(
                tas, alt, transcription.physical_contract
            )
            drag = self._constrain_clean_performance(
                opti, state[3], tas, alt, thrust_max
            )
            energy = cruise_energy_row(
                self,
                transcription.physical_contract,
                thrust_max,
                drag,
                v,
                state[3],
                alt,
                control[1],
                buffer=getattr(self, "_physical_path_buffer", 0.0),
            )
            if energy is not None:
                energy.constrain(opti)

        # ts and dt consistency
        for k in range(self.nodes):
            opti.subject_to(
                opti.bounded(-1, X[k + 1][4] - X[k][4] - self._interval_dt(k), 1)  # type: ignore[arg-type]
            )

        # A prescribed track must still satisfy the aircraft turn-rate limit.
        for k in range(self.nodes):
            turn_rate = self._control_change_rate(U, k, 2)
            opti.subject_to(
                opti.bounded(-self.MAX_TURN_RATE, turn_rate, self.MAX_TURN_RATE)  # type: ignore[arg-type]
            )

        # Limit vertical acceleration independently of interval duration
        for k in range(self.nodes):
            vertical_acceleration = self._control_change_rate(U, k, 1)
            opti.subject_to(
                opti.bounded(
                    -self.MAX_VERTICAL_ACCELERATION,
                    vertical_acceleration,
                    self.MAX_VERTICAL_ACCELERATION,
                )  # type: ignore[arg-type]
            )

        # Pin Mach to a given value (mach_value) or keep it constant (fix_mach)
        if self.mach_value is not None:
            for k in range(self.nodes + 1):
                opti.subject_to(U[k][0] == self.mach_value)
        elif self.fix_mach:
            for k in range(self.nodes):
                opti.subject_to(U[k + 1][0] == U[k][0])

        if self.fix_alt:
            for k in range(self.nodes + 1):
                opti.subject_to(U[k][1] == 0)

        if self.fix_track:
            for k in range(self.nodes):
                opti.subject_to(U[k + 1][2] == U[k][2])

        if self.track_ref is not None:
            constrain_track(transcription, self.track_ref, self._track_tolerance_m)

        if not self.allow_descent:
            for k in range(self.nodes + 1):
                opti.subject_to(U[k][1] >= 0)

        self._constrain_waypoints(
            X,
            waypoints,
            waypoint_tolerance_m=waypoint_tolerance_m,
            waypoint_node_indices=waypoint_node_indices,
        )

        opti.subject_to(opti.bounded(0, X[0][3] - X[-1][3], self.fuel_max))  # type: ignore[arg-type]
        if max_fuel is not None:
            opti.subject_to(X[0][3] - X[-1][3] <= max_fuel)

        self._step_climb_formulation = (
            (
                ContinuousStepClimb
                if step_options.method == "continuous"
                else SparseAscent
            ).add(transcription, step_options, 0, self.nodes)
            if step_options is not None
            else None
        )

        return transcription

    def trajectory(
        self,
        objective: str | Callable = "fuel",
        *,
        max_fuel: float | None = None,
        return_failed: bool = False,
        initial_guess: pd.DataFrame | None = None,
        h_min: float | None = None,
        h_max: float | None = None,
        interpolant: Any = None,
        n_dim: int | None = None,
        time_dependent: bool = False,
        auto_rescale_objective: bool = False,
        exact_hessian: bool = False,
        waypoints: list[LatLon] | None = None,
        waypoint_tolerance_m: float = 2_000.0,
        waypoint_min_spacing_m: float = 0.0,
        waypoint_node_indices: list[int] | None = None,
        variable_timestep: bool | None = None,
        dt_min: float | None = None,
        dt_max: float | None = None,
        route_margin_m: float = 10_000.0,
        physical_validation: bool | PhysicalValidationOptions = True,
        result_object: bool = False,
        step_climb: bool | StepClimbOptions = False,
    ) -> pd.DataFrame | TrajectoryResult:
        """Compute the optimal cruise trajectory.

        Args:
            objective: Optimization objective. Default "fuel".
            max_fuel: Maximum fuel constraint (kg).
            return_failed: Return result even if optimization fails.
            initial_guess: DataFrame to use as initial guess.
            h_min: Minimum cruise altitude bound in meters. Defaults to the
                constructor value, or 15,000 ft if unset.
            h_max: Maximum cruise altitude bound in meters. Defaults to the
                constructor value, or the aircraft ceiling if unset.
            interpolant: CasADi grid-cost interpolant (optional).
            n_dim: Interpolant input dimension (3 or 4). Auto-detected
                from the interpolant by default.
            time_dependent: Grid cost is time-dependent. Default False.
            auto_rescale_objective: Rescale objective to O(1). Default False.
            exact_hessian: Force IPOPT exact Hessian. Default False.
            waypoints: Ordered waypoint list as (lat, lon) pairs.
            waypoint_tolerance_m: Maximum waypoint miss distance in meters.
            waypoint_min_spacing_m: Skip waypoints closer than this projected
                distance to the last retained point or a flight endpoint, before
                constructing the problem. Default 0 disables thinning. This
                relaxes the supplied route constraints; mandatory fixes must
                not be thinned. The dynamics mesh is unchanged. Retained and
                skipped points are available as active_waypoints and
                skipped_waypoints on the optimizer.
            waypoint_node_indices: Optional interior node indices assigned to
                waypoints. Defaults to evenly spaced ordered interior nodes.
            variable_timestep: Optimize interval durations. Defaults to True
                when waypoints are supplied, otherwise False.
            dt_min: Minimum interval duration in seconds for variable timesteps.
                Defaults to an automatic fraction of the expected interval duration.
            dt_max: Maximum interval duration in seconds for variable timesteps.
            route_margin_m: Lateral projected-coordinate bound around the route.
                Defaults to 10,000 meters.
            result_object: If True, return a TrajectoryResult instead of a
                DataFrame. Default False.
            physical_validation: Audit the configured physical constraints at
                161 points per interval and repair at most twice by default.
                False explicitly disables this audit. Failure is returned only
                as a diagnostic frame when return_failed=True.
            step_climb: Optimize optional continuous cruise-climb pulses with
                no minimum climb rate or penalty. Rates, timing, and altitudes
                are free; level dwells and ramp durations remain constrained.
                Initial climb and final descent keep their phase constraints.
                Uses variable timesteps with route/mesh-aware default bounds.
                One solve plus at most two physical repairs is the default;
                there is no global-optimality guarantee. Explicit legacy
                StepClimbOptions retain the older candidate search.
                Requires objective="fuel". Default False.


        Returns:
            pd.DataFrame (or TrajectoryResult if result_object=True).
        """
        waypoints, waypoint_node_indices = self._filter_waypoints(
            waypoints, waypoint_node_indices, waypoint_min_spacing_m
        )
        step_options = resolve_step_climb(step_climb)
        if step_options is not None:
            variable_timestep = True if variable_timestep is None else variable_timestep
            dt_min, dt_max = step_timestep_defaults(
                self, dt_min, dt_max, method=step_options.method
            )
        solve_kwargs = {
            "initial_guess": initial_guess,
            "physical_validation": physical_validation,
            "interpolant": interpolant,
            "n_dim": n_dim,
            "time_dependent": time_dependent,
            "auto_rescale_objective": auto_rescale_objective,
            "exact_hessian": exact_hessian or self._track_coordinates is not None,
            "waypoints": waypoints,
            "waypoint_tolerance_m": waypoint_tolerance_m,
            "waypoint_node_indices": waypoint_node_indices,
            "variable_timestep": waypoints is not None
            if variable_timestep is None
            else variable_timestep,
            "dt_min": dt_min,
            "dt_max": dt_max,
            "route_margin_m": route_margin_m,
        }
        if dt_max is None:
            solve_kwargs.pop("dt_max")
        opti = ca.Opti()
        transcription = self._add_formulation(
            opti,
            objective,
            max_fuel=max_fuel,
            initial_guess=initial_guess,
            h_min=h_min,
            h_max=h_max,
            interpolant=interpolant,
            n_dim=n_dim,
            time_dependent=time_dependent,
            auto_rescale_objective=auto_rescale_objective,
            exact_hessian=exact_hessian,
            waypoints=waypoints,
            waypoint_tolerance_m=waypoint_tolerance_m,
            waypoint_node_indices=waypoint_node_indices,
            variable_timestep=variable_timestep,
            dt_min=dt_min,
            dt_max=dt_max,
            route_margin_m=route_margin_m,
            minimize=True,
            step_climb=step_climb,
        )

        self._last_transcription = transcription
        # --- Solve ---
        self.step_climb_penalty = None
        self.step_climb_stats = []
        self.step_climb_diagnostics = None
        if self._step_climb_formulation is None:
            df = self._solve(transcription.X, transcription.U, **solve_kwargs)
        else:
            df = self._step_climb_formulation.solve(self, **solve_kwargs)
        df_copy = df.copy()

        if not self._last_solution.stats()["success"]:
            warnings.warn("flight might be infeasible.")
            df = None

        if (
            df is not None
            and df.altitude.max() < 5000
            and h_max is None
            and self.h_max is None
        ):
            warnings.warn("max altitude < 5000 ft, optimization seems to have failed.")
            self._reject_solution("Trajectory_Altitude_Check_Failed")
            df = None

        if df is not None:
            final_mass = df.mass.iloc[-1]
            if final_mass < self.mass_min - self.MASS_CONSTRAINT_TOL_KG:
                warnings.warn(
                    "final mass condition violated (smaller than minimum mass)."
                )
                self._reject_solution("Trajectory_Minimum_Mass_Check_Failed")
                df = None

        if return_failed:
            df = df_copy

        if result_object:
            return self._make_result(df)
        return df  # type: ignore[return-value]  # df may be None on failed solves; callers handle this
