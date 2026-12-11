from __future__ import annotations

from math import pi
from typing import TYPE_CHECKING, Any, Callable

import casadi as ca
import openap.casadi as oc
from openap.aero import fpm, ft, kts

import numpy as np
import pandas as pd

from ._lift import LiftOption
from ._path_validation import PhysicalValidationOptions
from ._types import LatLon
from .base import Base
from .cruise import Cruise

if TYPE_CHECKING:
    from ._fuel import FuelFlowOverride
    from ._options import TrajectoryResult


class Climb(Base):
    """Climb phase trajectory optimizer."""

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
        fuel_model: FuelFlowOverride | None = None,
        lift_limit: LiftOption = "auto",
        thrust_fraction: float = 0.95,
    ) -> None:
        """Climb phase trajectory optimizer.

        Args:
            actype: ICAO aircraft type code.
            origin: ICAO/IATA airport code or (lat, lon) tuple.
            destination: ICAO/IATA airport code or (lat, lon) tuple.
            m0: Initial mass in kg or an MTOW fraction in (0, 1]. Default 0.85.
            engine: Engine type override. Defaults to aircraft default.
            use_synonym: Use aircraft type synonym. Default False.
            dT: ISA temperature deviation (K). Default 0.
            performance_model: One of "openap", "aerox", "bada3", or "bada4".
            bada_path: Path to BADA data when using BADA performance models.
            fuel_model: Still-air fuel override, also used for preliminary cruise.
        """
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
            fuel_model=fuel_model,
            lift_limit=lift_limit,
            thrust_fraction=thrust_fraction,
        )
        self.cruise = Cruise(
            actype,
            origin,
            destination,
            m0=m0,
            engine=engine,
            use_synonym=use_synonym,
            dT=dT,
            performance_model=performance_model,
            bada_path=bada_path,
            fuel_model=fuel_model,
            lift_limit=lift_limit,
            thrust_fraction=thrust_fraction,
        )

    def init_conditions(
        self,
        df_cruise: pd.DataFrame,
        alt_stop: float | None = None,
        waypoints: list[LatLon] | None = None,
    ) -> None:
        """Initialize direct collocation bounds and guesses.

        Args:
            df_cruise: Cruise trajectory DataFrame.
            alt_stop: Stop altitude in feet. If provided, used instead of df_cruise.
        """

        # Convert lat/lon to Cartesian coordinates.
        xp_0, yp_0 = self.proj(self.lon1, self.lat1)
        x_min, x_max, y_min, y_max = self._compute_bbox(waypoints=waypoints)
        od_psi = self._compute_bearing_psi()

        mass_0 = self.mass_init
        mass_oew = self.aircraft["limits"]["OEW"]
        h_min = 100 * ft

        if alt_stop is not None:
            h_toc = alt_stop * ft
            if h_toc > df_cruise.h.iloc[0]:
                print(
                    "The given alt_stop is beyond performance limit, "
                    f"we will use {df_cruise.h.iloc[0] / ft:.0f}"
                )
                h_toc = df_cruise.h.iloc[0]
        else:
            h_toc = df_cruise.h.iloc[0]

        cruise_mach = df_cruise.mach.iloc[0]
        self.traj_range = self.wrap.climb_range()["maximum"] * 1000 * 1.5

        # Initial conditions - Lower and upper bounds
        self.x_0_lb = self.x_0_ub = [xp_0, yp_0, h_min, mass_0, 0]

        # Final conditions - Lower and upper bounds
        self.x_f_lb = [x_min, y_min, h_toc, mass_oew, 0]
        self.x_f_ub = [x_max, y_max, h_toc + 1000, mass_0, 6 * 3600]

        # States - Lower and upper bounds
        self.x_lb = [x_min, y_min, h_min, mass_oew, 0]
        self.x_ub = [x_max, y_max, h_toc, mass_0, 24 * 3600]

        # States - guesses
        xp_guess = xp_0 + np.linspace(
            0, self.traj_range * np.sin(od_psi), self.nodes + 1
        )
        yp_guess = yp_0 + np.linspace(
            0, self.traj_range * np.cos(od_psi), self.nodes + 1
        )
        h_guess = np.linspace(h_min, h_toc, self.nodes + 1)
        m_guess = mass_0 * np.ones(self.nodes + 1)
        ts_guess = np.linspace(0, 6 * 3600, self.nodes + 1)
        self.x_guess = np.vstack([xp_guess, yp_guess, h_guess, m_guess, ts_guess]).T

        # Control init - lower and upper bounds
        self.u_0_lb = [0.1, 0 * fpm, -pi]
        self.u_0_ub = [0.4, 2500 * fpm, 3 * pi]

        # Control final - lower and upper bounds
        self.u_f_lb = [cruise_mach, 0, -pi]
        self.u_f_ub = [cruise_mach, 0, 3 * pi]

        # Control - Lower and upper bound
        self.u_lb = [0.1, 0 * fpm, -pi]
        self.u_ub = [cruise_mach, 2500 * fpm, 3 * pi]

        # Control - guesses
        self.u_guess = [0.2, 1500 * fpm, od_psi]

    def trajectory(
        self,
        objective: str | Callable = "fuel",
        df_cruise: pd.DataFrame | None = None,
        *,
        alt_stop: float | None = None,
        remove_cruise: bool = True,
        initial_guess: pd.DataFrame | None = None,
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
        physical_validation: bool | PhysicalValidationOptions = True,
        return_failed: bool = False,
        result_object: bool = False,
    ) -> pd.DataFrame | TrajectoryResult | None:
        """Compute the optimal climb trajectory.

        Args:
            objective: Optimization objective. Default "fuel".
            df_cruise: Cruise trajectory for target altitude/mach. If None,
                computed automatically.
            alt_stop: Top of climb altitude in feet.
            remove_cruise: Remove level-off points. Default True.
            initial_guess: Optional Mach profile for control initialization.
                Climb still constructs its own state guess.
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
            result_object: If True, return a TrajectoryResult.

        Returns:
            pd.DataFrame (or TrajectoryResult if result_object=True).
        """
        waypoints, waypoint_node_indices = self._filter_waypoints(
            waypoints, waypoint_node_indices, waypoint_min_spacing_m
        )
        self.preliminary_solver_calls = 0
        if df_cruise is None:
            if self.debug:
                print("Finding the preliminary optimal cruise parameters...")
            # This preliminary solve only supplies a phase target/initialization.
            # The final requested phase receives the configured dense validation.
            preliminary = self.cruise.trajectory(objective, physical_validation=False)
            diagnostics = self.cruise.physical_validation_diagnostics
            assert diagnostics is not None
            self.preliminary_solver_calls = diagnostics["solves"]
        else:
            preliminary = df_cruise
        if not isinstance(preliminary, pd.DataFrame):
            raise RuntimeError("preliminary cruise optimization failed")
        df_cruise = preliminary

        if self.debug:
            print("Calculating optimal climbing trajectory...")

        _kwargs = {
            "initial_guess": initial_guess,
            "physical_validation": physical_validation,
            "interpolant": interpolant,
            "n_dim": n_dim,
            "time_dependent": time_dependent,
            "auto_rescale_objective": auto_rescale_objective,
            "exact_hessian": exact_hessian,
            "waypoints": waypoints,
            "waypoint_tolerance_m": waypoint_tolerance_m,
            "waypoint_node_indices": waypoint_node_indices,
            "variable_timestep": waypoints is not None
            if variable_timestep is None
            else variable_timestep,
            "dt_min": dt_min,
            "dt_max": dt_max,
        }
        if dt_max is None:
            _kwargs.pop("dt_max")

        self.init_conditions(df_cruise, alt_stop=alt_stop, waypoints=waypoints)

        X, U = self._build_opti(objective, ts_final_guess=3600, **_kwargs)
        opti = self._opti
        self._last_transcription.physical_contract = "climb"

        # --- Phase-specific constraints ---

        # Smooth Mach number changes
        for k in range(1, self.nodes + 1):
            opti.subject_to(opti.bounded(-0.05, U[k][0] - U[k - 1][0], 0.05))  # type: ignore[arg-type]  # CasADi stubs wrong: bounded(float, expr, float) is valid

        # Total energy model
        for k in range(self.nodes):
            hk = X[k][2]
            hk1 = X[k + 1][2]
            vk = oc.aero.mach2tas(U[k][0], hk, dT=self.dT)
            vk1 = oc.aero.mach2tas(U[k + 1][0], hk1, dT=self.dT)
            interval_dt = self._interval_dt(k)
            dvdt = (vk1 - vk) / interval_dt
            dhdt = (hk1 - hk) / interval_dt
            thrust_max = self._thrust_climb(vk / kts, hk / ft)
            drag = self.drag.clean(X[k][3], vk / kts, hk / ft, dT=self.dT)
            opti.subject_to(
                (thrust_max - drag) / X[k][3] - oc.aero.g0 / vk * dhdt - dvdt >= 0
            )

        # Constrain time and dt
        for k in range(1, self.nodes + 1):
            time_delta = X[k][4] - X[k - 1][4] - self._interval_dt(k - 1)
            opti.subject_to(opti.bounded(-1, time_delta, 1))  # type: ignore[arg-type]  # CasADi stubs wrong

        # Limit vertical acceleration independently of interval duration
        for k in range(1, self.nodes + 1):
            vertical_acceleration = self._control_change_rate(U, k - 1, 1)
            opti.subject_to(
                opti.bounded(
                    -self.MAX_VERTICAL_ACCELERATION,
                    vertical_acceleration,
                    self.MAX_VERTICAL_ACCELERATION,
                )  # type: ignore[arg-type]  # CasADi stubs wrong
            )

        # Limit turn rate independently of interval duration
        for k in range(1, self.nodes + 1):
            turn_rate = self._control_change_rate(U, k - 1, 2)
            opti.subject_to(
                opti.bounded(-self.MAX_TURN_RATE, turn_rate, self.MAX_TURN_RATE)  # type: ignore[arg-type]  # CasADi stubs wrong
            )

        # Final position should be along the cruise trajectory
        if df_cruise is not None:
            xp_1, yp_1 = df_cruise.x.iloc[0], df_cruise.y.iloc[0]
            xp_2, yp_2 = df_cruise.x.iloc[1], df_cruise.y.iloc[1]
            opti.subject_to(
                (yp_2 - yp_1) * (X[-1][0] - xp_1) == (xp_2 - xp_1) * (X[-1][1] - yp_1)
            )

        # Fixed range
        xp_0, yp_0 = self.proj(self.lon1, self.lat1)
        climb_range = ca.sqrt((X[-1][0] - xp_0) ** 2 + (X[-1][1] - yp_0) ** 2)
        opti.subject_to(climb_range == self.traj_range)

        self._constrain_waypoints(
            X,
            waypoints,
            waypoint_tolerance_m=waypoint_tolerance_m,
            waypoint_node_indices=waypoint_node_indices,
        )

        # --- Solve ---
        df = self._solve(X, U, **_kwargs)

        if not self.success and not return_failed:
            df = None

        if df is not None and remove_cruise:
            df = df.query("vertical_rate > 100")

        if result_object:
            return self._make_result(df)
        return df
