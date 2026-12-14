"""AeroX aircraft performance integration."""

from __future__ import annotations

from collections.abc import Callable
from inspect import signature
from types import SimpleNamespace
from typing import Any

import casadi as ca

from ._fuel import _evaluate


def _logaddexp(a, b):
    # CasADi 3.7 cannot expand logsumexp to SX. Shift by the larger
    # operand so the exponential is bounded and log1p retains its tail.
    a_larger = a >= b
    shift = ca.if_else(a_larger, a, b)
    gap = ca.if_else(a_larger, b - a, a - b)
    return shift + ca.log1p(ca.exp(gap))


_CASADI = SimpleNamespace(
    exp=ca.exp,
    log=ca.log,
    sqrt=ca.sqrt,
    sin=ca.sin,
    maximum=ca.fmax,
    where=ca.if_else,
    logaddexp=_logaddexp,
)


def _aero():
    try:
        from aerox import aero
    except ModuleNotFoundError as exc:
        if exc.name != "aerox":
            raise
        raise ImportError("Install opentop[aerox] on Python 3.12 or newer.") from exc
    return aero


def _flight_condition(tas, alt, dT, ax):
    """Convert kt, pressure ft and ISA offset K to AeroX's flight variables."""
    h = alt * ax.ft
    tropopause = 11_000.0
    t_trop = ax.T0 + ax.beta * tropopause
    isa = ca.fmax(ax.T0 + ax.beta * h, t_trop)
    sat = isa + dT
    # AeroX uses ISA pressure at pressure altitude, also on nonstandard days.
    ln_delta = -ax.g0 / (ax.beta * ax.R) * ca.log(isa / ax.T0) - (
        ax.g0 * ca.fmax(h - tropopause, 0) / (ax.R * t_trop)
    )
    speed = tas * ax.kts
    mach = speed / ca.sqrt(ax.gamma * ax.R * sat)
    return speed, mach, ln_delta, ca.log(sat / ax.T0)


class AeroXFuelFlow:
    """AeroX clean-flight fuel flow with zero along-path acceleration.

    The optimizer treats airspeed as quasi-steady, as in NeuralFuelFlow.
    The optional engine name and model options are passed to
    `aerox.models.build_fuel_model`.
    """

    def __init__(
        self, actype: str, *, engine: str | None = None, **model_options: Any
    ) -> None:
        ax = _aero()
        from aerox.models import available_fuel_models, build_fuel_model

        self.actype = actype.upper()
        if model_options.get("tsfc") is None and self.actype not in {
            code for code, _ in available_fuel_models()
        }:
            raise ValueError(
                f"No AeroX fuel calibration for {self.actype}. "
                "See aerox.models.available_fuel_models() for calibrated types."
            )
        self.fuel = build_fuel_model(self.actype, engine=engine, **model_options)
        mass, tas, alt, vs, dT = inputs = [
            ca.MX.sym(name) for name in ("mass", "tas", "alt", "vs", "dT")
        ]
        # AeroX accepts symbolic arguments despite its numeric defaults.
        fuel_flow: Callable[..., Any] = self.fuel.fuel_flow
        parameters = signature(fuel_flow).parameters
        if {"tas", "smooth", "xp"} <= parameters.keys():
            # AeroX 0.11+ smooths both the Mach and Reynolds conversions.
            flow = fuel_flow(
                tas=tas * ax.kts,
                h=alt * ax.ft,
                mass=mass,
                vs=vs * ax.fpm,
                dT=dT,
                smooth=True,
                xp=_CASADI,
            )
        else:
            # AeroX 0.9 and 0.10 expose only the log-space symbolic API.
            speed, mach, ln_delta, ln_theta = _flight_condition(tas, alt, dT, ax)
            log_flow, _, _ = self.fuel.log_flow_parts(
                mach,
                ln_delta,
                ca.log(mass),
                vs * ax.fpm / speed,
                0,
                ln_theta,
                xp=_CASADI,  # type: ignore[arg-type]
            )
            flow = ca.exp(log_flow)
        self.function = ca.Function("aerox_enroute", inputs, [flow])

    def enroute(
        self, mass: Any, tas: Any, alt: Any, vs: Any = 0, *, dT: Any = 0
    ) -> Any:
        """Total kg/s for mass (kg), TAS (kt), pressure altitude (ft),
        vertical speed (ft/min) and ISA temperature offset (K).
        """
        return _evaluate(self.function, mass, tas, alt, vs, dT)


class _AeroXThrust:
    """Total available thrust in N at TAS in kt and pressure altitude in ft."""

    def __init__(self, actype: str, engine: str | None) -> None:
        ax = _aero()
        from aerox.models import build_thrust_model

        model = build_thrust_model(actype, engine=engine)
        # Building from an aircraft record resolves its default or named engine.
        assert model.engine is not None
        self.engine = model.engine
        tas, alt, dT = inputs = [ca.MX.sym(name) for name in ("tas", "alt", "dT")]
        _, mach, _, _ = _flight_condition(tas, alt, dT, ax)
        self._ratings = {
            rating: ca.Function(
                f"aerox_{rating}",
                inputs,
                [model.thrust(rating, mach, alt * ax.ft, dT, xp=ca)],  # type: ignore[arg-type]  # AeroX accepts symbolic dT.
            )
            for rating in ("max_climb", "max_cruise")
        }

    def climb(self, tas: Any, alt: Any, *, dT: Any = 0) -> Any:
        return _evaluate(self._ratings["max_climb"], tas, alt, dT)

    def cruise(self, tas: Any, alt: Any, *, dT: Any = 0) -> Any:
        return _evaluate(self._ratings["max_cruise"], tas, alt, dT)


class _AeroXDrag:
    """Total AeroX clean drag in newtons at the requested lift."""

    def __init__(self, actype: str, fuel: Any) -> None:
        ax = _aero()
        if isinstance(fuel, AeroXFuelFlow):
            aircraft = fuel.fuel.aircraft
            geometry = fuel.fuel.drag
        else:
            from aerox import load_aircraft
            from aerox.models.drag import build_drag_model

            aircraft = load_aircraft(actype.upper())
            geometry = build_drag_model(aircraft).expression()

        if aircraft.wing is None or aircraft.wing.area is None:
            raise ValueError(f"AeroX has no wing area for {actype}.")
        mass, tas, alt, dT = inputs = [
            ca.MX.sym(name) for name in ("mass", "tas", "alt", "dT")
        ]
        _, mach, ln_delta, _ = _flight_condition(tas, alt, dT, ax)
        qS = 0.5 * ax.gamma * ax.p0 * ca.exp(ln_delta) * mach**2 * aircraft.wing.area
        cl = mass * ax.g0 / qS
        # Match AeroX FuelModel.drag_n: pressure altitude sets ISA Reynolds number.
        drag = qS * geometry.cd(cl, mach, h=alt * ax.ft, xp=_CASADI)
        self.function = ca.Function("aerox_clean_drag", inputs, [drag])

    def clean(self, mass: Any, tas: Any, alt: Any, *, dT: Any = 0) -> Any:
        return _evaluate(self.function, mass, tas, alt, dT)
