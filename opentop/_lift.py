"""Clean manoeuvre limit, Poll & Schumann (doi:10.1017/aer.2024.141)."""

import warnings
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import casadi as ca
import openap.casadi as oc
from openap.aero import ft, kts

import numpy as np

from .aerox import _aero, _flight_condition

# Table 2. Keep the reference area paired with its design lift coefficient.
# ICAO: S_ref (m^2), M_DO, CL_DO
_DESIGN = {
    "A20N": (122.4, 0.753, 0.598),
    "A21N": (122.4, 0.753, 0.626),
    "A306": (260.0, 0.753, 0.519),
    "A310": (219.0, 0.772, 0.558),
    "A318": (122.4, 0.753, 0.564),
    "A319": (122.4, 0.753, 0.569),
    "A320": (122.4, 0.753, 0.590),
    "A321": (122.4, 0.753, 0.606),
    "A332": (361.6, 0.786, 0.528),
    "A333": (361.6, 0.786, 0.535),
    "A338": (374.0, 0.786, 0.530),
    "A339": (374.0, 0.786, 0.539),
    "A343": (361.6, 0.786, 0.561),
    "A359": (445.0, 0.820, 0.493),
    "A35K": (465.0, 0.820, 0.500),
    "A388": (845.0, 0.820, 0.446),
    "B37M": (121.9, 0.763, 0.573),
    "B38M": (121.9, 0.763, 0.581),
    "B39M": (121.9, 0.763, 0.599),
    "B733": (102.0, 0.729, 0.578),
    "B734": (102.5, 0.729, 0.579),
    "B735": (103.7, 0.729, 0.550),
    "B737": (124.6, 0.758, 0.567),
    "B738": (124.6, 0.758, 0.581),
    "B739": (124.6, 0.758, 0.585),
    "B744": (547.0, 0.810, 0.465),
    "B748": (594.0, 0.830, 0.458),
    "B752": (189.0, 0.772, 0.497),
    "B762": (283.3, 0.772, 0.500),
    "B763": (283.3, 0.772, 0.470),
    "B772": (427.8, 0.811, 0.495),
    "B773": (427.8, 0.811, 0.515),
    "B77L": (427.8, 0.811, 0.519),
    "B77W": (427.8, 0.811, 0.542),
    "B788": (377.0, 0.815, 0.508),
    "B789": (377.0, 0.815, 0.509),
    "B78X": (377.0, 0.815, 0.513),
    "CRJ9": (69.0, 0.753, 0.550),
    "E145": (51.2, 0.704, 0.570),
    "E170": (72.7, 0.733, 0.598),
    "E190": (86.0, 0.758, 0.594),
    "E195": (92.5, 0.758, 0.584),
    "E290": (110.0, 0.758, 0.578),
    "E75L": (83.0, 0.733, 0.556),
    "GLF5": (105.6, 0.772, 0.508),
}


def smooth_step(x):
    """Quintic transition with zero slope and curvature at both ends."""
    t = np.clip(x, 0, 1) if isinstance(x, np.ndarray) else ca.fmin(1, ca.fmax(0, x))
    return t**3 * (10 + t * (-15 + 6 * t))


@dataclass(frozen=True)
class LiftLimit:
    """Approximate usable CL, not a certified buffet or stall envelope.

    Appendix D already includes 1.3 g. Other load factors assume unchanged
    onset CL and are sensitivity experiments. low_speed_ratio is Eq. D5.
    """

    load_factor: float = 1.3
    low_speed_ratio: float = 1.8

    def __post_init__(self):
        if not isfinite(self.load_factor) or self.load_factor < 1:
            raise ValueError("load_factor must be finite and >= 1")
        if not isfinite(self.low_speed_ratio) or self.low_speed_ratio <= 0:
            raise ValueError("low_speed_ratio must be finite and positive")

    @staticmethod
    def design(actype: str):
        try:
            return _DESIGN[actype.upper().split("-", 1)[0]]
        except KeyError:
            raise ValueError(f"No Poll-Schumann lift parameters for {actype}") from None

    def usable_cl(self, actype: str, mach):
        _, m_do, cl_do = self.design(actype)
        r = mach / m_do
        low = 1 + r * (0.089 - 0.603 * r)
        high = 7.373 + r * (-23.479 + r * (27.713 - 10.935 * r))
        # The rounded D1/D3 regressions disagree at 0.7. Quintic blend
        # keeps value and first two derivatives continuous for IPOPT.
        w = smooth_step((r - 0.69) / 0.02)
        return (
            cl_do
            * self.low_speed_ratio
            * (low + w * (high - low))
            * (1.3 / self.load_factor)
        )

    def slack(self, optimizer, mass, tas, altitude):
        area, _, _ = self.design(optimizer.actype)
        mach, pressure = flight_condition(optimizer, tas, altitude)
        q = 0.7 * pressure * mach**2
        return self.usable_cl(optimizer.actype, mach) - mass * oc.aero.g0 / (q * area)


def flight_condition(optimizer, tas, altitude):
    """Mach and static pressure in Pa using the drag model's atmosphere."""
    if optimizer.performance_model == "aerox":
        ax = _aero()
        _, mach, ln_delta, _ = _flight_condition(tas, altitude, optimizer.dT, ax)
        return mach, ax.p0 * ca.exp(ln_delta)
    h = altitude * ft
    return (
        oc.aero.tas2mach(tas * kts, h, dT=optimizer.dT),
        oc.aero.pressure(h, dT=optimizer.dT),
    )


LiftOption = LiftLimit | Literal["auto", "legacy"]


def resolve_lift_limit(option: LiftOption, actype: str, model: str) -> LiftLimit | None:
    if option == "legacy":
        return None
    if option != "auto" and not isinstance(option, LiftLimit):
        raise ValueError("lift_limit must be 'auto', 'legacy' or a LiftLimit")
    if model not in {"openap", "aerox"}:
        if option == "auto":
            return None
        raise ValueError("LiftLimit requires OpenAP or AeroX")
    try:
        LiftLimit.design(actype)
    except ValueError:
        if option != "auto":
            raise
        warnings.warn(
            f"No maneuver data for {actype}. Using legacy lift limit.", stacklevel=4
        )
        return None
    return LiftLimit() if option == "auto" else option
