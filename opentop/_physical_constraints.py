"""Named physical inequalities, retaining native solver units and conditioning."""

from dataclasses import dataclass
from typing import Any

import casadi as ca
import openap.casadi as oc
from openap.aero import a0, ft, kts, p0

from ._lift import flight_condition, smooth_step


@dataclass(frozen=True)
class ConstraintRow:
    name: str
    raw_unit: str
    audit_unit: str
    lhs: Any
    rhs: Any
    native_buffer_scale: Any
    audit_residual: Any
    audit_atol: float = 1e-7
    buffer: float | ca.MX = 0.0

    def constrain(self, opti):
        # Preserve the exact unbuffered native inequality and its units.
        if isinstance(self.buffer, (int, float)) and self.buffer == 0:
            opti.subject_to(self.lhs >= self.rhs)
        else:
            opti.subject_to(
                self.lhs >= self.rhs + self.buffer * self.native_buffer_scale
            )


def clean_rows(
    optimizer,
    mass,
    tas,
    altitude,
    thrust,
    *,
    lift_drag_margin=0.9,
    buffer=0.0,
):
    drag = optimizer.drag.clean(mass, tas, altitude, dT=optimizer.dT)
    drag_margin = optimizer.thrust_fraction
    scale = ca.fmax(1, thrust)
    propulsion = ConstraintRow(
        "thrust95_drag" if drag_margin == 0.95 else "thrust_drag",
        "N",
        "1",
        thrust * drag_margin,
        drag,
        scale,
        (thrust * drag_margin - drag) / scale,
        buffer=buffer,
    )
    limit = optimizer.lift_limit
    if limit is None:
        lift_drag = optimizer._lift_margin_drag(mass, tas, altitude)
        lift = ConstraintRow(
            "thrust90_lift_drag",
            "N",
            "1",
            thrust * lift_drag_margin,
            lift_drag,
            scale,
            (thrust * lift_drag_margin - lift_drag) / scale,
            buffer=buffer,
        )
        return (propulsion, lift), drag

    slack = limit.slack(optimizer, mass, tas, altitude)
    if not getattr(optimizer, "_clean_cruise_only", False):
        # Appendix D excludes high-lift configurations below 3000 ft. Keep
        # the previous terminal proxy and transition over the next 1000 ft.
        w = smooth_step((altitude - 3000) / 1000)
        terminal = (
            thrust * lift_drag_margin - optimizer._lift_margin_drag(mass, tas, altitude)
        ) / scale
        slack = w * slack + (1 - w) * terminal
    lift = ConstraintRow("maneuver_cl", "1", "1", slack, 0, 1, slack, buffer=buffer)
    rows = [propulsion, lift]
    vmo = optimizer.aircraft.get("vmo")
    if vmo:
        # Compare impact pressures to avoid inverting the CAS relation.
        mach, pressure = flight_condition(optimizer, tas, altitude)
        impact = pressure * ((1 + 0.2 * mach**2) ** 3.5 - 1)
        maximum = p0 * ((1 + 0.2 * (vmo * kts / a0) ** 2) ** 3.5 - 1)
        rows.append(
            ConstraintRow(
                "vmo",
                "Pa",
                "1",
                maximum,
                impact,
                maximum,
                (maximum - impact) / maximum,
                buffer=buffer,
            )
        )
    return tuple(rows), drag


def cruise_energy_row(
    optimizer, phase, thrust, drag, speed, mass, altitude, vs, *, buffer=0.0
):
    """Check actual climbing power independently of the level-flight reserve."""
    if phase == "cruise":
        if optimizer.lift_limit is None:
            return None
        if optimizer.performance_model == "aerox":
            thrust = optimizer._thrust_climb(speed / kts, altitude)
        # Normalize the new cruise constraint by available power. A native
        # watt row can dominate IPOPT scaling for small rescaled objectives.
        slack = (thrust - drag - mass * oc.aero.g0 * vs / speed) / ca.fmax(1, thrust)
        return ConstraintRow("energy", "1", "1", slack, 0, 1, slack, buffer=buffer)
    return energy_row(thrust, drag, speed, mass, vs, buffer=buffer)


def energy_row(thrust, drag, speed, mass, vertical_speed, *, buffer=0.0):
    # Native W algebra is intentionally not replaced by the audit force form.
    lhs = (thrust - drag) * speed - mass * oc.aero.g0 * vertical_speed
    scale = ca.fmax(1, thrust)
    audit = (thrust - drag - mass * oc.aero.g0 * vertical_speed / speed) / scale
    return ConstraintRow(
        "energy", "W", "1", lhs, 0, scale * speed, audit, buffer=buffer
    )


def fuel_row(optimizer, derivative):
    flow = -derivative[3]
    minimum = optimizer.BADA4_MIN_FUELFLOW_KG_S
    return ConstraintRow(
        "fuel_domain", "kg/s", "kg/s", flow, minimum, 1, flow - minimum, buffer=0.0
    )


def physical_rows(optimizer, state, control, *, buffer=0.0, phase="climb"):
    speed = oc.aero.mach2tas(control[0], state[2], dT=optimizer.dT)
    tas, altitude = speed / kts, state[2] / ft
    thrust = optimizer._available_thrust(tas, altitude, phase)
    clean, drag = clean_rows(optimizer, state[3], tas, altitude, thrust, buffer=buffer)
    rows = list(clean)
    row = cruise_energy_row(
        optimizer,
        phase,
        thrust,
        drag,
        speed,
        state[3],
        altitude,
        control[1],
        buffer=buffer,
    )
    if row is not None:
        rows.append(row)
    if optimizer.performance_model == "bada4":
        derivative, _ = optimizer.func_dynamics(state, control, 1.0)
        rows.append(fuel_row(optimizer, derivative))
    return rows
