"""Cruise manoeuvre limits and independent propulsion settings."""

import casadi as ca
import openap.casadi as oc
import pytest
from openap.aero import ft, kts

import numpy as np
import opentop as top
import pandas as pd
from opentop._path_validation import configured_rows
from opentop._physical_constraints import clean_rows


def test_published_curve_and_blend():
    limit = top.LiftLimit()
    # Appendix D includes 1.3 g already. At M_DO, D3 sums to 0.672.
    assert float(limit.usable_cl("a320", 0.753)) == pytest.approx(0.590 * 1.8 * 0.672)
    assert float(limit.usable_cl("B738", 0)) == pytest.approx(0.581 * 1.8)
    x = ca.MX.sym("x")
    f = limit.usable_cl("A320", x * 0.753)
    h, g = ca.hessian(f, x)
    curve = ca.Function("curve", [x], [ca.vertcat(f, g, h)])
    for r in (0.69, 0.71):
        np.testing.assert_allclose(curve(r - 1e-10), curve(r + 1e-10), atol=1e-5)


@pytest.mark.parametrize("backend", ["openap", "aerox"])
def test_cruise_rows(backend):
    if backend == "aerox":
        pytest.importorskip("aerox")
    c = top.Cruise(
        "A320",
        "EHAM",
        "LFPG",
        performance_model=backend,
        lift_limit=top.LiftLimit(),
        thrust_fraction=0.93,
    )
    x = ca.DM([0, 0, 11582.4, 60000, 0])
    u = ca.DM([0.78, 0, 0])
    speed = oc.aero.mach2tas(u[0], x[2])
    rows = configured_rows(c, x, u, ca.DM.zeros(2), "cruise")
    assert [r.name for r in rows] == ["thrust_drag", "maneuver_cl", "vmo", "energy"]
    other, _ = clean_rows(c, x[3], speed / kts, x[2] / ft, 50000)
    assert float(other[0].lhs) == 46500
    assert float(other[1].audit_residual) == float(rows[1].audit_residual)
    assert 0.08 < float(rows[1].audit_residual) < 0.16
    u[0] = 0.55
    assert (
        float(configured_rows(c, x, u, ca.DM.zeros(2), "cruise")[1].audit_residual) < 0
    )


def test_invalid_options():
    with pytest.raises(ValueError, match="parameters"):
        top.LiftLimit().design("unknown")
    with pytest.raises(ValueError, match="load_factor"):
        top.LiftLimit(load_factor=0.9)
    with pytest.raises(ValueError, match="low_speed_ratio"):
        top.LiftLimit(low_speed_ratio=np.nan)
    with pytest.raises(ValueError, match="thrust_fraction"):
        top.Cruise("A320", "EHAM", "LFPG", thrust_fraction=1.1)


def test_default_solve_and_audit():
    c = top.Cruise("A320", "EHAM", "LFPG", m0=60000)
    c.setup(nodes=12)
    c.trajectory(objective="fuel")
    assert c.success
    report = c.physical_validation_diagnostics
    assert report and report["success"]
    rows = report["attempts"][-1]["audit"]["constraints"]
    assert [r["name"] for r in rows] == [
        "thrust95_drag",
        "maneuver_cl",
        "vmo",
        "energy",
    ]


def test_aerox_reference_and_load_sensitivity():
    pytest.importorskip("aerox")
    c = top.Cruise(
        "A320",
        "EHAM",
        "LFPG",
        performance_model="aerox",
        lift_limit=top.LiftLimit(),
    )
    x = ca.DM([0, 0, 11582.4, 60000, 0])
    u = ca.DM([0.78, 0, 0])
    ordinary, lift, *_ = configured_rows(c, x, u, ca.DM.zeros(2), "cruise")
    # Independent ISA calculation using Table 2 S_ref, not the drag model area.
    assert float(lift.audit_residual) == pytest.approx(0.1267841115, abs=1e-8)
    c.lift_limit = top.LiftLimit(load_factor=1.7)
    same, stricter, *_ = configured_rows(c, x, u, ca.DM.zeros(2), "cruise")
    assert float(same.audit_residual) == float(ordinary.audit_residual)
    assert float(stricter.audit_residual) < 0


def test_auto_selection_and_fallback():
    from opentop._lift import resolve_lift_limit

    for code in ("A20N", "A320", "b738", "B77W", "A359", "B78X"):
        assert resolve_lift_limit("auto", code, "aerox") == top.LiftLimit()
    for model in ("bada3", "bada4"):
        assert resolve_lift_limit("auto", "A320", model) is None
        with pytest.raises(ValueError, match="OpenAP or AeroX"):
            resolve_lift_limit(top.LiftLimit(), "A320", model)
    with pytest.warns(UserWarning, match="legacy"):
        assert resolve_lift_limit("auto", "C550", "openap") is None
    with pytest.raises(ValueError, match="parameters"):
        resolve_lift_limit(top.LiftLimit(), "C550", "openap")
    with pytest.raises(ValueError, match="lift_limit"):
        resolve_lift_limit("typo", "A320", "openap")  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("phase", [top.Climb, top.Descent])
def test_preliminary_cruise_respects_settings(phase):
    opt = phase("A320", "EHAM", "EDDF", lift_limit="legacy", thrust_fraction=0.97)
    assert opt.lift_limit is opt.cruise.lift_limit is None
    assert opt.thrust_fraction == opt.cruise.thrust_fraction == 0.97


def test_terminal_transition_and_cruise_thrust_independence():
    opt = top.CompleteFlight("A320", "EHAM", "EDDF")
    assert opt.lift_limit is not None
    for height in (100, 3000, 3500, 4000, 38000):
        tas = 430 if height > 4000 else 210
        values = []
        for thrust in (50000, 80000):
            rows, _ = clean_rows(opt, 60000, tas, height, thrust)
            legacy = 0.9 - float(opt._lift_margin_drag(60000, tas, height)) / thrust
            clean = float(opt.lift_limit.slack(opt, 60000, tas, height))
            expected = (
                legacy
                if height <= 3000
                else clean
                if height >= 4000
                else (legacy + clean) / 2
            )
            values.append(float(rows[1].audit_residual))
            assert values[-1] == pytest.approx(expected)
        if height >= 4000:
            assert values[0] == values[1]


def test_vmo_and_energy_are_distinct_from_maneuver_limit():
    c = top.Cruise("A320", "EHAM", "EDDF")
    state = ca.DM([0, 0, 20000 * ft, 60000, 0])
    rows = configured_rows(c, state, ca.DM([0.82, 0, 0]), ca.DM.zeros(2), "cruise")
    assert float(rows[1].audit_residual) > 0
    assert float(rows[2].audit_residual) < 0
    assert c.aircraft["vmo"] == 350
    for cas in (349, 351):
        tas = oc.aero.cas2tas(cas * kts, state[2]) / kts
        rows, _ = clean_rows(c, state[3], tas, 20000, 60000)
        vmo = next(row for row in rows if row.name == "vmo")
        assert (float(vmo.audit_residual) > 0) == (cas < 350)


def test_aerox_high_altitude_default_regression():
    pytest.importorskip("aerox")
    c = top.Cruise(
        "A320",
        "EHAM",
        "EDDF",
        m0=60000,
        performance_model="aerox",
        mach_value=0.78,
        h_min=38000 * ft,
        h_max=38000 * ft,
    )
    c.setup(nodes=8)
    c.fix_cruise_altitude()
    result = c.trajectory(result_object=True)
    assert result.success, result.status
    assert result.df.altitude.min() == pytest.approx(38000, abs=0.1)
    assert c.physical_validation_diagnostics is not None
    assert c.physical_validation_diagnostics["success"]
    x = ca.DM([0, 0, 38000 * ft, 60000, 0])
    u = ca.DM([0.78, 2.54, 0])
    rows = configured_rows(c, x, u, ca.DM.zeros(2), "cruise")
    v = oc.aero.mach2tas(u[0], x[2])
    drag = c.drag.clean(x[3], v / kts, 38000)
    climb = c._thrust_climb(v / kts, 38000)
    assert float(rows[-1].lhs) == pytest.approx(
        float(((climb - drag) * v - x[3] * 9.80665 * u[1]) / (climb * v))
    )
    assert float(rows[0].lhs) == pytest.approx(
        float(0.95 * c.thrust.cruise(v / kts, 38000))
    )


@pytest.mark.parametrize(
    "code, area, mach, cl_do",
    [
        ("A319", 122.4, 0.753, 0.569),
        ("B738", 124.6, 0.758, 0.581),
        ("A333", 361.6, 0.786, 0.535),
        ("B77W", 427.8, 0.811, 0.542),
    ],
)
def test_type_specific_area_and_mass_derivative(code, area, mach, cl_do):
    c = top.Cruise(code, "EHAM", "EDDF")
    m = ca.MX.sym("mass")
    h = 10000.0
    tas = oc.aero.mach2tas(mach, h) / kts
    rows, _ = clean_rows(c, m, tas, h / ft, 100000)
    slack = rows[1].audit_residual
    f = ca.Function("mass_sensitivity", [m], [slack, ca.jacobian(slack, m)])
    margin, derivative = f(c.mass_init)
    expected = -9.80665 / (0.7 * float(oc.aero.pressure(h)) * mach**2 * area)
    assert float(derivative) == pytest.approx(expected, rel=1e-8)
    assert float(margin) == pytest.approx(1.8 * cl_do * 0.672 + expected * c.mass_init)


def test_solver_scaling_respects_explicit_target():
    c = top.Cruise("A320", "EHAM", "EDDF")
    key = "nlp_scaling_obj_target_gradient"
    c.setup(ipopt_kwargs={key: 0.25})
    c._objective_rescale = 1000.0
    assert c._effective_solver_options()["ipopt." + key] == 0.25


def test_numpy_lift_curve_preserves_mach_grid():
    limit = top.LiftLimit()
    mach = np.array([0.51, 0.5271, 0.78])
    expected = [float(limit.usable_cl("A320", v)) for v in mach]
    np.testing.assert_allclose(limit.usable_cl("A320", mach), expected)
    grid = np.tile(mach, (2, 1))
    np.testing.assert_allclose(limit.usable_cl("A320", grid), [expected, expected])


@pytest.mark.parametrize("mach", [0.78, 0.84])
def test_descent_mach_bounds_with_supplied_cruise(mach):
    seed = pd.DataFrame({"mass": [55000], "h": [35000 * ft], "mach": [mach]})
    for mode in ("auto", "legacy"):
        d = top.Descent("A320", "EHAM", "EDDF", lift_limit=mode)
        d.setup(nodes=10)
        d.init_conditions(seed)
        cap = d.mach_max if mode == "auto" else np.inf
        assert d.u_0_ub[0] == min(mach + 0.1, cap)
        assert d.u_ub[0] == min(mach, cap)


@pytest.mark.parametrize("backend", ["openap", "aerox"])
def test_fast_descent_stays_below_mmo(backend):
    if backend == "aerox":
        pytest.importorskip("aerox")
    d = top.Descent("A320", "EHAM", "EDDF", performance_model=backend, m0=55000)
    d.setup(nodes=12)
    seed = pd.DataFrame({"mass": [55000], "h": [35000 * ft], "mach": [0.78]})
    result = d.trajectory(
        "time", df_cruise=seed, remove_cruise=False, result_object=True
    )
    assert result is not None
    assert result.success, result.status
    assert result.df.mach.max() <= d.mach_max + 1e-6
