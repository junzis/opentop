from importlib.util import find_spec
from inspect import signature

import casadi as ca
import pytest

import numpy as np
import opentop as top

if find_spec("aerox") is None:
    pytestmark = pytest.mark.skip(reason="requires the optional aerox extra")
else:
    from aerox import aero
    from aerox.models import build_fuel_model, build_thrust_model

STATES = np.array(
    [
        [66000, 380, 18000, 1400, 6],
        [66159, 448, 32000, 0, 0],
        [61000, 445, 37000, 0, 10],
        [60000, 310, 14000, -1100, 4],
    ],
    dtype=float,
)


@pytest.fixture(scope="module")
def fuel():
    return top.AeroXFuelFlow("a320", engine="CFM56-5B4")


def numpy_flow(model, state):
    mass, tas, alt, vs, dt = state
    h = alt * aero.ft
    mach = tas * aero.kts / np.sqrt(aero.gamma * aero.R * (aero.temperature(h) + dt))
    return model.fuel_flow(mach, h, mass, vs=vs * aero.fpm, dT=dt)


def test_values_and_broadcasting(fuel):
    reference = build_fuel_model("A320", engine="CFM56-5B4")
    mass, tas, alt, vs, dt = STATES.T
    actual = fuel.enroute(mass, tas, alt, vs, dT=dt)
    np.testing.assert_allclose(actual, numpy_flow(reference, STATES.T), rtol=1e-13)
    np.testing.assert_allclose(actual, [1.1390, 0.7172, 0.6444, 0.2382], atol=5e-5)
    grid = fuel.enroute(mass[:, None], tas, alt, vs, dT=dt)
    np.testing.assert_allclose(
        grid, numpy_flow(reference, (mass[:, None], tas, alt, vs, dt)), rtol=1e-13
    )
    assert isinstance(fuel.enroute(66159, 448, 32000), float)
    assert fuel.enroute(66159, 448, 32000) == pytest.approx(actual[1])


@pytest.mark.parametrize("symbol", [ca.MX.sym, ca.SX.sym], ids=["MX", "SX"])
def test_physical_derivatives(fuel, symbol):
    reference = build_fuel_model("A320", engine="CFM56-5B4")
    state = symbol("state", 5)
    mass, tas, alt, vs, dt = ca.vertsplit(state)
    flow = fuel.enroute(mass, tas, alt, vs, dT=dt)
    gradient = ca.Function("gradient", [state], [ca.jacobian(flow, state)])
    steps = np.array([1.0, 0.01, 0.5, 0.1, 0.001])
    for point in STATES:
        plus = numpy_flow(reference, point[:, None] + np.diag(steps))
        minus = numpy_flow(reference, point[:, None] - np.diag(steps))
        fd = (plus - minus) / (2 * steps)
        np.testing.assert_allclose(np.asarray(gradient(point)).ravel(), fd, rtol=1e-5)


def test_tropopause_fuel_and_derivatives(fuel):
    if "smooth" not in signature(fuel.fuel.fuel_flow).parameters:
        pytest.skip("Requires the smooth fuel API in AeroX 0.11")
    h = ca.MX.sym("h")
    flow = fuel.enroute(65000, 230 / aero.kts, h / aero.ft, 1 / aero.fpm, dT=5)
    slope = ca.jacobian(flow, h)
    evaluate = ca.Function(
        "profile", [h], [flow, slope, ca.jacobian(slope, h)]
    ).expand()

    for altitude in (10999.0, 11000.0, 11001.0):
        value, gradient, curvature = map(float, evaluate(altitude))
        expected = fuel.fuel.fuel_flow(
            tas=230, h=altitude, mass=65000, vs=1, dT=5, smooth=True
        )
        assert value == pytest.approx(expected, rel=1e-12)
        for offset in (-1e-4, 1e-4):
            _, nearby_gradient, nearby_curvature = evaluate(altitude + offset)
            assert float(nearby_gradient) == pytest.approx(gradient, abs=2e-9)
            assert float(nearby_curvature) == pytest.approx(curvature, abs=2e-9)


def test_calibration_and_options():
    for actype, tsfc, idle_fuel_flow in (
        ("A320", None, None),
        ("A320", 1.8e-5, 0.1),
        ("A388", 1.6e-5, None),
    ):
        fuel = top.AeroXFuelFlow(actype, tsfc=tsfc, idle_fuel_flow=idle_fuel_flow)
        reference = build_fuel_model(actype, tsfc=tsfc, idle_fuel_flow=idle_fuel_flow)
        assert fuel.enroute(66159, 448, 32000) == pytest.approx(
            numpy_flow(reference, STATES[1]), rel=1e-13
        )
    with pytest.raises(ValueError, match="No AeroX fuel calibration for A388"):
        top.AeroXFuelFlow("A388")
    with pytest.raises(ValueError, match="No fuel calibration for A319"):
        top.AeroXFuelFlow("A319", engine="V2524-A5")


@pytest.mark.parametrize(
    "actype, engine, expected_engine, family",
    [
        ("A320", None, "CFM56-5B4", "mixed"),
        ("A319", None, "CFM56-5B7", "cfm56_5b"),
        ("B739", None, "CFM56-7B26", "cfm56_7b"),
        ("A320", "V2527-A5", "V2527-A5", "v2500"),
        ("B772", None, "PW4084", "mixed"),
    ],
)
def test_performance_engine_selection(actype, engine, expected_engine, family):
    optimizer = top.Cruise(
        actype,
        "EHAM",
        "EDDF",
        performance_model="aerox",
        engine=engine,
        use_synonym=True,
        dT=8,
    )
    assert isinstance(optimizer.fuelflow, top.AeroXFuelFlow)
    assert optimizer.fuelflow.fuel.calibration == family
    assert optimizer.engtype == expected_engine
    assert optimizer._numeric_fuelflow is optimizer.fuelflow
    reference = build_thrust_model(actype, engine=expected_engine)
    h = 32000 * aero.ft
    mach = 440 * aero.kts / np.sqrt(aero.gamma * aero.R * (aero.temperature(h) + 8))
    for actual, expected in (
        (optimizer._thrust_climb(440, 32000), reference.max_climb(mach, h, dT=8)),
        (
            optimizer.thrust.cruise(440, 32000, dT=8),
            reference.max_cruise(mach, h, dT=8),
        ),
    ):
        assert float(actual) == pytest.approx(float(expected), rel=1e-12)


@pytest.mark.parametrize(
    "phase, rating",
    [
        ("cruise", "max_cruise"),
        ("descent", "max_cruise"),
        ("cruise_step", "max_climb"),
        ("full", "max_climb"),
    ],
)
def test_available_thrust_matches_phase_rating(phase, rating):
    optimizer = top.Cruise("A320", "EHAM", "EDDF", performance_model="aerox")
    native = build_thrust_model("A320")
    alt_ft, mach = 29667, 0.715
    h = alt_ft * aero.ft
    tas = mach * np.sqrt(aero.gamma * aero.R * aero.temperature(h)) / aero.kts
    assert optimizer._available_thrust(tas, alt_ft, phase) == pytest.approx(
        float(native.thrust(rating, mach, h)), rel=1e-12
    )


@pytest.mark.parametrize(
    "actype, engine",
    [("A320", None), ("A320", "CFM56-5B4"), ("A20N", None), ("B772", None)],
)
def test_numeric_objective_preserves_selected_calibration(actype, engine):
    from opentop._objectives import obj_fuel
    from opentop._performance import build_numeric_fuelflow

    # Both calibrations use the same thrust engine on the A320.
    opt = top.Cruise(
        actype,
        "EHAM",
        "EDDF",
        performance_model="aerox",
        engine=engine,
        use_synonym=True,
    )
    state = np.array([0, 0, 32000 * aero.ft, opt.mass_init, 0])
    control = np.array([0.78, 0, 0])
    actual = obj_fuel(
        state,
        control,
        1,
        fuelflow=opt.fuelflow,
        dT=0,
        actype=actype,
        engtype=opt.engtype,
        use_synonym=True,
        performance_model="aerox",
        symbolic=False,
    )
    expected = build_fuel_model(actype, engine=engine).fuel_flow(
        0.78, state[2], state[3]
    )
    assert actual == pytest.approx(float(expected), rel=1e-12)
    with pytest.raises(ValueError, match="selected AeroX fuel model"):
        build_numeric_fuelflow(
            actype,
            engtype=opt.engtype,
            use_synonym=True,
            performance_model="aerox",
            bada_path=None,
        )


def test_force_constraints_use_aerox_geometry():
    from aerox import load_aircraft
    from aerox.models.drag import build_drag_model

    mass, tas, alt, _, dt = STATES[2]
    optimizer = top.Cruise("A320", "EHAM", "EDDF", dT=dt, performance_model="aerox")
    ac = load_aircraft("A320")
    native = build_drag_model(ac)
    h = alt * aero.ft
    mach = tas * aero.kts / np.sqrt(aero.gamma * aero.R * (aero.temperature(h) + dt))
    # This state is above the ISA tropopause. Recover its pressure independently.
    t_trop = aero.T0 + 11000 * aero.beta
    p_trop = aero.p0 * (t_trop / aero.T0) ** (-aero.g0 / (aero.beta * aero.R))
    pressure = p_trop * np.exp(-aero.g0 * (h - 11000) / (aero.R * t_trop))
    assert ac.wing is not None and ac.wing.area is not None
    qS = 0.5 * aero.gamma * pressure * mach**2 * ac.wing.area
    cl = mass * aero.g0 / qS
    for margin in (1, 0.8):
        expected = qS * native.cd(cl / margin, mach, h=h)
        actual = (
            optimizer.drag.clean(mass, tas, alt, dT=dt)
            if margin == 1
            else optimizer._lift_margin_drag(mass, tas, alt, margin)
        )
        assert actual == pytest.approx(float(expected), rel=1e-12)


def test_custom_calibration_with_aerox_drag():
    # This engine has no A319 fuel calibration. The supplied TSFC is sufficient.
    fuel = top.AeroXFuelFlow("A319", engine="V2524-A5", tsfc=1.6e-5)
    opt = top.Cruise("A319", "EHAM", "EDDF", performance_model="aerox", fuel_model=fuel)
    assert opt.engtype == "V2524-A5"
    assert opt.fuelflow is opt._numeric_fuelflow is fuel
    assert opt.drag.clean(62000, 440, 32000) > 0


@pytest.mark.parametrize(
    "phase", [top.Cruise, top.CompleteFlight, top.Climb, top.Descent]
)
def test_optimization(fuel, phase):
    options = {}
    if phase is top.Cruise:
        optimizer = phase(
            "A320",
            "EHAM",
            "EDDF",
            m0=66159,
            dT=6,
            performance_model="aerox",
            engine="CFM56-5B4",
            h_min=30000 * aero.ft,
            h_max=37000 * aero.ft,
        )
        optimizer.setup(nodes=6, max_iter=800)
        optimizer.fix_cruise_altitude()
        optimizer.fix_mach_number()
    else:
        optimizer = phase(
            "A320",
            "LFPG",
            "EDDM",
            m0=66159,
            performance_model="aerox",
            engine="CFM56-5B4",
        )
        optimizer.setup(nodes=12, max_iter=800)
        if phase in (top.Climb, top.Descent):
            optimizer.cruise.setup(nodes=6, max_iter=800)
            options["remove_cruise"] = False
    result = optimizer.trajectory(objective="fuel", result_object=True, **options)
    assert result.success, result.status
    df = result.df
    assert result.objective == pytest.approx(
        df.mass.iloc[0] - df.mass.iloc[-1], abs=1e-4
    )
    np.testing.assert_allclose(
        df.fuelflow,
        fuel.enroute(df.mass, df.tas, df.altitude, df.vertical_rate, dT=optimizer.dT),
    )
