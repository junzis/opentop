"""Tests for optional BADA performance model integration."""

import os
from typing import cast

import casadi as ca
import pytest
from openap.aero import fpm, ft

import numpy as np
import opentop as top
import pandas as pd
from opentop._performance import build_numeric_fuelflow, build_performance_models

BADA3_PATH = os.environ.get("OPENTOP_BADA3_PATH", "/home/junzi/arc/data/bada_312")
BADA4_PATH = os.environ.get(
    "OPENTOP_BADA4_PATH", "/home/junzi/arc/data/bada_4.2/tables"
)


requires_bada3 = pytest.mark.skipif(
    not os.path.exists(BADA3_PATH), reason="BADA3 data unavailable"
)
requires_bada4 = pytest.mark.skipif(
    not os.path.exists(BADA4_PATH), reason="BADA4 data unavailable"
)


@requires_bada4
def test_step_climb_bada4_keeps_sampled_fuel_domain():
    optimizer = top.Cruise(
        "A320-214",
        "EHAM",
        "EDDF",
        60_000,
        performance_model="bada4",
        bada_path=BADA4_PATH,
    )
    optimizer.setup(nodes=12, max_iter=1000)
    frame = cast(pd.DataFrame, optimizer.trajectory(step_climb=True, h_max=35_000 * ft))
    assert optimizer.success, optimizer.stats
    assert frame.fuel_cost.sum() > 0
    assert frame.altitude.max() <= 35_000 + 1
    assert optimizer.step_climb_diagnostics is not None
    assert optimizer.step_climb_diagnostics["path_audit"]["success"]
    assert optimizer.step_climb_diagnostics["climb_seconds"] == 0


def test_build_native_performance_models():
    bundle = build_performance_models(
        "A320",
        engine=None,
        use_synonym=False,
        performance_model="openap",
        bada_path=None,
    )

    assert bundle.name == "openap"
    assert bundle.aircraft["aircraft"].startswith("Airbus A320")
    assert hasattr(bundle.fuelflow, "enroute")


@requires_bada3
def test_build_bada3_performance_models():
    bundle = build_performance_models(
        "A320",
        engine=None,
        use_synonym=False,
        performance_model="bada3",
        bada_path=BADA3_PATH,
    )

    assert bundle.name == "bada3"
    assert hasattr(bundle.thrust, "climb")
    assert hasattr(bundle.drag, "clean_drag_polar_params")
    assert hasattr(bundle.fuelflow, "enroute")


@requires_bada4
def test_build_bada4_performance_models():
    bundle = build_performance_models(
        "A320-214",
        engine=None,
        use_synonym=False,
        performance_model="bada4",
        bada_path=BADA4_PATH,
    )

    assert bundle.name == "bada4"
    assert hasattr(bundle.thrust, "takeoff")
    assert hasattr(bundle.drag, "clean_drag_polar_params")
    assert hasattr(bundle.fuelflow, "enroute")


@requires_bada4
def test_bada4_domain_guard_constrains_positive_fuel_flow():
    opt = top.Cruise(
        "A320-214",
        "EHAM",
        "EDDF",
        0.85,
        performance_model="bada4",
        bada_path=BADA4_PATH,
    )
    opt._opti = ca.Opti()
    opt._constrain_performance_model_domain(opt._opti.variable(5))

    assert opt._opti.g.shape == (1, 1)


@requires_bada4
def test_bada4_complete_flight_uses_clean_mach_domain():
    opt = top.CompleteFlight(
        "A320-214",
        (0.0, 0.0),
        (0.0, 1.0),
        0.85,
        performance_model="bada4",
        bada_path=BADA4_PATH,
    )
    opt.init_conditions()

    assert opt.u_0_lb[0] == 0.3
    assert opt.u_f_lb[0] == 0.3
    assert opt.u_lb[0] == 0.3


@requires_bada4
def test_bada4_complete_flight_uses_common_cruise_vertical_rate_domain():
    bada4_opt = top.CompleteFlight(
        "A320-214",
        (0.0, 0.0),
        (0.0, 1.0),
        0.85,
        performance_model="bada4",
        bada_path=BADA4_PATH,
    )
    openap_opt = top.CompleteFlight("A320", (0.0, 0.0), (0.0, 1.0), 0.85)

    assert bada4_opt._cruise_vertical_rate_limit() == pytest.approx(500 * fpm)
    assert openap_opt._cruise_vertical_rate_limit() == pytest.approx(500 * fpm)


@requires_bada4
def test_bada4_complete_flight_allows_climb_above_100_fpm_in_cruise():
    class CruiseClimbProbe(top.CompleteFlight):
        def _solve(self, X, U, **kwargs):
            toc, tod = self._phase_node_indices()
            self._opti.subject_to(U[(toc + tod) // 2][1] == 300 * fpm)
            return super()._solve(X, U, **kwargs)

    opt = CruiseClimbProbe(
        "A320-214",
        "EBBR",
        "EDDK",
        m0=60000,
        performance_model="bada4",
        bada_path=BADA4_PATH,
    )
    opt.setup(nodes=20, ipopt_kwargs={"max_cpu_time": 60})
    result = opt.trajectory(h_max=12500 * ft, result_object=True)
    assert result.success, result.status
    toc, tod = opt._phase_node_indices()
    rates = result.df.vertical_rate.to_numpy()
    assert rates[(toc + tod) // 2] == pytest.approx(300, abs=0.01)
    assert rates[: toc + 1].min() >= -0.01
    assert rates[tod:].max() <= 0.01
    assert result.df.altitude.iloc[[0, -1]].to_numpy() == pytest.approx(100, abs=0.01)


@requires_bada4
def test_bada4_complete_flight_uses_procedural_cruise_speed_domain():
    bada4_opt = top.CompleteFlight(
        "A320-214",
        (0.0, 0.0),
        (0.0, 1.0),
        0.85,
        performance_model="bada4",
        bada_path=BADA4_PATH,
    )
    openap_opt = top.CompleteFlight("A320", (0.0, 0.0), (0.0, 1.0), 0.85)

    assert bada4_opt._cruise_mach_min() == 0.72
    assert bada4_opt._mach_change_limit() == 0.08
    assert openap_opt._cruise_mach_min() is None
    assert openap_opt._mach_change_limit() == 0.2


def test_openap_domain_guard_does_not_add_constraints():
    opt = top.Cruise("A320", "EHAM", "EDDF", 0.85)
    opt._opti = ca.Opti()
    opt._constrain_performance_model_domain(opt._opti.variable(5))

    assert opt._opti.g.shape == (0, 1)


def test_bada_model_requires_bada_path():
    with pytest.raises(ValueError, match="bada_path"):
        build_performance_models(
            "A320",
            engine=None,
            use_synonym=False,
            performance_model="bada3",
            bada_path=None,
        )


@pytest.mark.parametrize(
    "phase_cls", [top.Cruise, top.CompleteFlight, top.Climb, top.Descent]
)
@requires_bada3
def test_phase_constructors_accept_bada3_model(phase_cls):
    opt = phase_cls(
        "A320",
        "EHAM",
        "EDDF",
        0.85,
        performance_model="bada3",
        bada_path=BADA3_PATH,
    )

    assert opt.performance_model == "bada3"
    if hasattr(opt, "cruise"):
        assert opt.cruise.performance_model == "bada3"


@pytest.mark.parametrize(
    ("actype", "performance_model", "bada_path"),
    [
        pytest.param("A320", "bada3", BADA3_PATH, marks=requires_bada3),
        pytest.param("A320-214", "bada4", BADA4_PATH, marks=requires_bada4),
    ],
)
def test_cruise_fuel_optimization_with_bada_model(actype, performance_model, bada_path):
    opt = top.Cruise(
        actype,
        "EHAM",
        "EDDF",
        0.85,
        performance_model=performance_model,
        bada_path=bada_path,
        h_min=25000 * ft,
        h_max=39000 * ft,
    )
    opt.nodes = 8
    opt.polydeg = 3

    df = opt.trajectory(objective="fuel", return_failed=True)
    assert opt.success, opt.stats
    assert df is not None
    df = cast(pd.DataFrame, df)

    expected_fuelflow = build_numeric_fuelflow(
        actype,
        engtype=opt.engtype,
        use_synonym=opt.use_synonym,
        performance_model=performance_model,
        bada_path=bada_path,
    ).enroute(
        mass=df.mass,
        tas=df.tas,
        alt=df.altitude,
        vs=df.vertical_rate,
        dT=opt.dT,
    )

    assert len(df) == opt.nodes + 1
    assert df.mass.iloc[-1] < df.mass.iloc[0]
    assert df.fuel_cost.dropna().sum() > 0
    assert df.fuelflow.dropna().gt(0).all()
    assert df.fuelflow.to_numpy().reshape(-1) == pytest.approx(
        np.asarray(expected_fuelflow).reshape(-1)
    )


@pytest.mark.parametrize("phase", [top.CompleteFlight, top.Cruise])
@pytest.mark.parametrize(
    "model, actype, data_path",
    [
        pytest.param("bada3", "A320", BADA3_PATH, marks=requires_bada3),
        pytest.param("bada4", "A320-214", BADA4_PATH, marks=requires_bada4),
    ],
)
def test_bada_city_pair_altitude_ceiling(phase, model, actype, data_path):
    opt = phase(
        actype, "EBBR", "EDDK", m0=60000, performance_model=model, bada_path=data_path
    )
    opt.setup(nodes=20, ipopt_kwargs={"max_cpu_time": 45})
    result = opt.trajectory(h_max=12500 * ft, result_object=True)
    assert result.success, result.status
    assert result.df.altitude.max() <= 12500.1
