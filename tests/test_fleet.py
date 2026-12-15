from collections.abc import MutableMapping
from typing import Any, cast

import casadi as ca
import openap
import pytest

import numpy as np
import opentop as top
import pandas as pd

PHYSICAL_DISTANCE_TOLERANCE_M = 0.5


def _small_cruise(
    origin: str | tuple[float, float] = "EHAM",
    destination: str | tuple[float, float] = "EDDF",
    *,
    nodes: int = 8,
) -> top.Cruise:
    optimizer = top.Cruise("A320", origin, destination, 0.85)
    optimizer.setup(nodes=nodes, max_iter=800)
    return optimizer


def test_flight_spec_validates_identity_and_weight():
    optimizer = _small_cruise()

    with pytest.raises(ValueError, match="non-empty"):
        top.FlightSpec("", optimizer)
    with pytest.raises(ValueError, match="weight"):
        top.FlightSpec("AC1", optimizer, weight=0)


def test_flight_spec_keeps_joint_options_separate_and_immutable():
    spec = top.FlightSpec(
        "AC1",
        _small_cruise(),
        options={"route_margin_m": 20_000.0},
        joint_options={"inbound_route_side": "right"},
    )

    assert "inbound_route_side" not in spec.options
    assert spec.joint_options["inbound_route_side"] == "right"
    with pytest.raises(TypeError):
        cast(MutableMapping[str, Any], spec.joint_options)["inbound_route_side"] = (
            "left"
        )


def test_multi_aircraft_uses_default_separation_config():
    multi = top.MultiAircraft([top.FlightSpec("AC1", _small_cruise())])

    assert multi.separation == top.SeparationConfig()


def test_multi_aircraft_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="unique"):
        top.MultiAircraft(
            [
                top.FlightSpec("AC1", _small_cruise()),
                top.FlightSpec("AC1", _small_cruise()),
            ]
        )


def test_multi_aircraft_uses_limited_memory_hessian_by_default():
    multi = top.MultiAircraft([top.FlightSpec("AC1", _small_cruise())])

    assert multi._solver_options()["ipopt.hessian_approximation"] == "limited-memory"


def test_multi_aircraft_respects_explicit_exact_hessian():
    multi = top.MultiAircraft(
        [top.FlightSpec("AC1", _small_cruise())],
        ipopt_kwargs={"hessian_approximation": "exact"},
    )

    assert multi._solver_options()["ipopt.hessian_approximation"] == "exact"


def _straight_initial_guess(optimizer: top.Cruise) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "longitude": np.linspace(optimizer.lon1, optimizer.lon2, 5),
            "latitude": np.linspace(optimizer.lat1, optimizer.lat2, 5),
            "altitude": np.full(5, 35_000.0),
        }
    )


def test_combined_resolution_breaks_symmetry_laterally():
    optimizers = [_small_cruise(), _small_cruise()]
    multi = top.MultiAircraft(
        [
            top.FlightSpec(f"AC{index}", optimizer)
            for index, optimizer in enumerate(optimizers)
        ]
    )
    source = _straight_initial_guess(optimizers[0])

    guesses = multi._symmetry_breaking_guesses(
        {0: source, 1: source}, {(0, 1): {100.0}}
    )

    for guess in guesses.values():
        np.testing.assert_allclose(guess.altitude, source.altitude)
    assert not np.allclose(guesses[0].latitude.iloc[1:-1], source.latitude.iloc[1:-1])
    assert not np.allclose(guesses[1].latitude.iloc[1:-1], source.latitude.iloc[1:-1])


def test_opposite_routes_receive_opposite_global_lateral_bows():
    forward = _small_cruise("EHAM", "EDDF")
    reverse = _small_cruise("EDDF", "EHAM")
    multi = top.MultiAircraft(
        [top.FlightSpec("forward", forward), top.FlightSpec("reverse", reverse)]
    )
    sources = {
        0: _straight_initial_guess(forward),
        1: _straight_initial_guess(reverse),
    }

    guesses = multi._symmetry_breaking_guesses(sources, {(0, 1): {100.0}})

    forward_midpoint = forward.proj(
        guesses[0].longitude.iloc[2], guesses[0].latitude.iloc[2]
    )
    reverse_midpoint = forward.proj(
        guesses[1].longitude.iloc[2], guesses[1].latitude.iloc[2]
    )
    midpoint_distance = np.hypot(
        float(forward_midpoint[0] - reverse_midpoint[0]),
        float(forward_midpoint[1] - reverse_midpoint[1]),
    )
    assert midpoint_distance == pytest.approx(1_000.0, rel=1e-4)


def test_track_fixed_resolution_breaks_symmetry_vertically():
    optimizers = [_small_cruise(), _small_cruise()]
    for optimizer in optimizers:
        optimizer.fix_track_angle()
    multi = top.MultiAircraft(
        [
            top.FlightSpec(f"AC{index}", optimizer)
            for index, optimizer in enumerate(optimizers)
        ]
    )
    source = _straight_initial_guess(optimizers[0])

    guesses = multi._symmetry_breaking_guesses(
        {0: source, 1: source}, {(0, 1): {100.0}}
    )

    for guess in guesses.values():
        np.testing.assert_allclose(guess.longitude, source.longitude)
        np.testing.assert_allclose(guess.latitude, source.latitude)
        np.testing.assert_allclose(
            guess.altitude.iloc[[0, -1]], source.altitude.iloc[[0, -1]]
        )
    assert not np.allclose(guesses[0].altitude.iloc[1:-1], source.altitude.iloc[1:-1])
    assert not np.allclose(guesses[1].altitude.iloc[1:-1], source.altitude.iloc[1:-1])


def test_common_altitude_requires_fixed_cruise_altitude():
    with pytest.raises(ValueError, match="fix_cruise_altitude"):
        top.MultiAircraft(
            [top.FlightSpec("AC1", _small_cruise())],
            common_altitude=True,
        )


def test_arrival_gap_requires_descent_optimizers():
    with pytest.raises(ValueError, match="Descent"):
        top.MultiAircraft(
            [top.FlightSpec("AC1", _small_cruise())],
            minimum_arrival_gap_s=120.0,
        )


def test_arrival_gap_must_be_positive():
    optimizer = top.Descent("A320", "EHAM", "EDDF", 0.85)
    with pytest.raises(ValueError, match="finite and positive"):
        top.MultiAircraft([top.FlightSpec("AC1", optimizer)], minimum_arrival_gap_s=0.0)


def test_crossing_aircraft_can_avoid_conflict_at_one_common_altitude():
    center_lat, center_lon = 51.0, 7.0
    half_route_m = 150_000.0
    flights = []
    for index, bearing in enumerate((0.0, 90.0)):
        origin = openap.aero.latlon(center_lat, center_lon, half_route_m, bearing)
        destination = openap.aero.latlon(
            center_lat, center_lon, half_route_m, bearing + 180.0
        )
        optimizer = _small_cruise(
            (float(origin[0]), float(origin[1])),
            (float(destination[0]), float(destination[1])),
        )
        optimizer.fix_cruise_altitude()
        flights.append(top.FlightSpec(f"AC{index + 1}", optimizer))

    result = top.MultiAircraft(
        flights, common_altitude=True, max_iter=2_000
    ).trajectory()

    assert result.success
    first = result.trajectories["AC1"]
    second = result.trajectories["AC2"]
    np.testing.assert_allclose(first.altitude, first.altitude.iloc[0], atol=1e-6)
    np.testing.assert_allclose(second.altitude, second.altitude.iloc[0], atol=1e-6)
    assert first.altitude.iloc[0] == pytest.approx(second.altitude.iloc[0], abs=1e-6)
    assert result.pair_reports[0].vertical_m == pytest.approx(
        0.0, abs=PHYSICAL_DISTANCE_TOLERANCE_M
    )


def _changing_windfield():
    return pd.DataFrame(
        [
            (lon, lat, h, t, 3.0 + 0.001 * t, -1.0)
            for lon in (3.0, 4.5, 6.0)
            for lat in (51.0, 52.5, 54.0)
            for h in (0.0, 3500.0, 7000.0)
            for t in (0.0, 1000.0, 2500.0)
        ],
        columns=pd.Index(["longitude", "latitude", "h", "ts", "u", "v"]),
    )


@pytest.mark.parametrize(("origin", "weather_second"), [(None, 90), (50, 340)])
def test_fleet_wind_clock_orientation_and_cleanup(origin, weather_second):
    from opentop.fleet import _fleet_projection

    optimizer = _small_cruise((52.0, 4.0), (53.0, 5.0))
    optimizer.enable_wind(_changing_windfield())
    original = optimizer.wind
    flight = top.FlightSpec("AC", optimizer, start_time=300, wind_time_origin_s=origin)
    with pytest.raises(RuntimeError, match="solve failed"):
        with _fleet_projection((flight,), (52.0, 12.0)):
            x, y = optimizer.proj(4.5, 52.5)
            xn, yn = optimizer.proj(4.5, 52.501)
            north = np.array([xn - x, yn - y])
            north /= np.linalg.norm(north)
            east = np.array([north[1], -north[0]])
            wind = optimizer.wind
            assert wind is not None
            u = wind.calc_u(x, y, 3500, 90)
            v = wind.calc_v(x, y, 3500, 90)
            assert isinstance(u, float) and isinstance(v, float)
            np.testing.assert_allclose(
                [u, v], (3 + 0.001 * weather_second) * east - north, atol=1e-4
            )
            t = ca.MX.sym("t")
            symbolic_u = wind.calc_u(x, y, 3500, t)
            assert isinstance(symbolic_u, ca.MX)
            wind_at = ca.Function("wind_at", [t], [symbolic_u])
            assert float(wind_at(90)) == pytest.approx(u)
            raise RuntimeError("solve failed")
    assert optimizer.wind is original
    assert optimizer._projection_center is None


@pytest.mark.parametrize(
    ("variable_second", "expected_tau"), [(True, 0.375), (False, 0.25)]
)
def test_encounter_uses_the_bounded_joint_mesh(variable_second, expected_tau):
    first, second = _small_cruise(nodes=4), _small_cruise(nodes=4)
    bounds = {"dt_min": 40.0, "dt_max": 80.0}
    multi = top.MultiAircraft(
        [
            top.FlightSpec(
                "AC1", first, joint_options={**bounds, "variable_timestep": True}
            ),
            top.FlightSpec(
                "AC2",
                second,
                start_time=20.0,
                joint_options={**bounds, "variable_timestep": variable_second},
            ),
        ]
    )
    refs = {
        0: _straight_initial_guess(first).assign(ts=[0.0, 20.0, 90.0, 150.0, 240.0]),
        1: _straight_initial_guess(second).assign(ts=[0.0, 100.0, 140.0, 170.0, 240.0]),
    }
    # Absolute second 155 is second 135 for AC2. Its bounded variable mesh
    # brackets that time at [120,160], and its uniform mesh at [120,180].
    opti, _, _, _, count = multi._build_problem(refs, {(0, 1): {155.0}}, (52.0, 5.0), 0)
    assert count == 1
    assert opti.debug.value(opti.g[-2], opti.initial()) == pytest.approx(expected_tau)


def test_separation_verifier_interpolates_on_solved_node_times():
    from opentop._separation import collocation_roots

    times = np.array([0.0, 12.0, 81.0, 100.0])
    states = np.zeros((5, len(times)))
    states[0] = 2 * times
    states[4] = times
    roots = collocation_roots(3)[1:, None]
    collocation = [
        (1 - roots) * left + roots * right
        for left, right in zip(states.T[:-1], states.T[1:])
    ]
    multi = top.MultiAircraft([top.FlightSpec("AC", _small_cruise())])
    for t in (0.0, 12.0, 52.0, 81.0, 92.0, 100.0):
        x = multi._state_at({"X": states, "Xc": collocation}, t)
        np.testing.assert_allclose(x[[0, 4]], [2 * t, t], atol=1e-12)


@pytest.mark.parametrize("wind_and_variable_steps", [False, True])
def test_two_descent_arrivals_are_sequenced_and_separated(wind_and_variable_steps):
    runway = (52.360258, 4.711725)
    approach_waypoints: tuple[tuple[float, float], ...] = tuple(
        (float(point[0]), float(point[1]))
        for point in (
            openap.aero.latlon(*runway, distance_m, 0.0)
            for distance_m in (40_000.0, 20_000.0)
        )
    )
    flights = []
    for index, (distance_km, bearing, start_time) in enumerate(
        ((130.0, 340.0, 0.0), (125.0, 20.0, 30.0))
    ):
        origin = openap.aero.latlon(runway[0], runway[1], distance_km * 1000.0, bearing)
        optimizer = top.Descent(
            "A320",
            (float(origin[0]), float(origin[1])),
            runway,
            0.82,
        )
        optimizer.setup(nodes=10, max_iter=3_000)
        if wind_and_variable_steps:
            optimizer.enable_wind(_changing_windfield())
        descent_entry = pd.DataFrame(
            {
                "mass": [optimizer.mass_init],
                "mach": [0.75],
                "h": [20_000.0 * openap.aero.ft],
            }
        )
        flights.append(
            top.FlightSpec(
                f"AC{index + 1}",
                optimizer,
                start_time=start_time,
                objective="ci:30",
                wind_time_origin_s=0.0,
                options={
                    "df_cruise": descent_entry,
                    "alt_start": 20_000.0,
                    "remove_cruise": False,
                    "route_margin_m": 50_000.0,
                    "max_duration_s": 2_400.0,
                    "waypoints": approach_waypoints,
                    "waypoint_node_indices": [6, 8],
                    "waypoint_tolerance_m": 500.0,
                    "route_heading_tolerance_deg": 15.0,
                    "variable_timestep": wind_and_variable_steps,
                    "dt_min": 30.0,
                    "dt_max": 240.0,
                },
            )
        )

    gap_s = 180.0
    result = top.MultiAircraft(
        flights,
        minimum_arrival_gap_s=gap_s,
        max_iter=3_000,
        ipopt_kwargs={"hessian_approximation": "exact"},
    ).trajectory()

    assert result.success
    first, second = result.trajectories.values()
    assert first.ts.iloc[-1] <= 2_400.0 + 1e-3
    assert second.ts.iloc[-1] <= 2_400.0 + 1e-3
    assert second.absolute_ts.iloc[-1] - first.absolute_ts.iloc[-1] >= (gap_s - 1e-3)
    if wind_and_variable_steps:
        assert result.separation_constraints > 0
        for trajectory in (first, second):
            assert np.ptp(np.diff(trajectory.ts)) > 1
            np.testing.assert_allclose(
                np.hypot(trajectory.wu, trajectory.wv),
                np.hypot(3 + 0.001 * trajectory.absolute_ts, -1),
                atol=0.01,
            )
    for trajectory in (first, second):
        for node_index, waypoint in zip((6, 8), approach_waypoints):
            assert (
                openap.aero.distance(
                    trajectory.latitude.iloc[node_index],
                    trajectory.longitude.iloc[node_index],
                    waypoint[0],
                    waypoint[1],
                )
                <= 500.0 + PHYSICAL_DISTANCE_TOLERANCE_M
            )
    assert result.pair_reports[0].minimum_metric >= (
        result.pair_reports[0].required_metric
        - top.SeparationConfig().verification_tolerance
    )


def test_single_aircraft_shared_opti_matches_direct_cruise():
    direct = _small_cruise()
    direct_df = cast(pd.DataFrame, direct.trajectory(objective="fuel"))
    assert isinstance(direct_df, pd.DataFrame)
    direct_objective = direct.objective_value

    child = _small_cruise()
    original_center = child._projection_center
    result = top.MultiAircraft(
        [top.FlightSpec("AC1", child, start_time=120.0)], max_iter=800
    ).trajectory()
    fleet_df = result.trajectories["AC1"]

    assert result.success
    assert result.separation_constraints == 0
    assert result.aircraft_objectives["AC1"] == pytest.approx(
        direct_objective, rel=2e-4
    )
    assert fleet_df.mass.iloc[-1] == pytest.approx(direct_df.mass.iloc[-1], rel=2e-4)
    np.testing.assert_allclose(fleet_df.absolute_ts, fleet_df.ts + 120.0)
    assert child._projection_center == original_center


def test_two_far_apart_aircraft_need_no_separation_constraints():
    flights = [
        top.FlightSpec("north", _small_cruise("EHAM", "EDDF")),
        top.FlightSpec("south", _small_cruise("LEMD", "LEBL")),
    ]

    result = top.MultiAircraft(flights, max_iter=800).trajectory()

    assert result.success
    assert result.separation_constraints == 0
    assert len(result.pair_reports) == 1
    assert result.pair_reports[0].margin > 0


def test_crossing_aircraft_satisfy_high_order_separation():
    center_lat, center_lon = 51.0, 7.0
    half_route_m = 150_000.0
    flights = []
    for index, bearing in enumerate((45.0, 135.0)):
        origin = openap.aero.latlon(
            center_lat, center_lon, half_route_m, (bearing + 180.0) % 360.0
        )
        destination = openap.aero.latlon(center_lat, center_lon, half_route_m, bearing)
        optimizer = _small_cruise(
            (float(origin[0]), float(origin[1])),
            (float(destination[0]), float(destination[1])),
            nodes=12,
        )
        flights.append(top.FlightSpec(f"AC{index}", optimizer))

    config = top.SeparationConfig(max_refinements=2)
    result = top.MultiAircraft(flights, separation=config, max_iter=1200).trajectory()

    assert result.solver_success
    assert result.separation_success
    assert result.success
    assert result.separation_constraints > 0
    assert result.pair_reports[0].minimum_metric >= (
        config.minimum_metric - config.verification_tolerance
    )
