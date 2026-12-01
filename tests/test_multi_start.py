"""Tests for the multi-start trajectory wrapper and its helpers."""

import math
from types import SimpleNamespace

import pytest

import numpy as np
import opentop as top
import pandas as pd
from opentop._multi_start import _perturb_guess, run_multi_start


def _make_canonical_df(
    n=10, origin=(52.362, 13.501), dest=(40.472, -3.563), cruise_alt_ft=35000
):
    """Build a synthetic canonical trajectory DataFrame (great-circle,
    constant cruise altitude) for testing _perturb_guess in isolation."""
    lats = np.linspace(origin[0], dest[0], n)
    lons = np.linspace(origin[1], dest[1], n)
    alts = np.full(n, cruise_alt_ft, dtype=float)
    mass = np.linspace(67000, 62000, n)
    ts = np.linspace(0, 8000, n)
    return pd.DataFrame(
        {
            "latitude": lats,
            "longitude": lons,
            "altitude": alts,
            "mass": mass,
            "ts": ts,
        }
    )


@pytest.fixture(scope="module")
def proj():
    """A real projection from a Cruise optimizer — multi_start perturbation
    will use the same one in production."""
    opt = top.Cruise(
        "A320",
        (52.362, 13.501),
        (40.472, -3.563),
        m0=0.85,
    )
    return opt.proj


class TestPerturbGuessAltitude:
    def test_altitude_only_shifts_altitude_column(self, proj):
        df = _make_canonical_df()
        perturbed = _perturb_guess(df, lateral_km=0.0, altitude_ft=1500.0, proj=proj)
        np.testing.assert_allclose(
            perturbed["altitude"].to_numpy(dtype=float),
            df["altitude"].to_numpy(dtype=float) + 1500.0,
        )

    def test_altitude_zero_leaves_altitude_unchanged(self, proj):
        df = _make_canonical_df()
        perturbed = _perturb_guess(df, lateral_km=0.0, altitude_ft=0.0, proj=proj)
        np.testing.assert_array_equal(
            perturbed["altitude"].values, df["altitude"].values
        )

    def test_altitude_negative_shifts_down(self, proj):
        df = _make_canonical_df()
        perturbed = _perturb_guess(df, lateral_km=0.0, altitude_ft=-2000.0, proj=proj)
        np.testing.assert_allclose(
            perturbed["altitude"].to_numpy(dtype=float),
            df["altitude"].to_numpy(dtype=float) - 2000.0,
        )

    def test_perturb_does_not_mutate_input(self, proj):
        df = _make_canonical_df()
        df_copy = df.copy()
        _ = _perturb_guess(df, lateral_km=50.0, altitude_ft=1000.0, proj=proj)
        pd.testing.assert_frame_equal(df, df_copy)

    def test_perturb_preserves_other_columns(self, proj):
        df = _make_canonical_df()
        perturbed = _perturb_guess(df, lateral_km=0.0, altitude_ft=1000.0, proj=proj)
        for col in ("mass", "ts", "latitude", "longitude"):
            np.testing.assert_array_equal(perturbed[col].values, df[col].values)


class TestPerturbGuessLateral:
    def test_endpoints_unchanged_for_any_lateral(self, proj):
        df = _make_canonical_df()
        for lat_km in (-150.0, -50.0, 0.0, 50.0, 150.0):
            perturbed = _perturb_guess(
                df, lateral_km=lat_km, altitude_ft=0.0, proj=proj
            )
            assert abs(perturbed["latitude"].iloc[0] - df["latitude"].iloc[0]) < 1e-6
            assert abs(perturbed["longitude"].iloc[0] - df["longitude"].iloc[0]) < 1e-6
            assert abs(perturbed["latitude"].iloc[-1] - df["latitude"].iloc[-1]) < 1e-6
            assert (
                abs(perturbed["longitude"].iloc[-1] - df["longitude"].iloc[-1]) < 1e-6
            )

    def test_lateral_zero_leaves_path_unchanged(self, proj):
        df = _make_canonical_df()
        perturbed = _perturb_guess(df, lateral_km=0.0, altitude_ft=0.0, proj=proj)
        np.testing.assert_allclose(
            perturbed["latitude"].to_numpy(dtype=float),
            df["latitude"].to_numpy(dtype=float),
            atol=1e-9,
        )
        np.testing.assert_allclose(
            perturbed["longitude"].to_numpy(dtype=float),
            df["longitude"].to_numpy(dtype=float),
            atol=1e-9,
        )

    def test_lateral_sign_flips_direction(self, proj):
        df = _make_canonical_df()
        pos = _perturb_guess(df, lateral_km=100.0, altitude_ft=0.0, proj=proj)
        neg = _perturb_guess(df, lateral_km=-100.0, altitude_ft=0.0, proj=proj)
        mid = len(df) // 2
        canonical_mid_lat = df["latitude"].iloc[mid]
        pos_mid_lat = pos["latitude"].iloc[mid]
        neg_mid_lat = neg["latitude"].iloc[mid]
        assert (pos_mid_lat - canonical_mid_lat) * (neg_mid_lat - canonical_mid_lat) < 0

    def test_lateral_peak_near_midpoint(self, proj):
        """The deflection should be largest at the midpoint (sin(pi/2) = 1)."""
        df = _make_canonical_df(n=21)  # odd n → exact midpoint
        perturbed = _perturb_guess(df, lateral_km=100.0, altitude_ft=0.0, proj=proj)
        xp, yp = proj(df["longitude"].values, df["latitude"].values)
        xp_p, yp_p = proj(perturbed["longitude"].values, perturbed["latitude"].values)
        deflection = np.hypot(xp_p - xp, yp_p - yp)
        mid = len(df) // 2
        assert deflection[mid] > deflection[0] + 1e3
        assert deflection[mid] > deflection[-1] + 1e3
        assert deflection[0] < 1.0
        assert deflection[-1] < 1.0
        np.testing.assert_allclose(deflection[mid], 100_000.0, rtol=0.01)

    def test_lateral_deterministic(self, proj):
        df = _make_canonical_df()
        a = _perturb_guess(df, lateral_km=75.0, altitude_ft=0.0, proj=proj)
        b = _perturb_guess(df, lateral_km=75.0, altitude_ft=0.0, proj=proj)
        pd.testing.assert_frame_equal(a, b)


@pytest.fixture
def fake_optimizer(proj):
    """Deterministic solver substitute for orchestration and seed tests."""
    opt = SimpleNamespace(
        proj=proj,
        objective_value=5000.0,
        grid_cost_value=None,
        calls=[],
        solved=_make_canonical_df(),
        _last_solution=SimpleNamespace(
            stats=lambda: {
                "success": True,
                "return_status": "Solve_Succeeded",
                "iter_count": 7,
            }
        ),
    )

    def trajectory(**kwargs):
        assert "result_object" not in kwargs
        opt.calls.append(kwargs)
        return opt.solved

    opt.trajectory = trajectory
    opt.multi_start_trajectory = lambda **kwargs: run_multi_start(opt, **kwargs)
    return opt


class TestMultiStartGuards:
    def test_n_starts_zero_raises(self, fake_optimizer):
        with pytest.raises(ValueError, match="n_starts"):
            fake_optimizer.multi_start_trajectory(objective="fuel", n_starts=0)

    def test_n_starts_negative_raises(self, fake_optimizer):
        with pytest.raises(ValueError, match="n_starts"):
            fake_optimizer.multi_start_trajectory(objective="fuel", n_starts=-3)


class TestMultiStartSingle:
    def test_n_starts_one_returns_tuple(self, fake_optimizer):
        trajectory, candidates = fake_optimizer.multi_start_trajectory(
            objective="fuel", n_starts=1
        )
        assert isinstance(trajectory, pd.DataFrame)
        assert isinstance(candidates, list)
        assert len(candidates) == 1

    def test_candidate_zero_has_expected_fields(self, fake_optimizer):
        trajectory, candidates = fake_optimizer.multi_start_trajectory(
            objective="fuel", n_starts=1
        )
        c = candidates[0]
        for field in (
            "start_index",
            "objective",
            "fuel",
            "grid_cost",
            "success",
            "return_status",
            "iters",
            "perturbation",
            "wall_time_s",
            "trajectory",
        ):
            assert field in c, f"missing field: {field}"
        assert c["start_index"] == 0
        assert c["perturbation"] == {"lateral_km": 0.0, "altitude_ft": 0.0}
        assert isinstance(c["trajectory"], pd.DataFrame)
        assert isinstance(c["return_status"], str)
        # The returned `trajectory` must be the same object stored in the
        # winning candidate's trajectory field.
        assert trajectory is c["trajectory"]
        assert trajectory is fake_optimizer.solved
        assert fake_optimizer.calls == [{"objective": "fuel", "return_failed": True}]

    def test_n_starts_one_forwards_initial_guess_to_trajectory(self, fake_optimizer):
        guess = _make_canonical_df()
        fake_optimizer.multi_start_trajectory(n_starts=1, initial_guess=guess)
        assert fake_optimizer.calls[0]["initial_guess"] is guess


class TestMultiStartLoop:
    def test_n_starts_two_produces_two_candidates(self, fake_optimizer):
        _, candidates = fake_optimizer.multi_start_trajectory(
            objective="fuel", n_starts=2, seed=0
        )
        assert len(candidates) == len(fake_optimizer.calls) == 2
        # Start indices should be consecutive 0, 1 after sort (ranking is by
        # success/objective, not by start index). But every candidate must
        # exist with its start_index intact.
        indices = sorted(c["start_index"] for c in candidates)
        assert indices == [0, 1]

    def test_perturbation_drawn_within_jitter_range(self, fake_optimizer):
        _, candidates = fake_optimizer.multi_start_trajectory(
            objective="fuel",
            n_starts=4,
            lateral_jitter_km=50.0,
            altitude_jitter_ft=1500.0,
            seed=0,
        )
        # Start 0 perturbation must be zero.
        start0 = next(c for c in candidates if c["start_index"] == 0)
        assert start0["perturbation"]["lateral_km"] == 0.0
        assert start0["perturbation"]["altitude_ft"] == 0.0
        # Starts 1..N-1 must be within +/- the jitter bounds.
        for c in candidates:
            if c["start_index"] == 0:
                continue
            assert abs(c["perturbation"]["lateral_km"]) <= 50.0
            assert abs(c["perturbation"]["altitude_ft"]) <= 1500.0

    def test_seed_is_reproducible(self, fake_optimizer):
        _, cand_a = fake_optimizer.multi_start_trajectory(
            objective="fuel", n_starts=3, seed=42
        )
        _, cand_b = fake_optimizer.multi_start_trajectory(
            objective="fuel", n_starts=3, seed=42
        )
        pert_a = {c["start_index"]: c["perturbation"] for c in cand_a}
        pert_b = {c["start_index"]: c["perturbation"] for c in cand_b}
        assert pert_a == pert_b

    def test_different_seeds_produce_different_perturbations(self, fake_optimizer):
        _, cand_a = fake_optimizer.multi_start_trajectory(
            objective="fuel", n_starts=3, seed=1
        )
        _, cand_b = fake_optimizer.multi_start_trajectory(
            objective="fuel", n_starts=3, seed=2
        )
        pert_a = {c["start_index"]: c["perturbation"] for c in cand_a}
        pert_b = {c["start_index"]: c["perturbation"] for c in cand_b}
        assert any(pert_a[i] != pert_b[i] for i in (1, 2))

    def test_zero_jitter_makes_all_perturbations_zero(self, fake_optimizer):
        _, candidates = fake_optimizer.multi_start_trajectory(
            objective="fuel",
            n_starts=3,
            lateral_jitter_km=0.0,
            altitude_jitter_ft=0.0,
            seed=0,
        )
        for c in candidates:
            assert c["perturbation"]["lateral_km"] == 0.0
            assert c["perturbation"]["altitude_ft"] == 0.0

    def test_winner_is_first_in_list(self, fake_optimizer):
        trajectory, candidates = fake_optimizer.multi_start_trajectory(
            objective="fuel", n_starts=3, seed=0
        )
        assert trajectory is candidates[0]["trajectory"]

    def test_ranking_feasibility_first_then_objective(self):
        """Synthetic records to test the sort order independently of the solver."""
        from opentop._multi_start import _rank_candidates

        records = [
            {
                "start_index": 0,
                "success": False,
                "objective": 100.0,
                "trajectory": "df_a",
            },
            {
                "start_index": 1,
                "success": True,
                "objective": 200.0,
                "trajectory": "df_b",
            },
            {
                "start_index": 2,
                "success": False,
                "objective": 50.0,
                "trajectory": "df_c",
            },
            {
                "start_index": 3,
                "success": True,
                "objective": 150.0,
                "trajectory": "df_d",
            },
        ]
        ranked = _rank_candidates(records)
        indices = [c["start_index"] for c in ranked]
        # Expect: feasible runs first (in objective order: 150, 200),
        # then stalled (in objective order: 50, 100).
        assert indices == [3, 1, 2, 0]


class TestMultiStartWithInterpolant:
    def test_grid_cost_populated_when_interpolant_given(self):
        """With an interpolant passed, every candidate's grid_cost field is
        a float (not NaN), and the returned trajectory has a grid_cost
        column."""
        opt = top.Cruise(
            "A320",
            (52.362, 13.501),
            (52.560, 13.287),
            m0=0.85,
        )
        opt.setup(max_iter=500)

        # Build a trivial 3D interpolant (all zeros) to exercise the
        # interpolant code path without affecting the optimum.
        lons = np.linspace(10, 18, 5)
        lats = np.linspace(50, 56, 5)
        heights = np.linspace(5000, 12000, 4)
        lon_g, lat_g, h_g = np.meshgrid(lons, lats, heights, indexing="ij")
        df_cost = pd.DataFrame(
            {
                "longitude": lon_g.ravel(),
                "latitude": lat_g.ravel(),
                "height": h_g.ravel(),
                "cost": np.zeros(lon_g.size),
            }
        )
        interp = top.tools.interpolant_from_dataframe(df_cost, shape="linear")

        trajectory, candidates = opt.multi_start_trajectory(
            objective="fuel",
            interpolant=interp,
            n_starts=2,
            seed=0,
        )
        assert trajectory is not None
        assert "grid_cost" in trajectory.columns
        for c in candidates:
            assert c["success"], c["return_status"]
            assert isinstance(c["grid_cost"], float)
            assert not math.isnan(c["grid_cost"])  # populated, not NaN
            assert c["grid_cost_exact"] == pytest.approx(0.0, abs=1e-12)
        assert opt.grid_cost_value == pytest.approx(0.0, abs=1e-12)

    def test_grid_cost_nan_when_no_interpolant(self, fake_optimizer):
        """Without an interpolant, grid_cost in each candidate is NaN
        (consistent with the DataFrame's grid_cost column, which is all-NaN
        without an interpolant)."""
        _, candidates = fake_optimizer.multi_start_trajectory(
            objective="fuel", n_starts=2, seed=0
        )
        for c in candidates:
            assert isinstance(c["grid_cost"], float)
            assert math.isnan(c["grid_cost"])


class TestMultiStartResultObject:
    def test_multi_start_with_result_object_kwarg_does_not_crash(self, fake_optimizer):
        """result_object=True must be silently dropped; multi-start always returns
        DataFrames."""
        trajectory, candidates = fake_optimizer.multi_start_trajectory(
            objective="fuel", n_starts=1, result_object=True
        )
        assert isinstance(trajectory, pd.DataFrame)
        for c in candidates:
            assert isinstance(c["trajectory"], pd.DataFrame)


@pytest.mark.parametrize("exact_grid_cost", [0.0, 12.5, None])
def test_multi_start_restores_winning_costs(monkeypatch, exact_grid_cost):
    """The first start wins, even though the last solve has different costs."""
    first = _make_canonical_df()
    last = _make_canonical_df()
    outcomes = iter([(first, 1.0, exact_grid_cost), (last, 2.0, 99.0)])
    opt = SimpleNamespace(
        proj=None,
        _last_solution=SimpleNamespace(
            stats=lambda: {"success": True, "return_status": "Solve_Succeeded"}
        ),
    )

    def trajectory(**kwargs):
        df, opt.objective_value, opt.grid_cost_value = next(outcomes)
        return df

    opt.trajectory = trajectory
    monkeypatch.setattr(
        "opentop._multi_start._perturb_guess", lambda df, *args, **kwargs: df
    )
    df, candidates = run_multi_start(opt, n_starts=2, seed=0)

    assert df is first
    assert candidates[0]["start_index"] == 0
    assert opt.objective_value == 1.0
    assert candidates[1]["grid_cost_exact"] == 99.0
    if exact_grid_cost is None:
        assert math.isnan(opt.grid_cost_value)
        assert math.isnan(candidates[0]["grid_cost_exact"])
    else:
        assert opt.grid_cost_value == exact_grid_cost
        assert candidates[0]["grid_cost_exact"] == exact_grid_cost


def test_perturbed_starts_use_supplied_guess(fake_optimizer):
    guess = _make_canonical_df(cruise_alt_ft=30000)
    _, candidates = fake_optimizer.multi_start_trajectory(
        n_starts=3,
        seed=7,
        initial_guess=guess,
        lateral_jitter_km=0,
    )
    assert len(fake_optimizer.calls) == 3
    assert fake_optimizer.calls[0]["initial_guess"] is guess
    for candidate in candidates:
        i = candidate["start_index"]
        forwarded = fake_optimizer.calls[i]["initial_guess"]
        np.testing.assert_allclose(
            forwarded.altitude,
            guess.altitude + candidate["perturbation"]["altitude_ft"],
        )
    assert (guess.altitude == 30000).all()


class TestMultiStartMach:
    @pytest.fixture
    def _fast_optimizer(self):
        opt = top.Cruise("A320", (52.362, 13.501), (52.560, 13.287), m0=0.85)
        opt.setup(max_iter=500)
        return opt

    def test_mach_shift_preserves_states_and_input(self, proj):
        df = _make_canonical_df()
        df["mach"] = np.linspace(0.65, 0.8, len(df))
        before = df.copy(deep=True)
        shifted = _perturb_guess(df, 0, 0, proj, mach_offset=-0.03)
        np.testing.assert_allclose(shifted.mach, df.mach - 0.03)
        pd.testing.assert_frame_equal(
            shifted.drop(columns="mach"), df.drop(columns="mach")
        )
        pd.testing.assert_frame_equal(df, before)

    @pytest.mark.parametrize("jitter", [-0.01, float("nan"), float("inf")])
    def test_invalid_jitter_rejected(self, _fast_optimizer, jitter):
        with pytest.raises(ValueError, match="mach_jitter"):
            _fast_optimizer.multi_start_trajectory(mach_jitter=jitter)

    def test_missing_mach_rejected_before_solve(self, _fast_optimizer):
        with pytest.raises(ValueError, match="mach column"):
            _fast_optimizer.multi_start_trajectory(
                initial_guess=_make_canonical_df(), mach_jitter=0.03
            )

    def test_mach_profile_reaches_solver_and_is_reproducible(
        self, _fast_optimizer, monkeypatch
    ):
        opt = _fast_optimizer
        initial = opt.trajectory(objective="fuel")
        initial["mach"] = np.linspace(0.65, 0.8, len(initial))
        guesses = []
        solve = opt._solve

        def capture(X, U, **kwargs):
            guesses.append(
                np.array(
                    [float(opt._opti.debug.value(u[0], opt._opti.initial())) for u in U]
                )
            )
            return solve(X, U, **kwargs)

        monkeypatch.setattr(opt, "_solve", capture)
        settings = dict(
            initial_guess=initial,
            n_starts=3,
            seed=42,
            lateral_jitter_km=0,
            altitude_jitter_ft=0,
            mach_jitter=0.04,
        )
        _, candidates = opt.multi_start_trajectory(**settings)
        _, repeated = opt.multi_start_trajectory(**settings)
        by_index = sorted(candidates, key=lambda c: c["start_index"])
        assert [c["perturbation"] for c in by_index] == [
            c["perturbation"] for c in sorted(repeated, key=lambda c: c["start_index"])
        ]
        for i, candidate in enumerate(by_index):
            offset = candidate["perturbation"]["mach_offset"]
            assert abs(offset) <= 0.04
            lower = np.r_[
                opt.u_0_lb[0], np.full(opt.nodes - 1, opt.u_lb[0]), opt.u_f_lb[0]
            ]
            upper = np.r_[
                opt.u_0_ub[0], np.full(opt.nodes - 1, opt.u_ub[0]), opt.u_f_ub[0]
            ]
            expected = np.clip(initial.mach.to_numpy() + offset, lower, upper)
            np.testing.assert_allclose(guesses[i], expected)
            np.testing.assert_array_equal(guesses[i], guesses[i + 3])
        assert not np.array_equal(guesses[0], guesses[1])


@pytest.mark.parametrize("all_failed", [False, True])
@pytest.mark.parametrize("return_failed", [False, True])
def test_rejected_candidates_keep_diagnostics_and_never_outrank_success(
    fake_optimizer, all_failed, return_failed
):
    calls = []

    def trajectory(**kwargs):
        assert kwargs["return_failed"] is True
        calls.append(kwargs)
        accepted = len(calls) == 2 and not all_failed
        fake_optimizer.objective_value = 200 if accepted else 100
        fake_optimizer._last_solution = SimpleNamespace(
            stats=lambda: {
                "success": accepted,
                "return_status": "Solve_Succeeded"
                if accepted
                else "Physical_Validation_failed",
                "iter_count": 2,
            }
        )
        return fake_optimizer.solved.copy()

    fake_optimizer.trajectory = trajectory
    frame, candidates = run_multi_start(
        fake_optimizer,
        n_starts=2,
        return_failed=return_failed,
        lateral_jitter_km=0,
        altitude_jitter_ft=0,
    )
    assert len(calls) == 2
    assert candidates[0]["success"] is (not all_failed)
    assert (frame is None) is (all_failed and not return_failed)
    assert all(isinstance(c["trajectory"], pd.DataFrame) for c in candidates)
