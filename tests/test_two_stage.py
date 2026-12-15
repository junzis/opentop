from types import SimpleNamespace

import pytest
from openap.aero import ft

import opentop as top
import pandas as pd
from opentop._continuous_step import LevelSearch, pulse_pattern, select_capacity
from opentop._two_stage import _estimate_steps, _level_sequences


@pytest.mark.parametrize(
    "gain,count", [(-500, 0), (0, 0), (999, 0), (1000, 1), (4500, 2), (8000, 4)]
)
def test_step_estimate(gain, count):
    assert _estimate_steps(gain, 2000) == count


def test_capacity_above_three_and_mesh_limit():
    opts = top.StepClimbOptions(max_steps=5)
    for intervals, expected in [(21, 5), (17, 4), (16, 3)]:
        n, _ = select_capacity(0, intervals, 4500, options=opts, dt_min=30, dt_max=900)
        levels, pulses = pulse_pattern(0, intervals, n)
        assert n == expected == len(pulses)
        assert len(levels) == n + 1
        assert sorted(k for group in levels + pulses for k in group) == list(
            range(intervals)
        )


@pytest.mark.parametrize("kind", [top.CompleteFlight, top.Cruise])
def test_warm_start_and_phase_selection(monkeypatch, kind):
    opt = kind("A320", "EHAM", "LGAV", m0=70000)
    opt.setup(nodes=30)
    opt.x_lb = [0, 0, 15000 * ft]
    opt.x_ub = [0, 0, 41000 * ft]
    ref = pd.DataFrame({"h": [0.0] * 31})
    extra = {}
    if kind is top.CompleteFlight:
        extra = dict(climb_nodes=6, descent_nodes=7)
        ref.loc[[6, 23], "h"] = [30000 * ft, 34000 * ft]
    else:
        ref.loc[[0, 30], "h"] = [30000 * ft, 34000 * ft]
    calls = []

    def solve(**kw):
        calls.append(kw)
        opt.step_climb_diagnostics = dict(capacity=4, step_count=3)
        return SimpleNamespace(success=True, df=ref)

    monkeypatch.setattr(opt, "trajectory", solve)
    plan = top.optimize_step_climbs(opt, spacing_ft=1000, **extra)
    assert plan.success and plan.estimated_steps == plan.capacity == 4
    assert plan.active_steps == 3
    assert calls[0].get("monotone_cruise", False) == (kind is top.CompleteFlight)
    if kind is top.CompleteFlight:
        assert calls[0]["initialization"] == "auto"
    for call in calls:
        assert call["variable_timestep"]
        assert call["dt_min"] == 20
        assert call["dt_max"] == 900
    assert (30000, 31000, 32000, 33000, 34000) in calls[1]["step_climb"].sequences
    assert calls[1]["initial_guess"] is ref
    # The extra count was requested even though the mesh only admitted four.
    assert calls[1]["step_climb"].max_steps == 5


def test_failure_stops_before_warm_start(monkeypatch):
    opt = top.Cruise("A320", "EHAM", "LGAV", m0=70000)
    opt.setup(nodes=20)

    def failed(**kw):
        assert "step_climb" not in kw
        return SimpleNamespace(success=False)

    monkeypatch.setattr(opt, "trajectory", failed)
    plan = top.optimize_step_climbs(opt)
    assert not plan.success and plan.constrained is None
    for bad in (0, -5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="spacing_ft"):
            top.optimize_step_climbs(opt, spacing_ft=bad)


@pytest.mark.parametrize(
    "gain,estimate", [(-500, 0), (0, 0), (990, 0), (1391, 1), (4790, 2), (7907, 4)]
)
def test_search_can_select_one_more_than_estimate(monkeypatch, gain, estimate):
    opt = top.Cruise("A320", "EHAM", "LGAV", m0=70000)
    opt.setup(nodes=30)
    opt.x_lb = [0, 0, 15000 * ft]
    opt.x_ub = [0, 0, 41000 * ft]
    ref = pd.DataFrame({"h": [35000 * ft] * 30 + [(35000 + gain) * ft]})

    def solve(*, result_object, step_climb=None, initial_guess=None, **kw):
        if step_climb is not None:
            assert initial_guess is ref
            limit = len(step_climb.sequences[0]) - 1
            assert limit == estimate + 1
            opt.step_climb_diagnostics = dict(capacity=limit, step_count=limit)
        return SimpleNamespace(success=True, df=ref)

    monkeypatch.setattr(opt, "trajectory", solve)
    plan = top.optimize_step_climbs(opt)
    assert plan.estimated_steps == estimate
    assert plan.capacity == plan.active_steps == estimate + 1


@pytest.mark.parametrize(
    "east,expected", [(True, (35000, 37000, 39000)), (False, (36000, 38000, 40000))]
)
def test_directional_levels(east, expected):
    seqs = _level_sequences(35000, 40000, 35500, 39500, east, 2000, 3)
    assert seqs[0] == expected
    assert {len(s) for s in seqs} == {1, 2, 3}
    assert all(set(s) <= set(expected) for s in seqs)


def test_levels_above_rvsm_and_empty_range():
    assert _level_sequences(40000, 46000, 40000, 46000, True, 2000, 1)[0] == (
        41000,
        45000,
    )
    assert _level_sequences(40000, 46000, 40000, 46000, False, 2000, 1)[0] == (
        40000,
        43000,
    )
    with pytest.raises(ValueError, match="no eligible"):
        _level_sequences(36000, 36500, 36000, 36000, True, 2000, 1)


def test_thousand_foot_step_at_minimum_rate():
    opt = top.Cruise("A320", "EHAM", "LGAV", m0=70000)
    opt.setup(nodes=16, expand=True)
    result = opt.trajectory(
        step_climb=LevelSearch(max_steps=1, sequences=((38000, 39000),)),
        dt_min=20,
        exact_hessian=True,
        result_object=True,
    )
    assert result.success
    diag = opt.step_climb_diagnostics
    assert diag is not None
    assert diag["path_audit"]["success"] and diag["profile_checks"]["flight_levels"]
    assert diag["amplitudes_fpm"] == pytest.approx([500], abs=0.01)
    assert result.df.altitude.iloc[[0, -1]].tolist() == [38000, 39000]


def test_level_baseline_near_heavy_cruise_entry():
    seqs = _level_sequences(15000, 42979, 36290, 41079, False, 2000, 3)
    assert (36000,) in seqs
    assert len(set(seqs)) == len(seqs)
