from types import SimpleNamespace

import pytest
from openap.aero import ft

import opentop as top
import pandas as pd
from opentop._continuous_step import pulse_pattern, select_capacity
from opentop._two_stage import _estimate_steps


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
    assert calls[0] == dict(result_object=True, **extra)
    assert calls[1]["initial_guess"] is ref
    assert calls[1]["step_climb"].max_steps == 4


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
