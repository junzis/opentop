"""End-to-end wind integration test.

Pins the Cruise.enable_wind → PolyWind → xdot wind branch. Uses a synthetic
constant-tailwind field so the solver's behaviour is predictable.
"""

from typing import cast

import pytest

import numpy as np
import opentop as top
import pandas as pd


@pytest.fixture(scope="module")
def constant_tailwind_df():
    """Constant 10 m/s eastward, 0 m/s northward, covering an EHAM-EDDF
    bounding box at multiple altitudes and times."""
    rows = []
    for lon in np.linspace(0, 15, 5):
        for lat in np.linspace(48, 55, 5):
            for h in (1000, 5000, 10000, 12000):
                for ts in (0, 18000, 36000):
                    rows.append(
                        {
                            "longitude": lon,
                            "latitude": lat,
                            "h": h,
                            "ts": ts,
                            "u": 10.0,
                            "v": 0.0,
                        }
                    )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "model,step_climb", [("openap", False), ("openap", True), ("aerox", False)]
)
def test_cruise_with_constant_tailwind_converges(
    constant_tailwind_df, model, step_climb
):
    """Cruise with a steady 10 m/s tailwind must solve cleanly."""
    if model == "aerox":
        pytest.importorskip("aerox")
    opt = top.Cruise(
        "A320", (52.308, 4.764), (50.033, 8.570), m0=0.85, performance_model=model
    )
    opt.setup(max_iter=500)
    opt.enable_wind(constant_tailwind_df)
    df = cast(pd.DataFrame, opt.trajectory(objective="fuel", step_climb=step_climb))

    assert df is not None, "trajectory returned None"
    assert opt.success, f"solver failed: {opt.stats}"
    # Realistic cruise altitude (above FL300 / ~9100 m).
    # trajectory() without result_object=True always returns a DataFrame.
    assert isinstance(df, pd.DataFrame)
    assert df["altitude"].max() > 9_000 * 3.28084, (
        f"max altitude too low: {df['altitude'].max()} ft"
    )
