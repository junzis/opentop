# Python API guide

This guide describes the current working tree. Import the public API with:

```python
import opentop as top
```

## Performance and fuel selection

`performance_model="openap"` is the default. `"aerox"` uses AeroX clean drag
and fuel with AeroX maximum thrust. `"bada3"` and `"bada4"` require
`bada_path=` and the corresponding external data. The baseline supplies thrust,
drag and default fuel flow. Operating limits and mass limits still use OpenAP
aircraft data; selecting BADA does not replace every aircraft parameter.

`fuel_model=` overrides fuel flow in mass dynamics, objectives, emissions fuel
input, and trajectory reporting. It is accepted by `CompleteFlight`, `Cruise`,
`Climb`, and `Descent`. Climb/descent forward it to their preliminary cruise solve.

With NeuralFuel v0.1 installed alongside `opentop[neural]` on Python 3.12+,
select the aircraft, tier and optional NeuralFuel engine family directly:

```python
fuel = top.NeuralFuelFlow("A320", tier="recorder", engine="cfm56_5b")
optimizer = top.Cruise("A320", "EHAM", "EDDF", fuel_model=fuel)
```

The `recorder`, `osint` (ACARS) and `acropole` (distilled) tiers use the ONNX
weights shipped by NeuralFuel. The adapter uses pressure altitude, static
temperature including the optimizer's ISA offset, and the ratio of vertical to
true airspeed. Along-path acceleration is set to zero. Set trajectory bounds
for the selected model's coverage. ACARS descent is experimental.

For the original DGAC Acropole model, supply the files explicitly:

```python
fuel = top.AcropoleFuelFlow(
    "A320",
    model_path="/path/to/acropole_fuel_model.onnx",
    aircraft_params_path="/path/to/aircraft_params.csv",
    activation_smoothing=0.01,
)
optimizer = top.CompleteFlight(
    "A320", "LFPG", "EDDM", m0=0.85,
    performance_model="openap", fuel_model=fuel,
)
result = optimizer.trajectory(objective="fuel", result_object=True)
```

Install the `neural` extra for ONNX import. Smoothing defaults to **0**, preserving
ReLU; 0.01 explicitly changes the network to a smooth approximation. Neural
optimization currently requires still air and sets speed-derivative features to
zero. `engine=` does not recalibrate Acropole's CSV scale or reconfigure supplied
correction models. See the [neural notes](design/neural_fuel.md#model-configuration-contract)
for physical corrections and compatibility checks. The CLI does not expose the
neural override; configure it through Python.

### AeroX performance model

On Python 3.12 or newer, install the extra with `uv sync --extra aerox` in
this checkout. To use the checkout from another uv project, run
`uv add '/path/to/opentop[aerox]'` there.

```python
optimizer = top.Cruise(
    "A320", "EHAM", "EDDF", performance_model="aerox", engine="CFM56-5B4",
)
flow = optimizer.fuelflow.enroute(mass=66159, tas=448, alt=32000)  # 0.7172 kg/s
```

`enroute` returns total aircraft fuel flow in kg/s. It takes mass in kg, true
airspeed in knots, pressure altitude in ft, vertical speed in ft/min and ISA
temperature offset in K. Vertical speed and temperature offset default to zero.
Numeric inputs broadcast, and CasADi inputs use the same expression as the
optimizer. AeroX fuel assumes zero along-path acceleration. With AeroX 0.11
or newer, OpenTOP converts the inputs to SI and calls `fuel_flow` with
explicit `tas` and `smooth=True`. This smooths the fuel model's temperature
and Reynolds number transition within one metre of 11,000 m. AeroX 0.9
and 0.10 use the original `log_flow_parts` expression.

OpenTOP uses the
same AeroX geometry and ISA Reynolds-number convention for clean drag.
Only the legacy lift calculation evaluates drag at 1.25 times the level-flight
lift coefficient. AeroX supplies maximum cruise thrust for
ordinary cruise and descent, and maximum climb thrust for climb, step-climb
and complete-flight optimization. OpenAP supplies emissions, aircraft limits and
WRAP kinematics. See the [AeroX thrust ratings and their limits](https://github.com/open-aviation/aerox/blob/v0.11/docs/thrust.md).

### Clean lift and propulsion limits

OpenAP and AeroX use a Mach-dependent maneuver limit by default for aircraft
with published design data. Use `lift_limit="legacy"` to reproduce the earlier
performance constraints. The default `"auto"` retains the old calculation for
BADA and warns before falling back for an unlisted OpenAP or AeroX type.
Passing `lift_limit=top.LiftLimit()` explicitly requires model coverage.
The independent `thrust_fraction` defaults to 0.95.

See [lift and thrust constraints](lift.md) for the equations, coverage,
terminal transition, limitations and an A320 reference calculation.

### Temperature offsets

Use an ISA offset from −25 K through +15 K for trajectory optimization.
Outside that range OpenAP 2.6.0 limits the offset when converting Mach to TAS,
while AeroX evaluates the supplied offset. The two models can then evaluate
different Mach numbers for the same trajectory state.

### AeroX coverage

AeroX 0.11 has 20 fuel calibrations across 16 types. The supported types are
A319, A320, A321, A20N, A21N, A332, A333, A359, B737, B738, B739, B744,
B772, B77W, B789 and B78X.
`aerox.models.available_fuel_models()` lists the installed type and engine-family
pairs. For `engine=`, use an engine name from the aircraft record. Omitting it
selects the mixed-fleet calibration if available, otherwise the default engine.
When AeroX selects a specific engine, OpenTOP uses it for thrust and emissions.
For a mixed-fleet calibration, those models use the AeroX aircraft's default
engine unless an engine was supplied. Trajectory optimization also requires OpenAP aircraft
and WRAP coverage. With OpenAP 2.6.0, A20N, A21N, A359 and B772 need
`use_synonym=True` for the optimizer. B78X has an AeroX fuel calibration
but lacks an OpenAP aircraft record or synonym in that release.

For fuel-only use or custom calibration, construct
`top.AeroXFuelFlow("A320", engine="CFM56-5B4", tsfc=1.8e-5)`.
Additional options such as `tsfc` and `idle_fuel_flow` pass through to
`aerox.models.build_fuel_model`. Pass the object as `fuel_model=` to replace
the selected performance model's fuel flow.

The geometry-based drag model assumes clean flight. AeroX fits effective
thrust-specific fuel consumption to cruise measurements. This gives limited evidence
for idle, speed-brake use and configuration changes. On ten-second samples
above 10,000 ft from two A320 CFM56-5B aircraft, AeroX reports mean absolute
percentage errors of 1.98% in climb, 2.13% in cruise and 42.96% in descent.
See the [AeroX 0.11 fuel model and evaluation](https://github.com/open-aviation/aerox/blob/v0.11/docs/fuel.md).

## Loading and initialization

`m0` accepts kilograms or a fraction of OpenAP MTOW in `(0, 1]`. The value
`1` means full MTOW. Larger values are kilograms. Non-finite, non-positive,
and above-MTOW inputs raise `ValueError`. Without `payload`, it fixes the
initial mass. `CompleteFlight` and `Cruise` also accept `payload` in kilograms:
this makes initial mass a decision variable and uses `m0` only as its starting
guess. Bounds use OEW plus payload, fuel capacity and MTOW. `Climb` and `Descent`
do not expose payload optimization.

`CompleteFlight` constrains final mass between OEW plus any supplied payload
and maximum landing weight (MLW). Initial mass can exceed MLW, but the flight
must burn enough fuel to meet the landing limit. A payload that makes minimum
mass exceed MLW is rejected before problem construction.

Use `setup(nodes=..., max_iter=...)` to configure discretization and IPOPT.
`initial_guess=` supplies a trajectory DataFrame where supported; Mach values
initialize controls and are clipped to the node bounds. Supply `nodes + 1` rows, including finite Mach values when initializing speed.
Standalone `Climb` currently uses the supplied Mach profile but constructs its
own state guess; lateral/altitude multi-start perturbations do not initialize
its states.

## Cruise constraints

```python
cruise = top.Cruise("A320", "LFPG", "EDDM", mach_value=0.78)
cruise.fix_cruise_altitude()
```

`mach_value=0.78` pins the speed to that value. In contrast,
`fix_mach_number()` lets the optimizer choose one constant Mach.
`fix_cruise_altitude()` similarly chooses one constant altitude; it does not set
a specified flight level. Constructor `h_min` and `h_max` use **meters**.

`follow_track(lat, lon, tolerance_m=1000)` accepts matching coordinate arrays
with at least four points. Boundary nodes lie on a spline through the track;
collocation and quarter-interval checks enforce the tolerance between nodes.
This is a sampled constraint, not a continuous guarantee. It cannot be combined
with `fix_track_angle()`, which constrains heading rather than following a
recorded curved track. Turn-rate limits still apply.

## Results and costs

`trajectory()` normally returns a DataFrame. `result_object=True` returns a
`TrajectoryResult` with `df`, `success`, `status`, `objective`, `iters`, `fuel`,
`grid_cost`, and `stats`. Check success before treating a returned iterate as an
optimized solution; failure handling differs between phase methods.

- `fuel` is mass loss in kg; the DataFrame's `fuel_cost` sums to that loss.
- `fuelflow` is instantaneous total aircraft fuel flow in kg/s.
- `objective` is the selected objective in its physical scale, even when internal
  objective rescaling is enabled.
- `result.grid_cost` and `optimizer.grid_cost_value` use solver collocation
  quadrature when available. Summing DataFrame `grid_cost` gives a node-based
  approximation and can differ. No interpolant gives a NaN result grid cost.

## Multi-start

```python
cruise = top.Cruise("A320", "LFPG", "EDDM")
best, candidates = cruise.multi_start_trajectory(
    objective="fuel", n_starts=5, seed=42,
    lateral_jitter_km=0, altitude_jitter_ft=1500, mach_jitter=0.04,
)
```

`mach_jitter` defaults to zero. A supplied initial guess must include a `mach`
column to enable speed perturbations. Candidates are ranked by solver success,
then objective; this is not a global-optimality guarantee. See
[multi-start details](design/multi_start_trajectory.md).

## Route alternatives and multiple aircraft

[Route choice](design/route_choice_optimization.md) uses `RouteOption` objects
and `optimize_routes()`. Each route receives a fresh optimizer.
`RouteOptimizationConfig.ranking_metric` defaults to `"fuel"`; use `"objective"`
to choose by the configured optimization objective instead. Graph screening and
continuous trajectory optimization are distinct stages.

`MultiAircraft` combines `FlightSpec` entries with `Cruise` or `Descent`
optimizers in a joint separation-constrained solve. It does not accept
`CompleteFlight` or `Climb`. Each spec carries an already configured optimizer,
so a fuel override is configured on that optimizer.

Call `enable_wind(windfield)` on each optimizer that needs wind. The fleet refits
the polynomial in the common projection and rotates its horizontal components
using projected north at the route midpoint. Returned `wu` and `wv` are in
those solver axes (m/s). Wind `ts` is in seconds from flight start by default.
For a shared forecast, set `FlightSpec.wind_time_origin_s` to the fleet time
of forecast second zero. Wind is evaluated at
`start_time + ts - wind_time_origin_s` in the dynamics and output.

Set `options={"variable_timestep": True}` to optimize each interval length.
Optional `dt_min` and `dt_max` bound each interval in seconds. Encounters
are located on the seeded mesh, then verified on the solved mesh using each
aircraft's collocation polynomial. Fleet time-dependent grid objectives
remain unsupported.
`common_altitude=True` requires fixed-altitude cruises;
`minimum_arrival_gap_s` is for descents. Check both solver and separation results
in `MultiAircraftResult`. Large-scale decomposition remains a
[proposal](design/scalable_fleet_optimization.md).


## RAD city-pair altitude ceilings

Pass `flight_level_constraints_path=` to `rad.RadDataset.from_ase_files()`
to load the FLC2 file. `select_routes()` evaluates unsigned flight-wide
`FL_CONT` assignments for each city pair and route. The tightest applicable
ceiling becomes `RouteOption.maximum_altitude_m`; rule IDs remain in
`option.metadata["altitude_rule_ids"]`. Supply `airport_groups=` to
`select_routes()` for named airport groups and regional airport sets.
Named FIR, area, or volume references also need a supplied set definition. Missing group definitions or
predicate inputs raise an error when an unknown rule could tighten the
known ceiling. An unknown looser ceiling is already satisfied by a stricter
known cap.

```python
rules = rad.read_flc2_rules("VST_2406_FLConstraints.flc2").records
limit = rad.city_pair_altitude_limit(
    rules, rad.FlightContext("EBBR", "EDDK"), airport_groups=airport_groups,
)
limit.require_resolved()
optimizer = top.CompleteFlight("A320", "EBBR", "EDDK", m0=60000)
result = optimizer.trajectory(h_max=limit.maximum_altitude_m, result_object=True)
```

`CompleteFlight.trajectory(h_max=...)` and `Cruise.trajectory(h_max=...)`
use meters. Bounds apply at nodes and inside every collocation interval.
The optimizer bounds the altitude polynomial through its Bernstein
coefficients. This is a sufficient, potentially conservative constraint.
The default FL150 cruise floor is replaced by 100 ft when a lower ceiling
applies. The BADA 4 high-altitude cruise Mach floor also does not apply
below this ceiling. An explicitly supplied cruise lower bound is preserved; conflicting
bounds raise `ValueError`. A route ceiling cannot be relaxed through
`trajectory_kwargs`. Failed altitude validation excludes the route from ranking.

This API enforces the encoded city-pair ceiling predicates. Signed point/profile
`FL_CONT` rules remain separate and are not enforced. Graph edge flight-level
filters still use the requested flight level; they are not continuous segment
altitude constraints. Time periods and exceptions present only in source
comments are not evaluated. These results are not full operational RAD
conformance checks.
