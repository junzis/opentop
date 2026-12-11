# Lift and propulsion limits

For supported OpenAP and AeroX aircraft the default clean performance checks
now separate maneuver capability, level thrust reserve, climb power and VMO.
Existing calls can therefore produce different trajectories. To compare with
the old constraints, pass `lift_limit="legacy"` and leave `thrust_fraction`
at 0.95. This also restores the previous speed and energy checks.

```python
import opentop as top

flight = top.Cruise("A320", "EHAM", "EDDF", m0=60000, performance_model="aerox")
# For sensitivity runs, require coverage and specify both margins explicitly.
strict = top.Cruise("A320", "EHAM", "EDDF", m0=60000, performance_model="aerox",
                    lift_limit=top.LiftLimit(load_factor=1.4), thrust_fraction=0.93)
```

The [design parameters](../opentop/_lift.py) come from
[Poll and Schumann, Table 2 and Appendix D](https://doi.org/10.1017/aer.2024.141).
A listed type also needs aircraft, engine and kinematic data from the selected
backend. The default `"auto"` warns and uses legacy limits for unlisted types.
BADA keeps its previous formulation. An explicit `LiftLimit()` rejects both
cases. Fuel overrides do not select the aerodynamic model.

Run the [A320 cruise envelope notebook](../examples/cruise_envelope.ipynb)
to reproduce the FL380 comparison, plot the feasible Mach range and explore
how the selected altitude changes with mass and ceiling.

## Why the lift calculation changed

The earlier test required drag at 1.25 times level lift to fit within 90% of
available thrust. With a quadratic polar this raises induced drag by 56.25%.
It demands power to sustain the extra load. A transient maneuver can draw on
kinetic or potential energy. A thrust-limited drag calculation cannot identify
stall or buffet onset. AeroX wave drag made the distinction especially important
at high Mach.

The new curve estimates **usable** lift from a generic clean transport
maneuver envelope. The published normalization already includes a 1.3 g
allowance. Multiplying required lift by 1.3 again would count it twice.
The approximation omits type-specific buffet tests, CG, configuration and
actual turn loads. Changing the load factor assumes fixed onset lift and is
only a sensitivity calculation. A validated onset surface would instead
support a direct comparison of required lift times load factor with onset lift.

## Reproduction in JAX or CasADi

Use FP64. For the following inequalities a positive residual is a violation.
Use mass in kg, true airspeed V and vertical speed vs in m/s (positive up),
static pressure p in Pa and thrust and drag in N. Use the drag backend's
Mach M and pressure. For AeroX convert commanded Mach to TAS with OpenTOP's
OpenAP conversion first, then use AeroX's ISA pressure at pressure altitude
and local sound speed at the supplied temperature offset. For the A320 use
(S, Mdo, CLdo) = (122.4, 0.753, 0.590) for lift only. Preserve the drag
model's own reference area and engine corrections.

```python
r = M / Mdo
a = 1 + r * (0.089 - 0.603*r)
b = 7.373 + r * (-23.479 + r * (27.713 - 10.935*r))
s = clip((r - 0.69) / 0.02, 0, 1)
w = s**3 * (10 + s * (-15 + 6*s))
usable = CLdo * low_speed_ratio * (a + w*(b-a)) * (1.3/load_factor)
W = m * 9.80665
g_lift = W / (0.7*p*M**2*S) - usable
g_drag = (D - thrust_fraction*T) / maximum(1, T)
g_power = (D + W*vs/V - T_climb) / maximum(1, T_climb)
qc = p * ((1 + 0.2*M**2)**3.5 - 1)
qc_max = p0 * ((1 + 0.2*(VMO*kts/a0)**2)**3.5 - 1)
g_vmo = qc/qc_max - 1
```

Use 1.8 for `low_speed_ratio`, 1.3 for `load_factor` and 0.95 for
`thrust_fraction`. The quintic join is OpenTOP's C² interpolation between
rounded regressions. Use OpenAP's sea-level pressure, speed of sound and
knot conversion for VMO in knots (101325 Pa, 340.293988 m/s and 0.514444 m/s per knot). Skip the VMO row if unavailable. Retain the
separate Mach and altitude bounds. In ordinary AeroX cruise T is maximum
cruise thrust and T_climb is maximum climb thrust. Ordinary OpenAP cruise
uses climb thrust for both. The quasi-steady power check omits acceleration.
It checks the requested climb rate, without guaranteeing a minimum climb rate.

At 60 t, FL380, Mach command 0.78, ISA and A320 CFM56-5B4 with AeroX 0.10,
expect g_lift about −0.12678411 and level drag minus 95% cruise thrust about
−2065 N. The legacy extra-load residual is about +8227 N. At Mach 0.62 the
new lift residual is about +0.09541.

## Phase and altitude scope

Complete flights and step climbs use climb thrust. Descent retains cruise
thrust for both checks. Standalone climb retains its interval-average
acceleration and energy formulation. Climb and descent pass the settings
to their preliminary cruise optimization.

Below 3,000 ft pressure altitude the clean fit is outside its intended scope.
OpenTOP retains the legacy proxy there. From 3,000 to 4,000 ft blend the
legacy residual `(D_extra - 0.90*T)/maximum(1,T)` into g_lift with the same
quintic weight using `s = clip((altitude_ft-3000)/1000, 0, 1)`.
This transition is an engineering choice. It does not model flaps or terrain.

Enforce the inequalities at nodes and collocation points and audit between
them. OpenTOP reports the opposite sign (positive slack), tolerates 1e-7
in each normalized row and uses an inward buffer only for repair. Finite
sampling can miss peaks. Solver success alone does not establish feasibility.

This model provides no certified ceiling or dispatch envelope.
[Airbus cruise guidance](https://safetyfirst.airbus.com/app/themes/mh_newsdesk/pdf/safety_first_special_edition_-_control_your_speed.pdf#page=30)
distinguishes aerodynamic, climb and certification limits. Supply the
applicable ceiling via `h_max` in metres when known. For example, the
[A320 type certificate](https://www.easa.europa.eu/en/downloads/16507/en#page=46)
lists different limits by modification. A generic aircraft code cannot
identify the installed modification.
