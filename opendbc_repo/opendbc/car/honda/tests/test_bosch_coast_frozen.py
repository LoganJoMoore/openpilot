"""Plausibility is frozen per drive (review 2026-12-14, issue 1) and the brake still comes in time with a wrong-high learned
decel (issue 2). Static tests only (no road evidence)."""
import math

import pytest

from opendbc.car import ACCELERATION_DUE_TO_GRAVITY
from opendbc.car.honda import bosch_coast_learner as BCL
from opendbc.car.honda import bosch_longitudinal as BL
from opendbc.car.honda.bosch_coast_learner import CivicCoastLearner
from opendbc.car.honda.tests.test_bosch_coast import make as make_t
from opendbc.car.honda.tests.test_bosch_coast_softstart import DT, V, frame, make
from opendbc.car.honda.values import CAR

COAST_ACCEL = -0.3
FRAME_DT = 2 * 0.01  # the controller runs every other 100 Hz frame


def test_plausible_fit_drifting_implausible_mid_drive_does_not_toggle_coast():
  controller = make()
  cc, cs = frame()  # V (see test_bosch_coast_entry: the wind term stays in the pedal force on this branch)
  ln = controller.coast_learner
  assert ln.active and ln.fit_plausible()
  states = []
  for i in range(200):
    if i == 50:  # the learner drifts across the line (T(32) above decel_max, and a negative c2)
      ln._tl, ln._th = 0.40, 0.30
      assert not ln.fit_plausible()
    controller.update(cc, cs, COAST_ACCEL)
    states.append((controller.coast_in, controller._coast_decel(15.0) is not None))
  assert all(s == (True, True) for s in states)
  assert ln.active


def test_implausible_fit_drifting_plausible_mid_drive_stays_off_until_the_next_drive():
  controller = make_t(trusted=False)
  ln = controller.coast_learner
  ln.load(0.3773, -1.9342e-4, 1584)
  controller.set_coast(True)
  assert not ln.active
  cc, cs = frame()
  for i in range(200):
    if i == 50:
      ln._tl, ln._th = 0.22, 0.45
      assert ln.fit_plausible()
    controller.update(cc, cs, COAST_ACCEL)
    assert not controller.coast_in and controller._coast_decel(15.0) is None
  # the next drive: load() decides again, from the stored state
  ln.load(*ln.state())
  assert ln.active


def test_untrusted_learner_that_becomes_trusted_mid_drive_stays_off():
  controller = make_t(trusted=False)
  ln = controller.coast_learner
  ln.load(BCL.DEFAULT_C0, BCL.DEFAULT_C2, BCL.TRUST_SAMPLES - 1)
  controller.set_coast(True)
  ln.samples = BCL.TRUST_SAMPLES + 5
  assert ln.trusted and ln.fit_plausible() and not ln.active
  cc, cs = frame()
  for _ in range(50):
    controller.update(cc, cs, COAST_ACCEL)
    assert not controller.coast_in


def test_real_learning_drift_keeps_the_decision_and_the_model_updates():
  ln = CivicCoastLearner(DT)
  ln.load(BCL.DEFAULT_C0, BCL.DEFAULT_C2, BCL.TRUST_SAMPLES)
  assert ln.active
  before = ln.model_decel(20.0)
  for _ in range(4000):  # a long run of high measured decel (0.9 m/s^2) pulls the fit out of the plausible range
    ln.update(20.0, -0.5, 0.0, True, 0.0, True, True)
  assert ln.model_decel(20.0) != before
  assert ln.active and ln.coast_decel(20.0) is not None


# --- issue 2: wrong-high learned T(32) = 0.55 while the real decel is 0.40 ---
REAL_DECEL = 0.40


def _time_to_brake(coast, ramp_jerk, v=30.0):
  """A lead-closing request ramp (-0.2 down at ramp_jerk m/s^3) at v. Returns (s to the first brake request, the request then,
  s from the request passing the real decel -REAL_DECEL to the brake request, the requests of the earlier ticks, all unbraked)."""
  controller = make(coast=coast)
  if coast:
    ln = controller.coast_learner
    c2 = (0.549 - 0.25) / (32.0 ** 2 - 8.0 ** 2)  # T(8) 0.25, T(32) 0.549: wrong-high; the real decel is REAL_DECEL
    ln.load(0.25 - c2 * 64.0, c2, BCL.TRUST_SAMPLES)
    assert ln.active
  cc, cs = frame(v=v, a_ego=-REAL_DECEL)
  for _ in range(20):
    controller.update(cc, cs, -0.2)
  t, req, t_cross, earlier = 0.0, -0.2, None, []
  while req > -1.5:
    req -= ramp_jerk * FRAME_DT
    t += FRAME_DT
    if t_cross is None and req <= -REAL_DECEL:
      t_cross = t
    if controller.update(cc, cs, req)[3]:
      return t, req, max(0.0, t - (t_cross if t_cross is not None else t)), earlier
    earlier.append(req)
  raise AssertionError("no brake request")


@pytest.mark.parametrize("jerk", (0.5, 1.0, 2.0))
def test_wrong_high_learned_decel_still_brakes_once_the_request_passes_the_real_decel(jerk):
  base_t, base_req, _, _ = _time_to_brake(False, jerk)
  fix_t, fix_req, late, earlier = _time_to_brake(True, jerk)
  head = f"jerk {jerk}: base {base_t:.2f}s at {base_req:.2f}, coast {fix_t:.2f}s at {fix_req:.2f}"
  print(head, f"delay vs base {fix_t - base_t:.2f}s, brake {late:.2f}s after the request passed -{REAL_DECEL}")
  # the car already slows at REAL_DECEL, so a request that is not harder than that is met by the coast; the brake must be in by
  # the time the request is 0.1 m/s^2 harder than what the car does anyway (stock threshold -0.24 plus a 0.26 margin)
  # first-tick form of the -0.50 request bound: the brake is on at the first tick whose request is <= -0.50 (the ramp may step
  # past -0.50, so the request at that tick can be a step lower), and it was off on every earlier tick, all of them above -0.50
  assert fix_req <= -0.5 + 1e-9 and all(r > -0.5 + 1e-9 for r in earlier) and late <= 0.3


def _expected_thresholds(coast_force, wind=0.0, hill=0.0):
  """The documented on and release thresholds, recomputed here from the constants (the test's own copy of the rule)."""
  floor = min(BL.BOSCH_A_COAST_BRAKE_ON_FLOOR + wind + max(hill, 0.0), BL.BOSCH_A_BRAKE_FORCE_ON)
  on = max(min(BL.BOSCH_A_BRAKE_FORCE_ON, coast_force - BL.BOSCH_A_COAST_BRAKE_MARGIN), floor)
  release = min(max(min(BL.BOSCH_BRAKE_FORCE_RELEASE, coast_force - BL.BOSCH_A_COAST_RELEASE_MARGIN),
                    on + BL.BOSCH_A_COAST_BRAKE_MARGIN - BL.BOSCH_A_COAST_RELEASE_MARGIN), BL.BOSCH_BRAKE_FORCE_RELEASE)
  return on, release


@pytest.mark.parametrize("coast_force", [-0.2, -0.45, -0.55, -0.8])
def test_brake_on_never_below_the_floor_and_release_stays_above_on(coast_force):
  edge = BL.BoschABrakeEdge(0.02)
  # a steady request just past the floor brakes, whatever the coast force says
  braked = [edge.update(BL.BOSCH_A_COAST_BRAKE_ON_FLOOR - 0.01, False, True, coast_force=coast_force) for _ in range(5)]
  assert any(braked)

  # first-tick strict: a falling request on a grid that never lands on the floor. The brake is off on the tick before the first
  # request at or under the floor and on at exactly that tick, and the on threshold is the one the rule gives.
  on, release = _expected_thresholds(coast_force)
  assert on >= BL.BOSCH_A_COAST_BRAKE_ON_FLOOR - 1e-12  # never below the floor
  assert release > on  # release stays above on
  edge = BL.BoschABrakeEdge(0.02)
  reqs = [-0.05 - 0.005 - 0.02 * k for k in range(60)]
  states = [edge.update(r, False, True, coast_force=coast_force) for r in reqs]
  first = next(i for i, r in enumerate(reqs) if r <= on + 1e-9)
  assert first > 0 and not states[first - 1] and states[first]
  assert not any(states[:first])
  if on == BL.BOSCH_A_COAST_BRAKE_ON_FLOOR:  # the floor itself binds here (coast force -0.55 and -0.8)
    assert reqs[first] <= BL.BOSCH_A_COAST_BRAKE_ON_FLOOR + 1e-9 and reqs[first - 1] > BL.BOSCH_A_COAST_BRAKE_ON_FLOOR + 1e-9

  # release sits above on: after the minimum hold, a force just over on keeps the brake and the exact release threshold lets go
  edge = BL.BoschABrakeEdge(0.02)
  for _ in range(100):
    assert edge.update(on - 0.01, False, True, coast_force=coast_force)
  assert edge.update(release - 1e-6, False, True, coast_force=coast_force)
  assert not edge.update(release + 1e-6, False, True, coast_force=coast_force)


def test_a_coast_force_that_reaches_the_floor_brakes_at_the_floor_and_not_before():
  """-0.8 coast force: coast_force - margin is -0.95, far under the floor, so the floor is the on threshold (-0.50)."""
  on, release = _expected_thresholds(-0.8)
  assert on == BL.BOSCH_A_COAST_BRAKE_ON_FLOOR
  edge = BL.BoschABrakeEdge(0.02)
  assert not edge.update(BL.BOSCH_A_COAST_BRAKE_ON_FLOOR + 1e-6, False, True, coast_force=-0.8)
  assert not edge.update(BL.BOSCH_A_COAST_BRAKE_ON_FLOOR, False, True, coast_force=-0.8)  # strict: equal does not brake
  assert edge.update(BL.BOSCH_A_COAST_BRAKE_ON_FLOOR - 1e-6, False, True, coast_force=-0.8)
  assert release == pytest.approx(BL.BOSCH_A_COAST_BRAKE_ON_FLOOR + 0.12)


@pytest.mark.parametrize("coast_force", [-0.2, -0.45, -0.8, None])
def test_steep_uphill_never_puts_the_brake_on_threshold_above_the_stock_one(coast_force):
  """Hill +0.4: the floor alone would be -0.50 + 0.4 = -0.10, above the stock on threshold -0.20 (coast braked earlier than coast
  off). The floor is capped at the stock on threshold, so brake_on is exactly -0.20, and the release is capped at the stock one."""
  hill = 0.4
  if coast_force is None:
    on, release = BL.BOSCH_A_BRAKE_FORCE_ON, BL.BOSCH_BRAKE_FORCE_RELEASE
  else:
    on, release = _expected_thresholds(coast_force, hill=hill)
    assert on == BL.BOSCH_A_BRAKE_FORCE_ON and release <= BL.BOSCH_BRAKE_FORCE_RELEASE
  assert on == BL.BOSCH_A_BRAKE_FORCE_ON and release <= BL.BOSCH_BRAKE_FORCE_RELEASE
  # the same thresholds seen from the edge: brake_on exactly -0.20 (strict <), brake_release no higher than -0.02
  edge = BL.BoschABrakeEdge(0.02)
  assert not edge.update(BL.BOSCH_A_BRAKE_FORCE_ON, False, True, coast_force=coast_force, hill_brake=hill)
  assert not edge.update(BL.BOSCH_A_BRAKE_FORCE_ON + 0.05, False, True, coast_force=coast_force, hill_brake=hill)
  assert edge.update(BL.BOSCH_A_BRAKE_FORCE_ON - 1e-9, False, True, coast_force=coast_force, hill_brake=hill)
  for _ in range(100):
    assert edge.update(BL.BOSCH_A_BRAKE_FORCE_ON - 0.01, False, True, coast_force=coast_force, hill_brake=hill)
  assert edge.update(release, False, True, coast_force=coast_force, hill_brake=hill)  # at the release threshold it still holds
  assert not edge.update(release + 1e-9, False, True, coast_force=coast_force, hill_brake=hill)


@pytest.mark.parametrize("request_accel,brakes", [(-0.51, True), (-0.49, False)])
def test_brake_on_floor_is_a_request_so_it_adds_the_ticks_wind_term(request_accel, brakes):
  """Here force = request + wind. With wind_force 0.25 and a coast force far below the floor, the brake must start by a request
  of -0.50: -0.51 brakes (force -0.26 <= -0.25), -0.49 does not (force -0.24)."""
  wind = 0.25
  edge = BL.BoschABrakeEdge(0.02)
  got = [edge.update(request_accel + wind, False, True, coast_force=-0.8, wind_force=wind) for _ in range(5)]
  assert any(got) is brakes


@pytest.mark.parametrize("hill,request_accel,brakes", [(0.1, -0.51, True), (0.1, -0.49, False), (-0.1, -0.45, True)])
def test_brake_on_floor_adds_a_positive_hill_term_and_never_a_negative_one(hill, request_accel, brakes):
  """force = request + hill. Uphill (+0.1) the floor force is -0.40: -0.51 brakes (force -0.41), -0.49 does not (-0.39). Downhill
  (-0.1) the floor stays at -0.50 force, so a -0.45 request (force -0.55) brakes."""
  edge = BL.BoschABrakeEdge(0.02)
  got = [edge.update(request_accel + hill, False, True, coast_force=-0.8, hill_brake=hill) for _ in range(5)]
  assert any(got) is brakes


# --- issue 8: a steady request of -0.6 at highway speed must brake even with a wrong-high learned T(32) = 0.549 ---
@pytest.mark.parametrize("v", (25.0, 30.0))
def test_steady_minus_0_6_brakes_at_highway_speed_with_wrong_high_decel(v):
  controller = make(coast=True)
  ln = controller.coast_learner
  c2 = (0.549 - 0.25) / (32.0 ** 2 - 8.0 ** 2)
  ln.load(0.25 - c2 * 64.0, c2, BCL.TRUST_SAMPLES)
  assert ln.active
  cc, cs = frame(v=v, a_ego=-REAL_DECEL)
  ticks = [controller.update(cc, cs, -0.6)[3] for _ in range(10)]
  print(f"v {v}: brake request on ticks {ticks}, accel out {controller.accel:.3f}")
  assert ticks[0]  # fires on the first tick of the steady request (no ramp in the way)
  assert controller.accel <= -0.5


def test_worst_case_brake_on_force_is_above_minus_0_55_so_a_steady_minus_0_6_never_sits_unbraked():
  """Worst case over the allowed range: T at decel_max(v) (the clamp), wind factor at its 0.6 floor, v 8..40. brake_on =
  min(-0.20, coast_force - 0.15) with coast_force = -T + wind(v) * wf. The wind term lifts it; it is about -0.545 at 20 m/s."""
  import numpy as np
  worst = 0.0
  for v in np.linspace(8.0, 40.0, 161):
    coast_force = BL.get_honda_bosch_coast_force(float(v), 0.6, BCL.decel_max(float(v)))
    worst = min(worst, min(BL.BOSCH_A_BRAKE_FORCE_ON, coast_force - BL.BOSCH_A_COAST_BRAKE_MARGIN))
  print(f"worst brake_on force {worst:.3f}")
  assert worst > -0.55


# --- wiring: the controller hands the brake edge exactly the terms it added into the pedal force ---
@pytest.mark.parametrize("identity", [CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_CRV_5G])
@pytest.mark.parametrize("pitch", [0.04, -0.04])
def test_the_controller_passes_the_edge_the_wind_and_hill_terms_it_added_to_the_pedal_force(identity, pitch, monkeypatch):
  seen = []
  real = BL.BoschABrakeEdge.update

  def spy(self, gas_pedal_force, stopping, long_active, coast_force=None, wind_force=0.0, hill_brake=0.0, accel=0.0):
    seen.append((gas_pedal_force, coast_force, wind_force, hill_brake))
    return real(self, gas_pedal_force, stopping, long_active, coast_force, wind_force, hill_brake, accel)

  monkeypatch.setattr(BL.BoschABrakeEdge, "update", spy)
  monkeypatch.setattr(BL, "STEADY_GAS_CARS", frozenset())  # the learned path; the CR-V 5G's own path is in test_bosch_steady_gas.py
  controller = make(identity=identity, pitch=pitch)
  cc, cs = frame()
  for request in (-0.3, -0.45, -0.8):
    n = len(seen)
    accel, _, force, _ = controller.update(cc, cs, request)
    assert len(seen) == n + 1
    got_force, coast_force, wind, hill = seen[-1]
    hill_expected = math.sin(pitch) * ACCELERATION_DUE_TO_GRAVITY
    assert coast_force is not None  # the coast band is live in this test
    assert hill == pytest.approx(hill_expected) and abs(hill) > 0.3
    assert wind > 0.0  # a real wind term at 15 m/s, so a dropped term cannot pass by being zero
    assert wind == pytest.approx(BL.get_honda_bosch_wind_brake_mps2(V) * (
      controller.civic_learner.windfactor if controller.civic_learner is not None else controller.bosch_wind_factor))
    # the force the edge saw is request + hill + wind, and the two terms it was given are exactly the two added into it
    assert got_force == pytest.approx(force) and got_force == pytest.approx(accel + hill + wind)


@pytest.mark.parametrize("hill", [0.0, 0.4, -0.4])
@pytest.mark.parametrize("wind", [0.0, 0.3])
def test_with_no_coast_force_the_wind_and_hill_terms_do_not_move_the_thresholds(hill, wind):
  def run(w, h):
    edge = BL.BoschABrakeEdge(0.02)
    out = []
    for i in range(300):  # a falling then rising force: on, hold, release, ramp
      f = -0.8 * math.sin(i / 300 * math.pi)
      out.append((edge.update(f, False, True, coast_force=None, wind_force=w, hill_brake=h), edge.limit_gas(100.0)))
    return out
  assert run(wind, hill) == run(0.0, 0.0)
  edge = BL.BoschABrakeEdge(0.02)
  assert not edge.update(BL.BOSCH_A_BRAKE_FORCE_ON, False, True, wind_force=wind, hill_brake=hill)
  assert edge.update(BL.BOSCH_A_BRAKE_FORCE_ON - 1e-9, False, True, wind_force=wind, hill_brake=hill)
