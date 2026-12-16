"""Coast Before Braking (HondaBoschCoast): brake-edge thresholds with the coast force, and the gas <-> coast hysteresis.

The hysteresis is the replay variant D_M10 (docs/replays/2026-12-09-coast-replay.md). Static tests only; nothing here is road evidence.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.honda import bosch_longitudinal as BL
from opendbc.car.honda.bosch_longitudinal import (BOSCH_A_BRAKE_FORCE_ON, BOSCH_A_BRAKE_HOLD_ESCAPE, BOSCH_A_BRAKE_MIN_HOLD_S,
                                                  BOSCH_A_COAST_BRAKE_MARGIN, BOSCH_A_COAST_RELEASE_MARGIN,
                                                  BOSCH_A_COAST_RESUME_MARGIN, BOSCH_A_LAUNCH_GAS_RAMP_S,
                                                  BOSCH_A_RELEASE_GAS_RAMP_S, BOSCH_BRAKE_FORCE_RELEASE, BoschABrakeEdge,
                                                  BoschLongitudinal, get_honda_bosch_coast_force)
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, CarControllerParams

MIN_GAS = CarControllerParams.BOSCH_GAS_LOOKUP_BP[0]


def make(identity=CAR.HONDA_CIVIC_BOSCH, coast=True, trusted=True):
  cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
  controller = BoschLongitudinal(cp, CarControllerParams(cp))
  controller.set_coast(coast)
  if trusted and controller.coast_learner is not None:  # coast is off until the car's own learner is trusted
    from opendbc.car.honda import bosch_coast_learner as BCL
    controller.coast_learner.load(BCL.DEFAULT_C0, BCL.DEFAULT_C2, BCL.TRUST_SAMPLES)
  return controller


def step(controller, f, v, gas=100.0, stopping=False, active=True, pedal=False):
  """One call of the braking decision with a given pedal force and a nonzero gas command; returns braking."""
  controller.gas = gas
  controller.accel = 0.0
  return controller._update_braking(f, stopping, active, v, pedal)


def cforce(controller, v):
  return get_honda_bosch_coast_force(v, controller.civic_learner.windfactor if controller.civic_learner else controller.bosch_wind_factor,
                                    controller._coast_decel(v))


class Before:
  """The brake edge exactly as it was before the coast change (frozen copy of BoschABrakeEdge.update)."""
  def __init__(self, dt):
    self.dt = dt
    self.reset()

  def reset(self):
    self.braking, self.hold_s, self.release_s, self.stopping = False, 0.0, math.inf, False
    self.ramp_s = BL.BOSCH_A_RELEASE_GAS_RAMP_S

  def update(self, f, stopping, long_active, accel=0.0):
    if not long_active:
      self.reset()
      return False
    was_braking, was_stopping = self.braking, self.stopping
    self.stopping = stopping
    if stopping:
      self.braking = True
    elif self.braking:
      held = self.hold_s < BOSCH_A_BRAKE_MIN_HOLD_S and f <= BOSCH_A_BRAKE_HOLD_ESCAPE
      self.braking = held or (accel <= 0.0 and f <= BOSCH_BRAKE_FORCE_RELEASE)
    else:
      self.braking = accel <= 0.0 and f < BOSCH_A_BRAKE_FORCE_ON
    if self.braking:
      self.hold_s = self.hold_s + self.dt if was_braking else 0.0
      self.release_s = math.inf
    elif was_braking:
      self.release_s = 0.0
      self.ramp_s = BOSCH_A_LAUNCH_GAS_RAMP_S if was_stopping else BOSCH_A_RELEASE_GAS_RAMP_S
    else:
      self.release_s += self.dt
    return self.braking

  def limit_gas(self, gas):
    if self.braking or self.release_s >= self.ramp_s or gas <= BL.BOSCH_A_RELEASE_GAS_START:
      return gas
    return BL.BOSCH_A_RELEASE_GAS_START + (gas - BL.BOSCH_A_RELEASE_GAS_START) * self.release_s / self.ramp_s


@pytest.mark.parametrize("identity", (CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_CRV_5G, CAR.HONDA_ACCORD))
def test_switch_off_matches_the_code_before_the_change_over_a_swept_grid(identity):
  rng = np.random.default_rng(7)
  for _ in range(1):
    controller = make(identity, coast=False)
    old = Before(0.02)
    n = 40000
    v = np.clip(20.0 + np.cumsum(rng.normal(0.0, 0.08, n)), 0.0, 36.0)
    f = 1.0 * np.sin(np.linspace(0.0, 90.0 * np.pi, n)) - 0.2 + rng.normal(0.0, 0.1, n)
    for i in range(n):
      stopping, active, pedal = 900 <= i % 2500 < 960, not (1500 <= i % 3100 < 1530), (2000 <= i % 4000 < 2040)
      gas = float(rng.uniform(0.0, 1600.0))
      controller.gas = gas
      accel = float(rng.uniform(-1.0, 0.5))
      controller.accel = accel
      got = controller._update_braking(float(f[i]), stopping, active, float(v[i]), pedal)
      want = old.update(float(f[i]), stopping, active, accel)
      assert got == want
      assert controller.gas == old.limit_gas(gas)
      assert (controller.brake_edge.hold_s, controller.brake_edge.release_s, controller.brake_edge.ramp_s) == \
             (old.hold_s, old.release_s, old.ramp_s)
      assert not controller.coast_in and not controller.coast_withhold


def test_switch_off_full_update_never_withholds_or_freezes():
  controller = make(coast=False)
  cc = structs.CarControl(longActive=True)
  cc.actuators.longControlState = "pid"
  cs = SimpleNamespace(out=SimpleNamespace(vEgo=15.0, aEgo=0.0, gasPressed=False, brakePressed=False))
  for accel in (-0.3, -0.1, -0.25, 0.2, -0.6):
    controller.update(cc, cs, accel)
    assert not controller.coast_in and not controller.coast_withhold


def test_brake_edge_without_a_coast_force_is_unchanged_and_with_one_moves_both_thresholds():
  edge = BoschABrakeEdge(0.02)
  assert edge.update(-0.2001, False, True)  # old on threshold -0.20
  edge = BoschABrakeEdge(0.02)
  assert not edge.update(-0.2, False, True)
  c = -0.10
  on = min(BOSCH_A_BRAKE_FORCE_ON, c - BOSCH_A_COAST_BRAKE_MARGIN)
  off = min(BOSCH_BRAKE_FORCE_RELEASE, c - BOSCH_A_COAST_RELEASE_MARGIN)
  assert (on, off) == (pytest.approx(-0.25), pytest.approx(-0.13))
  edge = BoschABrakeEdge(0.02)
  assert not edge.update(on, False, True, c)       # at the threshold: not below it
  assert edge.update(on - 1e-9, False, True, c)    # just below: brake
  while edge.hold_s < BOSCH_A_BRAKE_MIN_HOLD_S:               # let the minimum hold run out
    assert edge.update(on - 0.1, False, True, c)
  assert edge.update(off, False, True, c)          # at off: still braking
  assert not edge.update(off + 1e-9, False, True, c)  # above off: released


@pytest.mark.parametrize("v", (8.0, 12.0, 20.0, 31.0))
def test_brake_on_and_release_thresholds_of_the_controller(v):
  controller = make()
  c = cforce(controller, v)
  on = min(BOSCH_A_BRAKE_FORCE_ON, c - BOSCH_A_COAST_BRAKE_MARGIN)
  off = min(BOSCH_BRAKE_FORCE_RELEASE, c - BOSCH_A_COAST_RELEASE_MARGIN)
  assert not step(controller, on, v)
  assert step(controller, on - 1e-9, v)
  for _ in range(int(BOSCH_A_BRAKE_MIN_HOLD_S / 0.02) + 3):  # minimum hold (edge dt is 2 control frames)
    step(controller, on - 0.2, v)
  assert step(controller, off, v)
  assert not step(controller, off + 1e-9, v)


def test_coast_force_matches_the_frozen_table():
  assert BL.BOSCH_A_COAST_BP == [8, 12, 16, 20, 24, 28, 32]
  assert BL.BOSCH_A_COAST_DECEL == [0.214, 0.218, 0.225, 0.233, 0.242, 0.254, 0.268]
  for v, d in zip(BL.BOSCH_A_COAST_BP, BL.BOSCH_A_COAST_DECEL, strict=True):
    assert get_honda_bosch_coast_force(v, 1.0) == pytest.approx(-d + BL.get_honda_bosch_wind_brake_mps2(v))
    assert get_honda_bosch_coast_force(v, 0.0) == pytest.approx(-d)
  assert get_honda_bosch_coast_force(40.0, 1.0) == pytest.approx(-0.268 + BL.get_honda_bosch_wind_brake_mps2(40.0))


@pytest.mark.parametrize("v", (8.5, 15.0, 27.0))
def test_coast_entry_and_exit_at_the_exact_thresholds(v, monkeypatch):
  # the post-dwell exit thresholds; the dwell itself (2026-12-13) is tested in test_bosch_coast_dwell.py
  monkeypatch.setattr(BL, "BOSCH_A_COAST_DWELL_S", 0.0)
  controller = make()
  c = cforce(controller, v)
  # gas on (force above the table floor): no coast
  assert not step(controller, MIN_GAS + 1e-9, v) and not controller.coast_in and not controller.coast_withhold
  # force at the floor: gas is off, coast starts, nothing to withhold yet
  assert not step(controller, MIN_GAS, v) and controller.coast_in and not controller.coast_withhold
  # inside the band the gas stays withheld, up to and including coast_force + margin
  top = c + BOSCH_A_COAST_RESUME_MARGIN
  assert top > MIN_GAS
  for f in (MIN_GAS + 1e-9, (MIN_GAS + top) / 2.0, top):
    assert not step(controller, f, v)
    assert controller.coast_in and controller.coast_withhold, f
  # just above the band: gas resumes
  assert not step(controller, top + 1e-9, v)
  assert not controller.coast_in and not controller.coast_withhold
  # and does not re-enter coast until the force reaches the floor again
  assert not step(controller, top - 0.05, v) and not controller.coast_in and not controller.coast_withhold
  step(controller, MIN_GAS, v)
  assert controller.coast_in


def test_zero_gas_value_also_starts_coast_and_braking_ends_it():
  controller = make()
  step(controller, -0.3, 15.0, gas=0.0)
  assert controller.coast_in and not controller.coast_withhold
  step(controller, MIN_GAS + 0.01, 15.0)
  assert controller.coast_in and controller.coast_withhold
  assert step(controller, -1.0, 15.0)  # brake request
  assert not controller.coast_in and not controller.coast_withhold


@pytest.mark.parametrize("kwargs", ({"stopping": True}, {"active": False}, {"pedal": True}))
def test_coast_state_clears_on_stopping_inactive_or_pedal(kwargs):
  controller = make()
  step(controller, MIN_GAS, 15.0)
  assert controller.coast_in
  step(controller, MIN_GAS, 15.0, **kwargs)
  assert not controller.coast_in and not controller.coast_withhold


def test_below_8_mps_nothing_changes_even_with_the_switch_on():
  for v in (0.0, 3.0, 7.999, 8.0):
    on, off = make(), make(coast=False)
    old = Before(0.02)
    rng = np.random.default_rng(3)
    for f in rng.uniform(-1.0, 0.6, 500):
      accel = float(rng.uniform(-1, 0.5))
      on.accel = off.accel = accel
      gas = float(rng.uniform(0, 1600))
      on.gas = off.gas = gas
      a = on._update_braking(float(f), False, True, v)
      b = off._update_braking(float(f), False, True, v)
      if v < 8.0:
        assert a == b == old.update(float(f), False, True, accel)
        assert on.gas == off.gas
        assert not on.coast_in and not on.coast_withhold
    # exactly 8.0: the brake edge uses the coast thresholds, the hysteresis (v > 8) stays off
    if v == 8.0:
      assert not on.coast_in


def test_a_request_below_minus_0_8_brakes_immediately_on_level_road():
  for v in (8.0, 12.0, 20.0, 30.0):
    controller = make()
    cc = structs.CarControl(longActive=True)
    cc.actuators.longControlState = "pid"
    cs = SimpleNamespace(out=SimpleNamespace(vEgo=v, aEgo=0.0, gasPressed=False, brakePressed=False))
    controller.observe_orientation((0.0, 0.0, 0.0))
    _, _, f, braking = controller.update(cc, cs, -0.81)
    assert braking, (v, f)
    assert not controller.coast_in


def test_full_update_invariants_over_a_swept_request():
  controller = make()
  cc = structs.CarControl(longActive=True)
  cc.actuators.longControlState = "pid"
  controller.observe_orientation((0.0, 0.0, 0.0))
  seen_withhold = seen_coast = False
  for v in (10.0, 20.0, 30.0):
    cs = SimpleNamespace(out=SimpleNamespace(vEgo=v, aEgo=0.0, gasPressed=False, brakePressed=False))
    for accel in np.concatenate([np.linspace(0.3, -1.0, 700), np.linspace(-1.0, 0.3, 700)]):
      c = cforce(controller, v)  # the learner moves while sweeping (aEgo 0 at zero command), so read the force used this tick
      _, _, f, braking = controller.update(cc, cs, float(accel))
      c = cforce(controller, v)  # the wind factor is learned while the loop runs
      if controller.coast_withhold:
        seen_withhold = True
        assert controller.coast_in and not braking and MIN_GAS < f <= c + BL.BOSCH_A_COAST_DWELL_OVERRIDE_MARGIN  # dwell widens the band to the override margin
      if controller.coast_in and not braking:
        seen_coast = True
  assert seen_coast and seen_withhold


def test_create_acc_commands_zeroes_the_gas_only_when_coast_hold_is_set():
  from opendbc.car.honda import hondacan
  from opendbc.car.honda.values import HondaFlags
  seen = []
  packer = SimpleNamespace(make_can_msg=lambda name, bus, values: seen.append((name, dict(values))) or (name, values))
  cp = SimpleNamespace(flags=int(HondaFlags.BOSCH))

  def gas_command(**kw):
    seen.clear()
    hondacan.create_acc_commands(packer, SimpleNamespace(pt=0), True, True, -0.1, 400.0, 0, cp, gas_force=0.0, braking=False, **kw)
    return next(v for n, v in seen if n == "ACC_CONTROL")["GAS_COMMAND"]
  assert gas_command() == 400.0
  assert gas_command(coast_hold=False) == 400.0
  assert gas_command(coast_hold=True) == -30000


def test_set_coast_is_bosch_a_only_and_off_clears_state():
  accord = make(CAR.HONDA_ACCORD, coast=True)
  assert accord.brake_edge is not None and accord.coast_enabled
  controller = make()
  step(controller, MIN_GAS, 15.0)
  assert controller.coast_in
  controller.set_coast(False)
  assert not controller.coast_enabled and not controller.coast_in and not controller.coast_withhold
  nobrake = BoschLongitudinal.__new__(BoschLongitudinal)
  nobrake.brake_edge = None
  nobrake.coast_in = nobrake.coast_withhold = False
  nobrake.set_coast(True)
  assert not nobrake.coast_enabled


def test_civic_learner_is_frozen_while_coasting_and_resumes_after():
  controller = make()
  learner = controller.civic_learner
  cc = structs.CarControl(longActive=True)
  cc.actuators.longControlState = "pid"
  v = 20.0
  cs = SimpleNamespace(out=SimpleNamespace(vEgo=v, aEgo=-1.0, gasPressed=False, brakePressed=False))
  controller.observe_orientation((0.0, 0.013, 0.0))
  controller.coast_in = True
  before = (learner.raw_gasfactor, learner.raw_windfactor)
  for _ in range(300):
    controller.coast_in = True  # hold the state: the freeze is read from the previous tick
    controller.update(cc, cs, 0.3)
  assert not learner.learning
  assert (learner.raw_gasfactor, learner.raw_windfactor) == before
  controller.coast_in = False
  controller.set_coast(False)
  for _ in range(300):
    controller.update(cc, cs, 0.3)
  assert learner.learning
  assert (learner.raw_gasfactor, learner.raw_windfactor) != before
