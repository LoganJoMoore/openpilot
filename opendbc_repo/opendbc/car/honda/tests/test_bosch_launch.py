"""Smooth Launch: the launch window (Edward's #179), always on, on the Civic Bosch-A gas path.

Static tests only; nothing here is road evidence. Always on for every Bosch-A car (no switch); the Accord launch tune, when
enabled, replaces it (test_bosch_coast_launch_gating.py).
"""
from types import SimpleNamespace

import pytest

from opendbc.car import DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.honda import bosch_longitudinal as BL
from opendbc.car.honda.bosch_launch import LAUNCH_FACTOR, LAUNCH_FREEZE_S, LAUNCH_MOVE_V, LaunchWindow
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, CarControllerParams

DT = 2 * DT_CTRL


def make(module, identity=CAR.HONDA_CIVIC_BOSCH):
  cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
  return module.BoschLongitudinal(cp, CarControllerParams(cp))


def cc_cs(state, v, a=0.0, gas=False, brake=False, active=True):
  cc = structs.CarControl(longActive=active)
  cc.actuators.longControlState = state
  cs = SimpleNamespace(out=SimpleNamespace(vEgo=v, aEgo=a, gasPressed=gas, brakePressed=brake))
  return cc, cs


def test_window_exists_and_is_active_by_default_on_every_bosch_a_car():
  for identity in (CAR.HONDA_ACCORD, CAR.HONDA_CRV_5G):
    c = make(BL, identity)
    assert c.launch_window is not None and c.launch_learner is not None
  c = make(BL)
  assert c.launch_window is not None and c.launch_learner is not None  # no toggle, nothing to enable
  c.observe_orientation((0.0, 0.0, 0.0))
  cc, cs = cc_cs("pid", 0.0)
  c.update(cc, cs, 0.5)
  assert c.launch_open


def test_window_opens_at_standstill_times_one_second_from_first_motion_and_ends_normally():
  w = LaunchWindow(DT)
  assert w.update(True, True, False, 0.0) and w.open
  # standing: stays open, timer not started
  for _ in range(100):
    assert w.update(False, True, False, 0.1)
  assert w.move_s is None
  assert w.update(False, True, False, LAUNCH_MOVE_V + 0.01)  # first tick above the move speed starts the timer
  assert w.move_s == 0.0
  ticks = 0
  while w.open:
    w.update(False, True, False, 2.0)
    ticks += 1
  assert w.completed
  assert abs(ticks * DT - LAUNCH_FREEZE_S) <= DT
  assert not w.update(False, True, False, 2.0) and not w.completed  # does not reopen while moving


@pytest.mark.parametrize("stop", ["cancel", "gas", "brake"])
def test_window_aborts_without_completing(stop):
  w = LaunchWindow(DT)
  w.update(True, True, False, 0.0)
  w.update(False, True, False, 1.0)
  w.update(False, True, False, 1.0)
  assert w.open
  w.update(False, stop != "cancel", stop in ("gas", "brake"), 1.0)
  assert not w.open and not w.completed and w.move_s is None


def test_window_does_not_open_when_moving_or_with_a_pedal_or_not_active():
  for args in ((False, True, False, 5.0), (True, True, True, 0.0), (True, False, False, 0.0)):
    w = LaunchWindow(DT)
    assert not w.update(*args)


def test_launch_freezes_the_gas_learner_then_hands_back():
  c = make(BL)
  c.observe_orientation((0.0, 0.0, 0.0))
  learner = c.civic_learner
  learner.load(1.4, 1.0)
  before = (learner.raw_gasfactor, learner.raw_windfactor)
  cc, cs = cc_cs("pid", 0.0)
  c.update(cc, cs, 0.5)
  assert c.launch_open
  seen = set()
  # launch: moving at 1 m/s, achieved accel far from the request so the learner would move if it were running
  for _ in range(120):
    cc, cs = cc_cs("pid", 1.0, a=0.0)
    c.update(cc, cs, 1.2)
    seen.add(c.launch_open)
    if c.launch_open:
      assert not learner.learning  # no learning step; the learner's own slow decay toward nominal still runs
      assert learner.raw_gasfactor <= before[0] and abs(learner.raw_gasfactor - before[0]) < 1e-3
      assert learner.raw_windfactor == before[1]
  assert seen == {True, False}
  assert not c.launch_open  # window over after 1 s of motion
  for _ in range(60):  # handed back: the gas learner runs again
    cc, cs = cc_cs("pid", 3.0, a=0.0)
    c.update(cc, cs, 1.2)
  assert learner.learning


def test_launch_lookup_uses_the_fixed_factor_not_the_learned_one(monkeypatch):
  seen = []
  real = BL.gas_lookup_accel
  monkeypatch.setattr(BL, "gas_lookup_accel", lambda f, h, factor, m, *a: (seen.append(factor), real(f, h, factor, m, *a))[1])
  c = make(BL)
  c.observe_orientation((0.0, 0.0, 0.0))
  c.civic_learner.load(1.4, 1.0)
  cc, cs = cc_cs("pid", 0.0)
  c.update(cc, cs, 0.5)
  assert c.launch_open and seen[-1] == LAUNCH_FACTOR
  for _ in range(80):
    cc, cs = cc_cs("pid", 2.0)
    c.update(cc, cs, 0.5)
  assert not c.launch_open and seen[-1] != LAUNCH_FACTOR and seen[-1] == pytest.approx(c.civic_learner.gasfactor)
