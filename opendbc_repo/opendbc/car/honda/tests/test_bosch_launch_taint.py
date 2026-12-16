"""Launch learner skips ramp-capped launches. Static tests only; nothing here is road evidence.

(The source repo also compares every output against frozen copies of the controller; those copies are not ported.)
"""
import pytest

from opendbc.car import DT_CTRL
from opendbc.car.honda import bosch_longitudinal as BL
from opendbc.car.honda.bosch_launch import MEASURE_FROM_S, LaunchGainLearner, LaunchWindow
from opendbc.car.honda.tests.test_bosch_launch import cc_cs, make
from opendbc.car.honda.values import CAR

DT = 2 * DT_CTRL
GRID = [(d, a) for d in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5) for a in (0.4, 0.8, 1.3, 2.0)]
CARS = [CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_ACCORD, CAR.HONDA_CRV_5G]


def launch_outputs(module, identity, delay_s, accel_of_car, req=1.0, ticks=150, stop_ticks=30, coast=False):
  c = make(module, identity)
  c.observe_orientation((0.0, 0.0, 0.0))
  if coast:
    c.set_coast(True)
  for _ in range(stop_ticks):
    c.update(*cc_cs("stopping", 0.0), -0.5)
  v, out = 0.0, []
  for i in range(ticks):
    a = accel_of_car if i * DT >= delay_s else 0.0
    v += a * DT
    out.append(tuple(c.update(*cc_cs("pid", v, a=a), req)))
  return c, out


def test_learner_skips_a_launch_when_a_release_ramp_capped_a_measured_tick():
  def run(limited_tick):
    w, learner = LaunchWindow(DT), LaunchGainLearner()
    w.update(True, True, False, 0.0)
    i = 0
    while True:
      w.update(False, True, False, 1.0)
      learner.update(w, 1.2, 0.6, False, limited_tick is not None and i == limited_tick)
      if w.completed or (not w.open and i > 5):
        break
      i += 1
    return learner
  clean = run(None)
  assert clean.launches == 1 and clean.gain == pytest.approx(1.2)
  measured = int(MEASURE_FROM_S / DT) + 3
  skipped = run(measured)
  assert skipped.launches == 0 and skipped.gain == 1.1  # a measured tick was capped: not counted
  assert run(2).launches == 1  # capped only before the measured span: still counts


def test_slow_launch_still_counts_and_fast_motion_inside_the_ramp_is_skipped_end_to_end():
  # slow: motion starts after the 0.5 s ramp, the gas is never capped on a measured tick -> counts
  slow, _ = launch_outputs(BL, CAR.HONDA_CIVIC_BOSCH, 1.0, 0.8)
  assert slow.launch_learner.launches == 1
  # a 1 s brake-cycle ramp is still running at a measured tick when the launch window begins right after a non-stopping release
  c = make(BL, CAR.HONDA_CIVIC_BOSCH)
  c.observe_orientation((0.0, 0.0, 0.0))
  for _ in range(5):
    c.update(*cc_cs("stopping", 0.0), -0.5)
  c.brake_edge.ramp_s = BL.BOSCH_A_RELEASE_GAS_RAMP_S  # force the 1 s ramp into the window to exercise the taint end to end
  v, i = 0.0, 0
  while c.launch_learner.launches == 0 and i < 300:
    v += 0.8 * DT
    c.update(*cc_cs("pid", v, a=0.8), 1.0)
    if i == 3:
      c.brake_edge.release_s = 0.0
      c.brake_edge.ramp_s = BL.BOSCH_A_RELEASE_GAS_RAMP_S
    i += 1
  assert c.launch_learner.launches == 0  # the ramp was still capping through the measured span


def test_limited_flag_is_read_only():
  e = BL.BoschABrakeEdge(DT)
  e.update(0.5, True, True)
  e.update(0.5, False, True)
  g = e.limit_gas(200.0)
  assert e.limited and g < 200.0
  assert e.limit_gas(30.0) == 30.0 and not e.limited
