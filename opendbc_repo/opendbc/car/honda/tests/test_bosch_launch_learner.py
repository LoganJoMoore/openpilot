"""LaunchGainLearner (the gain used inside the Smooth Launch window): clamps, step direction, excluded launches, persistence.

Static / synthetic tests. Nothing here is road evidence.
"""

import pytest

from opendbc.car.honda.bosch_launch import GAIN_MAX, GAIN_MIN, GAIN_STEP, LAUNCH_FACTOR, LaunchGainLearner, clamp_gain
from opendbc.car.honda.tests.test_bosch_coast_learner import FakeParams
from opendbc.car.honda.tests.test_bosch_launch import cc_cs, make
from opendbc.car.honda import bosch_longitudinal as BL


def run_launch(controller, req, a_ego, ticks=75, gas_at=None, cancel_at=None, brake_at=None, stop_at=None, standstill_ticks=5):
  """Standstill, then moving at 1.5 m/s with a constant request and achieved accel. Returns after `ticks` moving ticks."""
  controller.observe_orientation((0.0, 0.0, 0.0))
  for _ in range(standstill_ticks):
    cc, cs = cc_cs("pid", 0.0)
    controller.update(cc, cs, 0.5)
  for i in range(ticks):
    state = "stopping" if stop_at is not None and i >= stop_at else "pid"
    cc, cs = cc_cs(state, 1.5, a=a_ego, gas=gas_at is not None and i >= gas_at, brake=brake_at is not None and i >= brake_at,
                   active=not (cancel_at is not None and i >= cancel_at))
    controller.update(cc, cs, req)


def launch_controller():
  c = make(BL)
  return c


@pytest.mark.parametrize("stored,expected", [(0.5, 0.9), (2.0, 1.4), (1.25, 1.25), (float("nan"), 1.1), (float("inf"), 1.1),
                                              (None, 1.1), ("x", 1.1), (-3.0, 0.9)])
def test_load_clamps_and_defaults(stored, expected):
  learner = LaunchGainLearner()
  assert learner.gain == LAUNCH_FACTOR == 1.1
  learner.load(stored)
  assert learner.gain == pytest.approx(expected)
  assert GAIN_MIN <= learner.gain <= GAIN_MAX


def test_clamp_gain_bounds():
  assert clamp_gain(0.0) == GAIN_MIN and clamp_gain(9.0) == GAIN_MAX and clamp_gain(1.0) == 1.0


def test_under_delivering_launch_steps_up_one_step():
  c = launch_controller()
  run_launch(c, req=1.2, a_ego=0.6)
  assert c.launch_learner.gain == pytest.approx(1.1 + GAIN_STEP) and c.launch_learner.launches == 1
  assert c.launch_learner.last_error == pytest.approx(0.6)


def test_over_delivering_launch_steps_down_one_step():
  c = launch_controller()
  run_launch(c, req=0.8, a_ego=1.3)
  assert c.launch_learner.gain == pytest.approx(1.1 - GAIN_STEP) and c.launch_learner.last_error == pytest.approx(-0.5)


def test_error_inside_the_deadband_or_a_tiny_request_moves_nothing():
  c = launch_controller()
  run_launch(c, req=1.0, a_ego=0.97)
  assert c.launch_learner.gain == 1.1 and c.launch_learner.launches == 1
  c = launch_controller()
  run_launch(c, req=0.2, a_ego=-0.5)  # request below BLN.MIN_MEAN_REQUEST: no information
  assert c.launch_learner.gain == 1.1 and c.launch_learner.launches == 0


def test_gain_never_leaves_the_clamp_and_steps_are_exactly_one_step():
  c = launch_controller()
  seen = [c.launch_learner.gain]
  for _ in range(8):
    run_launch(c, req=1.2, a_ego=0.2)
    c.update(*cc_cs("pid", 0.0), 0.5)
    c.launch_window.reset()
    seen.append(c.launch_learner.gain)
  assert max(seen) == pytest.approx(GAIN_MAX) and all(GAIN_MIN <= g <= GAIN_MAX for g in seen)
  assert all(abs(b - a) < 1e-9 or abs(abs(b - a) - GAIN_STEP) < 1e-9 for a, b in zip(seen, seen[1:], strict=False))
  for _ in range(12):
    run_launch(c, req=0.8, a_ego=1.4)
    c.launch_window.reset()
  assert c.launch_learner.gain == pytest.approx(GAIN_MIN)


@pytest.mark.parametrize("kwargs", [dict(gas_at=40), dict(brake_at=40), dict(cancel_at=40), dict(stop_at=30), dict(req=-0.3, a_ego=-0.2)])
def test_excluded_launches_do_not_count(kwargs):
  c = launch_controller()
  args = dict(req=1.2, a_ego=0.2)
  args.update(kwargs)
  run_launch(c, **args)
  assert c.launch_learner.gain == 1.1 and c.launch_learner.launches == 0


def test_a_launch_the_window_never_completes_does_not_count():
  c = launch_controller()
  run_launch(c, req=1.2, a_ego=0.2, ticks=40)  # 0.8 s of motion < 1.0 s window
  assert c.launch_window.open and c.launch_learner.gain == 1.1 and c.launch_learner.launches == 0


def test_a_planner_brake_mid_window_is_a_cut_in_proxy_and_excludes_the_launch():
  c = launch_controller()
  c.observe_orientation((0.0, 0.0, 0.0))
  c.update(*cc_cs("pid", 0.0), 0.5)
  for i in range(75):
    c.update(*cc_cs("pid", 1.5, a=0.2), -0.5 if i == 30 else 1.2)
  assert c.launch_learner.launches == 0 and c.launch_learner.gain == 1.1


def test_persistence_slot_400_one_write_skip_unchanged_and_only_the_launch_key():
  from openpilot.starpilot.car.honda.longitudinal import BoschLearningParams
  params = FakeParams()
  c = launch_controller()
  c.learner_version = None
  persist = BoschLearningParams(params, c)
  run_launch(c, req=1.2, a_ego=0.6)
  assert c.launch_learner.gain == pytest.approx(1.2)
  writes_at = []
  for frame in range(18001):
    n = len(params.writes)
    persist.persist(frame)
    writes_at += [(frame, k, v) for k, v in params.writes[n:]]
  launch = [(f, v) for f, k, v in writes_at if k == "HondaLaunchGain"]
  assert [f for f, _ in launch] == [6400] and launch[0][1] == pytest.approx(1.2)  # unchanged afterwards: nothing more
  # the existing factor persistence keeps its own slot (frame % 6000 == 0) and never carries the launch gain
  other = [(f, k, v) for f, k, v in writes_at if k != "HondaLaunchGain"]
  assert all(f % 6000 == 0 for f, _, _ in other)
  assert not any(k.startswith("HondaCoast") for _, k, _ in other)
  # 400 is one second clear of the last coast slot (300) and not on the factor write (0)
  assert 400 - 300 >= 100 and 400 % 6000 != 0


def test_persistence_round_trip_and_bad_stored_values():
  from openpilot.starpilot.car.honda.longitudinal import BoschLearningParams

  def loaded(store):
    c = launch_controller()
    c.learner_version = None
    BoschLearningParams(FakeParams(store), c)
    return c.launch_learner.gain
  assert loaded({"HondaLaunchGain": 1.3}) == pytest.approx(1.3)
  assert loaded({"HondaLaunchGain": 7.0}) == pytest.approx(1.4)
  assert loaded({"HondaLaunchGain": 0.1}) == pytest.approx(0.9)
  assert loaded({"HondaLaunchGain": "nan"}) == 1.1
  assert loaded({}) == 1.1  # unregistered key (stale artifact)


def test_the_gain_never_touches_the_gas_wind_or_coast_state():
  c = launch_controller()
  c.set_coast(True)
  before_coast = c.coast_learner.state()
  run_launch(c, req=1.2, a_ego=0.6)
  assert c.launch_learner.gain != 1.1
  assert c.coast_learner.state() == before_coast
  # the gas learner's factors are its own: they are not the launch gain and moved only through its own update
  assert c.civic_learner.raw_gasfactor != c.launch_learner.gain
  c2 = launch_controller()
  c2.set_coast(True)
  c2.launch_learner.gain = 1.4  # a different launch gain must not change what the gas learner learns afterwards
  c3 = launch_controller()
  c3.set_coast(True)
  c3.launch_learner.gain = 0.9
  for ctl in (c2, c3):
    ctl.launch_learner.update = lambda *a, **k: False  # hold the gain: isolate the gas learner
    ctl.observe_orientation((0.0, 0.0, 0.0))
    for _ in range(300):  # outside the window: moving at 5 m/s, the window cannot open
      ctl.update(*cc_cs("pid", 5.0, a=0.2), 0.8)
  assert (c2.civic_learner.raw_gasfactor, c2.civic_learner.raw_windfactor) == (c3.civic_learner.raw_gasfactor, c3.civic_learner.raw_windfactor)
