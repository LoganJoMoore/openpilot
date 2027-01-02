"""Coast Downhills on the upstream planner. The MPC solve is replaced by a clear road; everything else is the real planner."""
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from openpilot.common.constants import CV
from openpilot.starpilot.longitudinal.cruise_ceiling import CruiseCeiling
from openpilot.starpilot.longitudinal.downhill_coast import DownhillCoast, KEY, RollDown, SURPLUS_KEY, read_coast_fit, scaled_surplus
from openpilot.starpilot.longitudinal.set_speed_assist.controller import SetSpeedAssistController
from openpilot.starpilot.longitudinal.set_speed_assist.tests.helpers import FakeParams
from openpilot.starpilot.longitudinal.set_speed_assist.tests.test_planner_hook import CARS, car_params, make_frame
from openpilot.starpilot.longitudinal.tests.test_cruise_ceiling import ACTIVE
from openpilot.starpilot.longitudinal.dash_speed import DashSpeedRatio
from openpilot.starpilot.longitudinal.highway_follow import HighwayFollow
from openpilot.starpilot.longitudinal.lead_response import LeadResponse
from openpilot.starpilot.longitudinal.smooth_stop import SmoothStop
from openpilot.starpilot.longitudinal.upstream import mpc, planner, plannerd

MPH = CV.MPH_TO_MS
SET_SPEED = 55 * MPH
SURPLUS = 5 * MPH
ALLOWANCE = scaled_surplus(SURPLUS, SET_SPEED)  # what the setting allows at this set speed
FIT = (.325, .000237)  # a learned CR-V fit


def pitch(grade):
  return -math.atan(grade)


def free_roll(speed, grade):
  return 9.81 * math.sin(math.atan(grade)) - (FIT[0] + FIT[1] * speed ** 2)


def coast(surplus=SURPLUS, fit=FIT):
  owner = DownhillCoast()
  owner.surplus_mps, owner.fit = surplus, fit
  return owner


def sample(owner, *, speed=SET_SPEED + 1., grade=.05, set_speed=SET_SPEED, allowed=True, accel=0., limit=60.):
  return owner.update(allowed=allowed, set_speed=set_speed, speed=speed, accel=accel, pitch=pitch(grade), limit=limit, delay=.3)


def test_tracks_the_free_rolling_accel_up_to_the_allowance():
  for grade in (.02, .05, .08):
    assert sample(coast(), grade=grade) == pytest.approx(free_roll(SET_SPEED + 1., grade))
  assert sample(coast(), speed=SET_SPEED + ALLOWANCE, grade=.08) == pytest.approx(0.)
  assert sample(coast(), speed=SET_SPEED + ALLOWANCE + 1., grade=.08) == pytest.approx(-1.)
  assert sample(coast(), speed=SET_SPEED + ALLOWANCE - .1, grade=.08, accel=1.) == pytest.approx(-.2)
  assert sample(coast(), speed=SET_SPEED + 2., grade=.08, limit=SET_SPEED + 1.) == pytest.approx(-1.)


@pytest.mark.parametrize('set_mph,share', [(15, .35), (25, .35), (47.5, .675), (70, 1.), (80, 1.)])
def test_allowance_shrinks_at_lower_set_speeds(set_mph, share):
  assert scaled_surplus(10., set_mph * MPH) == pytest.approx(10. * share)
  assert scaled_surplus(0., set_mph * MPH) == 0.


def test_starts_only_on_a_descent_and_covers_the_run_out():
  owner = coast()
  assert sample(owner, grade=0.) is None
  assert sample(owner, grade=.005) is None
  assert sample(owner, speed=SET_SPEED - .1) is None
  assert sample(owner) is not None
  assert sample(owner, grade=0.) == pytest.approx(free_roll(SET_SPEED + 1., 0.))
  assert sample(owner, grade=0., speed=SET_SPEED - .1) is None
  assert sample(owner, grade=0.) is None  # back at the set speed: done until the next descent


def test_set_speed_change_or_block_ends_the_run_out():
  owner = coast()
  sample(owner)
  assert sample(owner, grade=0., set_speed=SET_SPEED - 1.) is None
  sample(owner)
  assert sample(owner, grade=0., allowed=False) is None
  assert sample(owner, grade=0.) is None


@pytest.mark.parametrize('change', [{'surplus': 0.}, {'speed': math.nan}, {'accel': math.inf}, {'grade': math.nan}, {'grade': .5},
                                    {'set_speed': 4.}, {'limit': SET_SPEED}])
def test_bad_or_out_of_range_input_is_ordinary_cruise(change):
  change = dict(change)
  assert sample(coast(change.pop('surplus', SURPLUS)), **change) is None


def test_saved_fit_is_used_only_when_trusted_and_physical(tmp_path: Path):
  params = SimpleNamespace(get_param_path=lambda key: tmp_path / key)
  def write(c0, c2, samples):
    for key, value in zip(('HondaCoastC0', 'HondaCoastC2', 'HondaCoastSamples'), (c0, c2, samples), strict=True):
      (tmp_path / key).write_bytes(str(value).encode())
  assert read_coast_fit(params) is None
  write(*FIT, 22675)
  assert read_coast_fit(params) == FIT
  for bad in ((*FIT, 199), (.01, 0., 500), (.6, .001, 500), ('nan', 0., 500), ('x', 0., 500)):
    write(*bad)
    assert read_coast_fit(params) is None
  owner = coast(fit=None)
  assert owner.free_accel(25., pitch(.08)) == pytest.approx(planner.get_coast_accel(pitch(.08)))


class Solver:
  def __init__(self, *_):
    pass
  def __getattr__(self, _):
    return lambda *a, **k: 0


def clear_road(self, *_, **__):
  self.a_solution, self.j_solution = np.full(mpc.N + 1, 2.), np.zeros(mpc.N)
  self.v_solution = self.x0[1] + 2. * np.array(mpc.T_IDXS)


def new_planner(surplus, speed):
  with patch.object(mpc, 'AcadosOcpSolverCython', Solver, create=True):
    result = planner.LongitudinalPlanner(car_params(*CARS['ioniq6']), init_v=speed)
  result.mpc.update = clear_road.__get__(result.mpc)
  result.set_speed_assist = SetSpeedAssistController(params=FakeParams(SetSpeedAssist=False), dt=.05)
  result.downhill_coast.surplus_mps, result.downhill_coast.fit = surplus, FIT
  return result


def step(owner, tick, *, speed, grade, change=None, a_model=.3, ceiling=None):
  sm, _ = make_frame(tick, a_desired=a_model)
  sm['carState'].vEgo = speed
  sm['carState'].vCruise = SET_SPEED / CV.KPH_TO_MS
  sm['carControl'].orientationNED = [0., pitch(grade), 0.]
  sm['selfdriveState'].experimentalMode = True
  if change is not None:
    change(sm)
  owner.update(sm, cruise_ceiling=ceiling)
  return float(owner.output_a_target)


def drive(surplus, grades, *, seconds=30., **kwargs):
  """The car does exactly what the plan asks; returns speeds over set (mph) and targets."""
  speed, over, targets = SET_SPEED, [], []
  owner = new_planner(surplus, speed)
  for tick in range(int(seconds / .05)):
    target = step(owner, tick + 1, speed=speed, grade=grades(tick * .05), **kwargs)
    speed += target * .05
    over.append((speed - SET_SPEED) / MPH)
    targets.append(target)
  return over, targets


def test_steep_hill_builds_speed_and_holds_the_allowance():
  over, targets = drive(SURPLUS, lambda t: .08)
  assert .8 * ALLOWANCE / MPH < max(over) <= ALLOWANCE / MPH + .1 and over[-1] > .8 * ALLOWANCE / MPH
  assert max(targets) <= free_roll(SET_SPEED, .08) + 1e-6  # gravity only, never gas
  base, _ = drive(0., lambda t: .08)
  assert max(base) < .5


def test_run_out_rolls_back_to_the_set_speed_without_a_brake_step():
  over, targets = drive(SURPLUS, lambda t: .08 if t < 15. else 0., seconds=40.)
  assert max(over) > 3.
  assert min(targets) >= free_roll(SET_SPEED + SURPLUS, 0.) - .02
  assert abs(over[-1]) < .5


@pytest.mark.parametrize('case', ['off', 'flat', 'lead', 'model-stop', 'force-decel', 'gas', 'brake', 'speed-limit', 'stale', 'no-pitch', 'curve'])
def test_ordinary_cruise_when_not_allowed(case):
  change, ceiling = None, None
  if case == 'lead':
    def change(sm): sm['radarState'].leadTwo.present = True
  elif case == 'model-stop':
    def change(sm): sm['modelV2'].action.shouldStop = True
  elif case == 'force-decel':
    def change(sm): sm['controlsState'].forceDecel = True
  elif case in ('gas', 'brake'):
    def change(sm): setattr(sm['carState'], case + 'Pressed', True)
  elif case == 'stale':
    def change(sm): sm.all_checks = lambda services=None: services is None
  elif case == 'no-pitch':
    def change(sm): sm['carControl'].orientationNED = []
  elif case == 'speed-limit':
    ceiling = CruiseCeiling(SET_SPEED - 2., ACTIVE)
  grade = 0. if case == 'flat' else .05
  speed = SET_SPEED + 1.5
  normal, coasting = new_planner(0., speed), new_planner(0. if case == 'off' else SURPLUS, speed)
  if case == 'curve':
    normal.curve_speed.update = coasting.curve_speed.update = lambda *_: -.3
  for tick in range(1, 40):
    kwargs = dict(speed=speed, grade=grade, change=change, ceiling=ceiling)
    assert step(coasting, tick, **kwargs) == step(normal, tick, **kwargs)
    assert coasting.a_cruise == normal.a_cruise


def test_model_braking_still_wins():
  owner = new_planner(SURPLUS, SET_SPEED + 1.)
  for tick in range(1, 40):
    target = step(owner, tick, speed=SET_SPEED + 1., grade=.08, a_model=-1.5)
  assert owner.downhill_coast.active
  assert target == pytest.approx(-1.5, abs=.05)


def test_higher_speed_limit_caps_the_allowance():
  owner = new_planner(SURPLUS, SET_SPEED + 2.)
  for tick in range(1, 40):
    step(owner, tick, speed=SET_SPEED + 2., grade=.08, ceiling=CruiseCeiling(SET_SPEED + 1., ACTIVE))
  assert owner.a_cruise == pytest.approx(-1., abs=.05)


@pytest.mark.parametrize('available', [True, False])
def test_upstream_process_refreshes_the_setting(available, monkeypatch, tmp_path):
  (tmp_path / KEY).write_bytes(b'1')
  (tmp_path / SURPLUS_KEY).write_bytes(b'5.0')
  cp = SimpleNamespace(brand='test', carFingerprint='TEST_CAR', openpilotLongitudinalControl=available, passive=False, dashcamOnly=False, notCar=False)
  owner = SimpleNamespace(downhill_coast=DownhillCoast(), roll_down=RollDown(), dash_speed=DashSpeedRatio(), highway_follow=HighwayFollow(),
                          smooth_stop=SmoothStop(), lead_response=LeadResponse())
  sm = Mock()
  sm.update.side_effect = InterruptedError
  for name, value in (('config_realtime_process', Mock()), ('LongitudinalPlanner', lambda *a, **k: owner), ('LaneDepartureWarning', Mock()),
                      ('feature_enabled', lambda *a: False), ('slc_transport_capable', lambda *a: False),
                      ('Params', lambda: SimpleNamespace(get=lambda *a, **k: b'', get_param_path=lambda key: str(tmp_path / key)))):
    monkeypatch.setattr(plannerd, name, value)
  monkeypatch.setattr(plannerd.messaging, 'log_from_bytes', lambda *a: cp)
  monkeypatch.setattr(plannerd.messaging, 'PubMaster', Mock())
  monkeypatch.setattr(plannerd.messaging, 'SubMaster', Mock(return_value=sm))
  monkeypatch.setattr('openpilot.starpilot.car.honda.icbm_planner.icbm_planner_active', lambda *a: False)
  monkeypatch.setattr('openpilot.starpilot.longitudinal.developer_tuning.read_tuning', lambda *a: {})
  with pytest.raises(InterruptedError):
    plannerd.main()
  assert owner.downhill_coast.surplus_mps == pytest.approx(5 * MPH if available else 0.)
