"""Coast to Lower Speeds on the upstream planner: a lower set speed or speed limit is reached by coasting, not braking.
The MPC solve is replaced by a clear road; everything else is the real planner."""
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openpilot.common.constants import CV
from openpilot.starpilot.longitudinal.cruise_ceiling import CruiseCeiling
from openpilot.starpilot.longitudinal.downhill_coast import DownhillCoast, ROLL_KEY, ROLL_MIN_DECEL, RollDown
from openpilot.starpilot.longitudinal.tests.test_cruise_ceiling import ACTIVE
from openpilot.starpilot.longitudinal.tests.test_downhill_coast_upstream import FIT, free_roll, new_planner, pitch
from openpilot.starpilot.longitudinal.upstream import planner, plannerd
from openpilot.starpilot.longitudinal.set_speed_assist.tests.test_planner_hook import make_frame

MPH = CV.MPH_TO_MS
HIGH, LOW = 78 * MPH, 68 * MPH  # route 1d at 27.6 min: set speed 78 -> 68 mph braked at -1.2 m/s^2


def roll(enabled=True, fit=FIT):
  owner = RollDown()
  owner.enabled, owner.fit = enabled, fit
  return owner


def sample(owner, *, target=LOW, speed=HIGH, grade=0., allowed=True):
  return owner.update(allowed=allowed, target=target, speed=speed, pitch=pitch(grade))


def test_floor_is_the_free_rolling_accel_while_above_the_target():
  assert sample(roll()) == pytest.approx(free_roll(HIGH, 0.))
  assert sample(roll(), grade=-.03) == pytest.approx(free_roll(HIGH, -.03))  # uphill coasts down faster
  assert sample(roll(), grade=.05) == pytest.approx(-ROLL_MIN_DECEL)  # downhill still slows
  assert sample(roll(fit=None)) == pytest.approx(planner.get_coast_accel(0.))


@pytest.mark.parametrize('change', [{'enabled': False}, {'allowed': False}, {'target': HIGH}, {'target': HIGH + 1.}, {'target': 4.},
                                    {'speed': math.nan}, {'grade': math.nan}, {'grade': .5}])
def test_ordinary_cruise_otherwise(change):
  change = dict(change)
  owner = roll(enabled=change.pop('enabled', True))
  assert sample(owner, **change) is None
  assert not owner.active


def test_refresh_reads_the_setting_and_safe_mode(tmp_path):
  params = SimpleNamespace(get_param_path=lambda key: tmp_path / key)
  owner = RollDown()
  owner.refresh(params)
  assert owner.enabled  # default on: an absent key is on
  (tmp_path / ROLL_KEY).write_bytes(b'0')
  owner.refresh(params)
  assert not owner.enabled
  (tmp_path / ROLL_KEY).write_bytes(b'1')
  owner.refresh(params)
  assert owner.enabled
  (tmp_path / 'SafeMode').write_bytes(b'1')
  owner.refresh(params)
  assert not owner.enabled


def step(owner, tick, *, speed, set_speed, grade=0., a_model=.3, change=None, ceiling=None):
  sm, _ = make_frame(tick, a_desired=a_model)
  sm['carState'].vEgo = speed
  sm['carState'].vCruise = set_speed / CV.KPH_TO_MS
  sm['carControl'].orientationNED = [0., pitch(grade), 0.]
  sm['selfdriveState'].experimentalMode = True
  if change is not None:
    change(sm)
  owner.update(sm, cruise_ceiling=ceiling)
  return float(owner.output_a_target)


def drive(enabled, *, seconds=45., set_speed=LOW, ceiling_mps=None, grade=0., **kwargs):
  """Cruise at HIGH, then the target drops; the car does exactly what the plan asks. Returns speeds and targets."""
  speed, speeds, targets = HIGH, [], []
  owner = new_planner(0., speed)
  owner.roll_down.enabled, owner.roll_down.fit = enabled, FIT
  for tick in range(1, int(seconds / .05)):
    lowered = tick > 20
    ceiling = CruiseCeiling(ceiling_mps, ACTIVE) if ceiling_mps is not None and lowered else None
    target = step(owner, tick, speed=speed, set_speed=set_speed if lowered and ceiling is None else HIGH, grade=grade,
                  ceiling=ceiling, **kwargs)
    speed += target * .05
    speeds.append(speed)
    targets.append(target)
  return speeds, targets, owner


def test_lower_set_speed_brakes_hard_without_it():
  speeds, targets, _ = drive(False)
  assert min(targets) < -1.


@pytest.mark.parametrize('how', ['set speed', 'speed limit'])
def test_lower_target_is_reached_by_coasting(how):
  speeds, targets, _ = drive(True, ceiling_mps=LOW if how == 'speed limit' else None)
  assert min(targets) >= free_roll(HIGH, 0.) - .02  # never harder than the car slows with no pedals
  assert abs(speeds[-1] - LOW) < 1. * MPH
  assert targets[-1] > -.1  # settled: the ordinary cruise response near the target is gentler than the coast floor


def test_downhill_still_slows_to_the_target():
  speeds, targets, _ = drive(True, seconds=90., grade=.05)
  assert min(targets) >= -ROLL_MIN_DECEL - .02
  assert abs(speeds[-1] - LOW) < 1. * MPH


def test_model_braking_still_wins():
  _, targets, owner = drive(True, seconds=3., a_model=-1.5)
  assert owner.roll_down.active
  assert targets[-1] == pytest.approx(-1.5, abs=.05)


@pytest.mark.parametrize('case', ['model-stop', 'force-decel', 'gas', 'brake', 'stale', 'no-pitch'])
def test_ordinary_cruise_when_not_allowed(case):
  if case == 'model-stop':
    def change(sm): sm['modelV2'].action.shouldStop = True
  elif case == 'force-decel':
    def change(sm): sm['controlsState'].forceDecel = True
  elif case in ('gas', 'brake'):
    def change(sm): setattr(sm['carState'], case + 'Pressed', True)
  elif case == 'stale':
    def change(sm): sm.all_checks = lambda services=None: services is None
  elif case == 'no-pitch':
    def change(sm): sm['carControl'].orientationNED = []
  normal, coasting = new_planner(0., HIGH), new_planner(0., HIGH)
  coasting.roll_down.enabled, coasting.roll_down.fit = True, FIT
  for tick in range(1, 40):
    kwargs = dict(speed=HIGH, set_speed=LOW, change=change)
    assert step(coasting, tick, **kwargs) == step(normal, tick, **kwargs)
    assert coasting.a_cruise == normal.a_cruise
  assert not coasting.roll_down.active


@pytest.mark.parametrize('available', [True, False])
def test_upstream_process_refreshes_the_setting(available, monkeypatch, tmp_path):
  (tmp_path / ROLL_KEY).write_bytes(b'1')
  cp = SimpleNamespace(brand='test', openpilotLongitudinalControl=available, passive=False, dashcamOnly=False, notCar=False)
  owner = SimpleNamespace(downhill_coast=DownhillCoast(), roll_down=RollDown())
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
  assert owner.roll_down.enabled is available
