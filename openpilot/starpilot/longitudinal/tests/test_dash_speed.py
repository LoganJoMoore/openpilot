"""Match Dashboard Speed: the upstream planner holds the set speed as the dashboard shows it (route 0000001f: vEgo 3 % low)."""
import math
from types import SimpleNamespace

import pytest

from openpilot.common.constants import CV
from openpilot.starpilot.longitudinal.dash_speed import KEY, MIN_SPEED, RATIO_KEY, RATIO_MAX, DashSpeedRatio, read_enabled
from openpilot.starpilot.longitudinal.tests.test_downhill_coast_upstream import new_planner, pitch
from openpilot.starpilot.longitudinal.set_speed_assist.tests.test_planner_hook import make_frame

MPH = CV.MPH_TO_MS
RATIO = 1.0298  # route 1f: dashboard / vEgo


def tracker(enabled=True):
  owner = DashSpeedRatio(.05)
  owner.enabled = enabled
  return owner


def test_learns_the_dashboard_ratio_from_steady_driving():
  owner = tracker()
  for i in range(2000):
    v = 30. + (i % 7) * .1
    owner.update(v, round(v * RATIO / MPH) * MPH, 0.)  # the cluster shows whole mph
  assert owner.ratio == pytest.approx(RATIO, abs=.003)
  assert owner.to_planner(72 * MPH) == pytest.approx(72 * MPH / owner.ratio)


@pytest.mark.parametrize('sample', [(MIN_SPEED - 1., (MIN_SPEED - 1.) * RATIO, 0.), (30., 30. * RATIO, .5), (30., 0., 0.),
                                    (30., 30. * (RATIO_MAX + .01), 0.), (math.nan, 30., 0.), (30., math.inf, 0.)])
def test_ignores_slow_accelerating_missing_or_implausible_samples(sample):
  owner = tracker()
  for _ in range(100):
    owner.update(*sample)
  assert owner.ratio == 1. and owner.samples == 0


def test_off_is_the_old_behavior():
  owner = tracker(enabled=False)
  for _ in range(500):
    assert owner.update(30., 30. * RATIO, 0.) == 1.
  assert owner.to_planner(32.) == 32.


def test_setting_is_on_by_default(tmp_path):
  params = SimpleNamespace(get_param_path=lambda key: tmp_path / key)
  assert read_enabled(params)
  (tmp_path / KEY).write_bytes(b'0')
  assert not read_enabled(params)
  (tmp_path / KEY).write_bytes(b'1')
  (tmp_path / 'SafeMode').write_bytes(b'1')
  assert not read_enabled(params)


def hold(enabled, set_mph=72., seconds=120.):
  """Cruise with a cluster that reads RATIO above vEgo; the car does exactly what the plan asks. Returns (vEgo, dashboard)."""
  speed = 68 * MPH
  owner = new_planner(0., speed)
  owner.roll_down.enabled = False
  owner.dash_speed.enabled = enabled
  for tick in range(1, int(seconds / .05)):
    sm, _ = make_frame(tick, a_desired=2.)
    sm['carState'].vEgo, sm['carState'].vEgoCluster, sm['carState'].aEgo = speed, speed * RATIO, 0.
    sm['carState'].vCruise = set_mph * MPH / CV.KPH_TO_MS
    sm['carControl'].orientationNED = [0., pitch(0.), 0.]
    sm['modelV2'].velocity.x = [speed] * 33
    owner.update(sm)
    speed += float(owner.output_a_target) * .05
  return speed / MPH, speed * RATIO / MPH


def test_planner_holds_the_dashboard_on_the_set_speed():
  v, dash = hold(True)
  assert dash == pytest.approx(72., abs=.3)
  v_old, dash_old = hold(False)
  assert v_old == pytest.approx(72., abs=.3) and dash_old == pytest.approx(72. * RATIO, abs=.3)  # the reported gap


class SavedParams:
  def __init__(self, root):
    self.root, self.writes = root, 0

  def get_param_path(self, key):
    return self.root / key

  def put(self, key, value):
    self.writes += 1
    (self.root / key).write_text(value)


def learned():
  owner = tracker()
  owner.fingerprint = 'CRV'
  for _ in range(400):
    owner.update(30., 30. * RATIO, 0.)
  return owner


def test_next_drive_starts_with_the_saved_ratio_and_keeps_adjusting(tmp_path):
  params = SavedParams(tmp_path)
  learned().persist(params, 100.)
  owner = tracker()
  owner.restore(params, 'CRV')
  assert owner.to_planner(40. * MPH) == pytest.approx(40. * MPH / RATIO, rel=1e-4)  # before any learning, below MIN_SPEED too
  owner.update(30., 30. * 1.05, 0.)
  assert owner.ratio == pytest.approx(RATIO, abs=.0005)  # one odd sample barely moves it
  for _ in range(4000):
    owner.update(30., 30. * 1.01, 0.)
  assert owner.ratio == pytest.approx(1.01, abs=.001)


@pytest.mark.parametrize('raw', [None, b'', b'CRV:', b'CRV:nan', b'CRV:1.2', b'CRV:x', b'1.03', b'OTHER:1.03', b'\xff:1.03'])
def test_missing_bad_or_other_car_value_starts_fresh(tmp_path, raw):
  if raw is not None:
    (tmp_path / RATIO_KEY).write_bytes(raw)
  owner = tracker()
  owner.restore(SavedParams(tmp_path), 'CRV')
  assert owner.ratio == 1. and owner.samples == 0


def test_saves_only_a_warmed_changed_ratio_once_a_minute(tmp_path):
  params = SavedParams(tmp_path)
  cold = tracker()
  cold.fingerprint = 'CRV'
  cold.update(30., 30. * RATIO, 0.)
  cold.persist(params, 0.)
  assert params.writes == 0
  owner = learned()
  owner.persist(params, 0.)
  owner.persist(params, 500.)  # unchanged
  owner.ratio += .01
  owner.persist(params, 30.)   # too soon
  assert params.writes == 1
  owner.persist(params, 61.)
  assert params.writes == 2
  owner.enabled, owner.ratio = False, 1.
  owner.persist(params, 500.)
  assert params.writes == 2


def test_a_failed_save_does_not_stop_the_planner(tmp_path):
  class Broken(SavedParams):
    def put(self, key, value):
      raise KeyError(key)
  learned().persist(Broken(tmp_path), 0.)
