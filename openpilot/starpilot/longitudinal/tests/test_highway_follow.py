"""Closer Highway Following: shorter following time at highway speeds only, upstream planner."""
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.starpilot.longitudinal.highway_follow import (
  DEFAULT, FADE_SPEED, KEY, MAX_REDUCTION, STANDSTILL_M, WHOLE_CUT, HighwayFollow, follow_time, read_reduction,
)
from openpilot.starpilot.longitudinal.upstream import mpc
from openpilot.starpilot.ui.feature_settings_owner import FeatureSettingsOwner
from openpilot.starpilot.ui.feature_settings_state import FeatureSettingsRequest

PERSONALITIES = {log.LongitudinalPersonality.relaxed: 1.75, log.LongitudinalPersonality.standard: 1.45, log.LongitudinalPersonality.aggressive: 1.25}


def real_gap(base, v, reduction):
  """The time gap the MPC settles at behind a steady lead."""
  return follow_time(base, v, reduction) + mpc.STOP_DISTANCE / v


def test_standstill_distance_is_the_mpcs():
  assert STANDSTILL_M == mpc.STOP_DISTANCE


@pytest.mark.parametrize('base', PERSONALITIES.values())
def test_city_speed_is_unchanged(base):
  for v in (0., 10., FADE_SPEED[0]):
    assert follow_time(base, v, MAX_REDUCTION) == base


@pytest.mark.parametrize('base', PERSONALITIES.values())
@pytest.mark.parametrize('reduction', (WHOLE_CUT, .35, .4, .45, MAX_REDUCTION))
def test_the_setting_is_the_real_gap_on_the_highway(base, reduction):
  for v in (FADE_SPEED[1], 30., 40.):
    assert real_gap(base, v, reduction) == pytest.approx(base - reduction)


@pytest.mark.parametrize('base', PERSONALITIES.values())
def test_a_higher_setting_is_always_closer_and_a_small_one_a_small_change(base):
  for v in np.linspace(FADE_SPEED[0] + .1, 45., 100):
    times = [follow_time(base, v, r) for r in np.linspace(0., MAX_REDUCTION, 51)]
    assert np.all(np.diff(times) < 0.) and np.all(np.diff(times) > -.03)


@pytest.mark.parametrize('reduction', (.15, .4, MAX_REDUCTION))
def test_no_jump_with_speed_and_never_a_tiny_gap(reduction):
  for base in PERSONALITIES.values():
    times = [follow_time(base, v, reduction) for v in np.linspace(0., 45., 4501)]
    assert np.max(np.abs(np.diff(times))) < .002
    assert min(real_gap(base, v, reduction) for v in np.linspace(1., 45., 441)) >= base - MAX_REDUCTION - 1e-9


def test_bad_values_change_nothing():
  assert follow_time(1.25, 40., 5.) == follow_time(1.25, 40., MAX_REDUCTION)  # never more than MAX_REDUCTION
  for bad in (math.nan, math.inf, -.1, 0.):
    assert follow_time(1.25, 40., bad) == 1.25
  assert follow_time(1.25, math.nan, .15) == 1.25


def test_saved_value(tmp_path):
  params = Params(str(tmp_path))
  path = params.get_param_path(KEY)
  assert read_reduction(params) == DEFAULT
  for raw, expected in ((b'0.0', 0.), (b'0.25', .25), (b'0.5', .5), (b'0.55', 0.), (b'-0.1', 0.), (b'nan', 0.), (b'x', 0.), (b'', 0.)):
    with open(path, 'wb') as f:
      f.write(raw)
    assert read_reduction(params) == expected
  with open(path, 'wb') as f:
    f.write(b'0.15')
  params.put_bool('SafeMode', True, block=True)
  assert read_reduction(params) == 0.


class Solver:
  def __init__(self, *_):
    pass

  def __getattr__(self, _):
    return lambda *a, **k: np.zeros(3) if a and len(a) == 2 and a[1] == 'x' else 0


@pytest.mark.parametrize('personality', PERSONALITIES)
@pytest.mark.parametrize(('speed', 'share'), [(15., 0.), (31., 1.)])
def test_mpc_uses_the_shorter_time(personality, speed, share):
  base = PERSONALITIES[personality]
  with patch.object(mpc, 'AcadosOcpSolverCython', Solver, create=True):
    solver = mpc.LongitudinalMpc()
  lead = SimpleNamespace(present=False)
  radar = SimpleNamespace(leadOne=lead, leadTwo=lead)
  with patch.object(solver, 'run'):
    solver.x_sol = np.zeros((mpc.N + 1, 3))
    solver.set_cur_state(speed, 0.)
    solver.update(radar, personality=personality)
    assert np.all(solver.params[:, 4] == base)
    owner = HighwayFollow()
    assert owner.mpc_args() == {}  # off until refreshed: the stock call
    owner.reduction = .4
    solver.update(radar, personality=personality, **owner.mpc_args())
    np.testing.assert_allclose(solver.params[:, 4], base - (.4 + mpc.STOP_DISTANCE / speed) * share)


@pytest.mark.parametrize('starpilot_planner', [False, True])
def test_setting_row_works_while_driving(tmp_path, starpilot_planner):
  params = Params(str(tmp_path))
  params.put_bool('UseStarPilotLongitudinalPlanner', starpilot_planner, block=True)
  owner = FeatureSettingsOwner(params, lambda group: group != 'parked_preferences', vehicle_fingerprint=lambda: 'TEST_CAR')

  def row():
    state = owner.snapshot('profiles', parked=False, system_long=True, lateral_context=False, metric=False, configure_while_driving=True)
    return next(r for r in state.rows if r.key == KEY)

  current = row()
  assert current.available is not starpilot_planner
  assert (float(current.value), current.minimum, current.maximum, current.step, current.unit) == (DEFAULT, 0., .5, .05, 's')
  if starpilot_planner:
    return
  assert owner.apply(FeatureSettingsRequest(KEY, current.source, '0.5', vehicle_fingerprint='TEST_CAR'))
  assert read_reduction(params) == .5
  assert not owner.apply(FeatureSettingsRequest(KEY, row().source, '0.55', vehicle_fingerprint='TEST_CAR'))
  assert owner.apply(FeatureSettingsRequest(KEY, row().source, '0', vehicle_fingerprint='TEST_CAR'))
  assert read_reduction(params) == 0.
