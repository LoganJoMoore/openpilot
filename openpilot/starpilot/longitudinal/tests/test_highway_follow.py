"""Closer Highway Following: shorter following time at highway speeds only, upstream planner."""
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.starpilot.longitudinal.highway_follow import DEFAULT, FADE_SPEED, KEY, MAX_REDUCTION, HighwayFollow, follow_time, read_reduction
from openpilot.starpilot.longitudinal.upstream import mpc
from openpilot.starpilot.ui.feature_settings_owner import FeatureSettingsOwner
from openpilot.starpilot.ui.feature_settings_state import FeatureSettingsRequest

PERSONALITIES = {log.LongitudinalPersonality.relaxed: 1.75, log.LongitudinalPersonality.standard: 1.45, log.LongitudinalPersonality.aggressive: 1.25}


@pytest.mark.parametrize('base', PERSONALITIES.values())
def test_city_speed_is_unchanged_and_highway_is_shorter(base):
  assert follow_time(base, 0., MAX_REDUCTION) == follow_time(base, FADE_SPEED[0], MAX_REDUCTION) == base
  assert follow_time(base, FADE_SPEED[1], .15) == follow_time(base, 40., .15) == pytest.approx(base - .15)
  assert follow_time(base, 40., .25) == pytest.approx(base - .25)
  assert follow_time(base, 40., MAX_REDUCTION) == pytest.approx(base - .5)


@pytest.mark.parametrize('reduction', np.linspace(.05, MAX_REDUCTION, 10))
def test_fade_never_shrinks_the_gap_in_meters_as_speed_rises(reduction):
  speeds = np.linspace(0., 45., 451)
  for base in PERSONALITIES.values():
    gaps = [v * follow_time(base, v, reduction) for v in speeds]
    assert np.all(np.diff(gaps) > -1e-9)


def test_settings_up_to_the_old_maximum_are_unchanged():
  for base in PERSONALITIES.values():
    for reduction in (.05, .1, .15, .2, .25):
      for v in np.linspace(0., 45., 451):
        share = min(1., max(0., (v - FADE_SPEED[0]) / (FADE_SPEED[1] - FADE_SPEED[0])))
        assert follow_time(base, v, reduction) == pytest.approx(base - reduction * share)


def test_no_minimum_and_bad_values_change_nothing():
  assert follow_time(1.25, 40., .5) == .75
  assert follow_time(1.45, 40., .5) == pytest.approx(.95)
  assert follow_time(1.25, 40., 5.) == .75  # never more than MAX_REDUCTION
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
    owner.reduction = .15
    solver.update(radar, personality=personality, **owner.mpc_args())
    np.testing.assert_allclose(solver.params[:, 4], base - .15 * share)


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
  assert (float(current.value), current.minimum, current.maximum, current.step, current.unit) == (.15, 0., .5, .05, 's')
  if starpilot_planner:
    return
  assert owner.apply(FeatureSettingsRequest(KEY, current.source, '0.5', vehicle_fingerprint='TEST_CAR'))
  assert read_reduction(params) == .5
  assert not owner.apply(FeatureSettingsRequest(KEY, row().source, '0.55', vehicle_fingerprint='TEST_CAR'))
  assert owner.apply(FeatureSettingsRequest(KEY, row().source, '0', vehicle_fingerprint='TEST_CAR'))
  assert read_reduction(params) == 0.
