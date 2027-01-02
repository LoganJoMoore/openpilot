"""Faster Lead Reaction: the speed difference to the lead added to the lead candidate."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.common.params import Params
from openpilot.starpilot.longitudinal import lead_response as lr
from openpilot.starpilot.longitudinal.upstream import mpc
from openpilot.starpilot.ui.feature_settings_owner import FeatureSettingsOwner
from openpilot.starpilot.ui.feature_settings_state import FeatureSettingsRequest, row_change

V, T = 30., 1.45
GAP = T * V + lr.STOP_M


def lead(d=GAP, v=V, a=0., present=True):
  return SimpleNamespace(present=present, dRel=d, vLead=v, aLeadK=a)


def added(*leads, reduction=1., v=V, target=0., **kwargs):
  owner = lr.LeadResponse()
  owner.reduction = reduction
  return owner.update(leads, target, v, T, T, **kwargs) - target


@pytest.mark.parametrize('follow', [1.25, 1.45, 1.75])
def test_gain_grows_with_the_setting(follow):
  gains = [lr.gain(r, follow) for r in np.linspace(0., 1., 101)]
  assert gains[0] == 0. and np.all(np.diff(gains) > 0.) and np.max(np.diff(gains)) < .01
  assert lr.gain(2., follow) == gains[-1]


def test_gain_is_set_for_the_planners_personalities():
  assert [time for time, _ in lr.GAIN] == [mpc.get_T_FOLLOW(p) for p in (0, 1, 2)]


def test_off_or_not_allowed_changes_nothing():
  slow = lead(v=V - 5.)
  assert added(slow, reduction=0.) == 0. and added(slow, allowed=False) == 0.
  assert added() == 0. and added(lead(v=V - 5., present=False), None) == 0.


def test_no_change_behind_a_steady_lead():
  for d in (10., GAP, 200.):
    assert added(lead(d=d)) == 0.


@pytest.mark.parametrize('v', [3., 10., 20., 35.])
def test_works_at_every_speed(v):
  gap = T * v + lr.STOP_M
  assert added(lead(d=gap, v=v + 2.), v=v) > .1
  assert added(lead(d=T * (v - 2.) + lr.STOP_M, v=v - 2.), v=v) < -.1


def test_braking_is_only_ever_added_to_for_a_slower_lead():
  for d in np.linspace(1., 300., 60):
    for dv in np.linspace(0., 30., 31):
      assert -lr.MAX_ADD <= added(lead(d=d, v=V - dv), target=-2.) <= 0.


def test_no_extra_gas_when_close_or_behind_a_braking_lead():
  faster = T * (V + 2.) + lr.STOP_M
  assert added(lead(d=faster, v=V + 2.)) > .2
  assert added(lead(d=.55 * faster, v=V + 2.)) == 0.
  assert added(lead(d=faster, v=V + 2., a=-1.)) == 0.


def test_a_far_lead_is_left_to_the_planner():
  assert added(lead(d=200., v=V - 15.)) == 0.
  values = [added(lead(d=d, v=V - 10.)) for d in np.linspace(GAP, 200., 1000)]
  assert np.max(np.abs(np.diff(values))) < .02


def test_a_wide_gap_may_still_be_closed():
  assert added(lead(d=GAP + 15., v=V - 1.)) == 0.
  assert added(lead(d=GAP, v=V - 1.)) < 0.


def test_two_leads_use_the_nearest_for_gas_and_the_worst_for_braking():
  quick, slow = lead(d=T * (V + 2.) + lr.STOP_M, v=V + 2.), lead(d=GAP + 10., v=V - 6.)
  assert added(quick, lead(d=250., v=V)) == pytest.approx(added(quick)) and added(quick) > 0.
  assert added(quick, slow) == added(slow, quick) == pytest.approx(added(slow)) and added(slow) < 0.


def test_only_braking_is_added_in_an_emergency_or_a_stop():
  slow, quick = lead(v=V - 5.), lead(d=T * (V + 2.) + lr.STOP_M, v=V + 2.)
  assert added(slow, gas=False) == added(slow) < 0.
  assert added(quick, gas=False) == 0. < added(quick)


def test_bad_values_change_nothing():
  for bad in (math.nan, math.inf):
    assert added(lead(d=bad)) == 0. and added(lead(v=bad)) == 0. and added(lead(a=bad)) == 0. and added(lead(v=25.), v=bad) == 0.


def test_saved_value(tmp_path):
  params = Params(str(tmp_path))
  path = params.get_param_path(lr.KEY)
  assert lr.read_reduction(params) == lr.DEFAULT == 0.
  for raw, expected in ((b'0.01', .01), (b'1.0', 1.), (b'1.01', 0.), (b'-0.1', 0.), (b'nan', 0.), (b'x', 0.), (b'', 0.)):
    with open(path, 'wb') as f:
      f.write(raw)
    assert lr.read_reduction(params) == expected
  with open(path, 'wb') as f:
    f.write(b'0.5')
  params.put_bool('SafeMode', True, block=True)
  assert lr.read_reduction(params) == 0.


@pytest.mark.parametrize('starpilot_planner', [False, True])
def test_setting_row(tmp_path, starpilot_planner):
  params = Params(str(tmp_path))
  params.put_bool('UseStarPilotLongitudinalPlanner', starpilot_planner, block=True)
  owner = FeatureSettingsOwner(params, lambda group: group != 'parked_preferences', vehicle_fingerprint=lambda: 'TEST_CAR')

  def row():
    state = owner.snapshot('profiles', parked=False, system_long=True, lateral_context=False, metric=False, configure_while_driving=True)
    return next(r for r in state.rows if r.key == lr.KEY)

  current = row()
  assert current.available is not starpilot_planner
  assert (float(current.value), current.minimum, current.maximum, current.step, current.unit) == (0., 0., 1., .01, 's')
  if starpilot_planner:
    return
  for step in range(1, 101):  # every 0.01 s from 0.00 to 1.00
    assert owner.apply(row_change(row(), 1))
    assert lr.read_reduction(params) == pytest.approx(step / 100)
  assert row_change(row(), 1) is None
  assert not owner.apply(FeatureSettingsRequest(lr.KEY, row().source, '1.01', vehicle_fingerprint='TEST_CAR'))
