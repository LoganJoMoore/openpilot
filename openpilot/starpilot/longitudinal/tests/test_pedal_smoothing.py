import math
import random
from types import SimpleNamespace as NS

import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.starpilot.longitudinal import human_following, pedal_smoothing as ps
from openpilot.starpilot.longitudinal.tests import test_bosch_a_toggles as base

CP = NS(brand='honda', carFingerprint='HONDA_CRV_5G', openpilotLongitudinalControl=True, radarUnavailable=False)


def lead(d=60., v=28., a=0., v_ego=28., present=True, **kw):
  return NS(present=present, dRel=d, vLead=v, vLeadK=v, vRel=v - v_ego, aLeadK=a, aLeadTau=1.5, yRel=0., modelProb=.9, radar=True,
            radarTrackId=1, **kw)


def command(f, target, v=28., **kw):
  return f.update(target, v, **{'lead': False, 'reset': False, **kw})


def test_gas_rise_limits_only_a_rise():
  assert ps.gas_rise(0., 1., 28., False) == pytest.approx(ps.GAS_JERK * DT_MDL)
  assert ps.gas_rise(0., 1., 28., True) == pytest.approx(ps.GAS_JERK_LOW * DT_MDL)  # turn signal
  assert ps.gas_rise(0., 1., 6., False) == pytest.approx(ps.GAS_JERK_LOW * DT_MDL)  # low speed
  assert ps.gas_rise(0., 1., 3., False) == 1.  # launch
  assert ps.gas_rise(-.3, 1., 28., False) == pytest.approx(-.25)
  assert ps.gas_rise(0., 1., 12., False, turned_off=True) == pytest.approx(ps.TURN_JERK * DT_MDL)  # a car ahead has just turned off
  assert ps.gas_rise(-.3, 1., 12., False, turned_off=True) == pytest.approx(-.3 + ps.TURN_JERK * DT_MDL)
  assert ps.gas_rise(-2., -1.9, 28., False) == -1.9  # a deep brake lets off as before
  rng = random.Random(1)
  for _ in range(5000):
    prev, target = rng.uniform(-3.5, 2.), rng.uniform(-3.5, 2.)
    out = ps.gas_rise(prev, target, rng.uniform(0., 35.), rng.random() < .3)
    assert min(prev, target) <= out <= target
    assert target > prev or out == target


def test_a_brake_request_is_never_delayed_or_reduced():
  rng = random.Random(2)
  f, target = ps.CommandFilter(), 0.
  for _ in range(40000):
    target, lead_ahead = min(max(target + rng.gauss(0., .15), -3.5), 1.5), rng.random() < .3
    out = command(f, target, rng.uniform(4., 35.), lead=lead_ahead)
    assert out <= target + ps.EASE_MAX_ABOVE + 1e-9
    if target <= ps.EASE_FLOOR or lead_ahead:
      assert out <= target + 1e-9


def test_behind_a_car_the_command_is_the_planners_own():
  f = ps.CommandFilter()
  for k in range(400):
    target = .1 + .1 * math.sin(k * DT_MDL * 2 * math.pi / 3.)
    assert command(f, target, lead=True) == target


def test_no_jump_when_a_car_appears_or_goes():
  f = ps.CommandFilter()
  command(f, 0.)
  before = command(f, .3)
  assert before < .2
  out = [command(f, .3, lead=True) for _ in range(20)]
  assert out[0] == pytest.approx(before + ps.HANDOVER_JERK * DT_MDL)
  assert max(y - x for x, y in zip(out, out[1:], strict=False)) <= ps.HANDOVER_JERK * DT_MDL + 1e-9
  assert out[-1] == .3 and command(f, .3) == pytest.approx(.3)


def test_small_wiggles_shrink_and_big_moves_pass():
  f, out = ps.CommandFilter(), []
  for k in range(400):
    out.append(command(f, .3 + .1 * math.sin(k * DT_MDL * 2 * math.pi / 3.)))
  assert max(out[200:]) - min(out[200:]) < .13  # .2 in
  f = ps.CommandFilter()
  command(f, 0.)
  assert command(f, .9) == pytest.approx(.9)
  assert command(f, -.8) == pytest.approx(-.8)
  # a steady request is reached
  for _ in range(400):
    out = command(f, .2)
  assert out == pytest.approx(.2, abs=.01)


def test_filter_passes_through_at_low_speed_and_reset():
  f = ps.CommandFilter()
  command(f, 0.)
  assert command(f, .1, 3.) == .1
  assert command(f, .2, reset=True) == .2
  assert math.isnan(command(f, math.nan))
  assert command(f, .3) == .3  # starts again


def test_no_boost_while_the_model_brakes_at_low_speed():
  owner = ps.PedalSmoothing(CP)
  assert owner.boost(-.3, -.05, 0.) == pytest.approx(-.3)
  assert owner.boost(-.1, .1, 3.) == pytest.approx(0.)  # half way
  assert owner.boost(.2, .5, 0.) == pytest.approx(.5)  # launches keep all of it
  assert owner.boost(-.3, -.05, 11.) == pytest.approx(-.05)  # at speed as before
  assert ps.PedalSmoothing(NS(**{**vars(CP), 'brand': 'toyota'})).boost(-.3, -.05, 0.) == -.05


def test_only_on_verified_bosch_a():
  on, off = ps.PedalSmoothing(CP), ps.PedalSmoothing(NS(**{**vars(CP), 'brand': 'toyota'}))
  assert on.enabled and not off.enabled
  assert off.limit_rise(0., 1., 28., False, False) == 1.
  assert off.output(.7, 28., (lead(70.),), reset=False) == .7
  assert on.limit_rise(0., 1., 28., False, False) < 1.


def test_planner_publishes_the_filtered_command_and_keeps_its_own_target():
  owner = base.upstream(base.BOSCH_A)
  seen = []
  owner.pedal_smoothing.output = lambda target, *a, **k: seen.append(target) or target - .01
  previous = []
  step = owner.bosch_a_long.step
  owner.bosch_a_long.step = lambda **k: previous.append(k['prev']) or step(**k)
  for frame in range(5):
    owner.update(base.submaster(frame))
    assert owner.a_command == pytest.approx(owner.output_a_target - .01)
    assert seen[-1] == pytest.approx(float(owner.output_a_target))
  assert previous[1:] == pytest.approx(seen[:-1])


def camera_lead(d):
  t = human_following.LEAD_T_IDXS_MODEL
  model = NS(prob=.9, x=60. + human_following.RADAR_TO_CAMERA + 25. * t, y=0. * t, v=25. + 0. * t, t=t)
  return model, NS(present=True, radar=False, radarTrackId=-1, modelProb=.9, dRel=d, yRel=0., vLead=25., vRel=-3.)


def test_camera_path_survives_a_filtered_range():
  for d, ok in ((60., True), (56., True), (66., True), (30., False)):  # tolerance is a quarter of the range
    model, l = camera_lead(d)
    path = human_following.build_trajectory(model, l, 28., 28.)
    assert (path is not None) == ok
    if ok:
      assert path[0, 0] == pytest.approx(d)
  model, l = camera_lead(60.)
  l.vRel = -3.1  # not this model frame's lead
  assert human_following.build_trajectory(model, l, 28., 28.) is None


def test_soft_launch_builds_gas_and_never_delays_a_brake():
  a, out = -.25, []
  for _ in range(30):
    a = ps.soft_launch(a, 1.4, 0.)
    out.append(a)
  assert out[0] < .4 and out[-1] == 1.4 and max(y - x for x, y in zip(out, out[1:], strict=False)) < .08
  assert ps.soft_launch(1., .1, 1.) == .1 and ps.soft_launch(0., -2., 1.) == -2. and ps.soft_launch(0., 1.4, 10.) == 1.4
