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
  return f.update(target, v, **{'lead_in_charge': False, 'closing': False, 'reset': False, **kw})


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
  for in_charge in (False, True):
    f, target = ps.CommandFilter(), 0.
    for _ in range(20000):
      target = min(max(target + rng.gauss(0., .15), -3.5), 1.5)
      out = command(f, target, rng.uniform(4., 35.), lead_in_charge=in_charge, closing=rng.random() < .2)
      assert out <= target + ps.EASE_MAX_ABOVE + 1e-9
      if target <= ps.EASE_FLOOR or in_charge:
        assert out <= target + 1e-9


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


def noisy(avg, l, v_ego=28., n=200):
  for k in range(n):
    s = lead(l.dRel, l.vLead + (.6 if k % 40 < 20 else -.6), l.aLeadK, v_ego)
    yield s, avg.update(s, v_ego)


def test_average_steadies_a_far_lead_within_its_bound():
  avg, seen = ps.LeadAverage(), []
  for raw, out in noisy(avg, lead(70.)):
    assert abs(out.vLead - raw.vLead) <= ps.AVG_MAX + 1e-9
    assert out.vRel - raw.vRel == pytest.approx(out.vLead - raw.vLead)
    assert out.dRel == raw.dRel and out.modelProb == raw.modelProb
    seen.append(out.vLead)
  assert max(seen[100:]) - min(seen[100:]) < .5  # 1.2 in


@pytest.mark.parametrize('l,v_ego', [
  (lead(33.), 28.),               # 1.2 s gap
  (lead(70., 20.), 28.),          # contact in under 9 s
  (lead(70., 28., -1.2), 28.),    # the lead brakes
  (lead(present=False), 28.),
  (lead(float('nan')), 28.),
])
def test_average_leaves_the_raw_lead_when_there_is_no_room(l, v_ego):
  avg = ps.LeadAverage()
  for raw, out in noisy(avg, lead(70.)):
    pass
  assert avg.update(l, v_ego) is l


def test_average_starts_again_on_another_car():
  avg = ps.LeadAverage()
  for _ in range(100):
    avg.update(lead(90., 30.), 28.)
  assert avg.update(lead(60., 28.), 28.).vLead == pytest.approx(28.)  # nearer car
  assert avg.update(lead(60., 23.), 24.).vLead == pytest.approx(23.)  # much slower car


def test_no_boost_while_the_model_brakes_at_low_speed():
  owner = ps.PedalSmoothing(CP)
  assert owner.boost(-.3, -.05, 0.) == pytest.approx(-.3)
  assert owner.boost(-.1, .1, 3.) == pytest.approx(0.)  # half way
  assert owner.boost(.2, .5, 0.) == pytest.approx(.5)  # launches keep all of it
  assert owner.boost(-.3, -.05, 11.) == pytest.approx(-.05)  # at speed as before
  assert ps.PedalSmoothing(NS(**{**vars(CP), 'brand': 'toyota'})).boost(-.3, -.05, 0.) == -.05


def test_only_on_verified_bosch_a():
  on, off = ps.PedalSmoothing(CP), ps.PedalSmoothing(NS(**{**vars(CP), 'brand': 'toyota'}))
  state = NS(leadOne=lead(70., 28.4), leadTwo=lead(90.))
  assert on.enabled and not off.enabled
  assert off.radar_state(state, 28.) is state
  assert off.limit_rise(0., 1., 28., False, False) == 1.
  assert off.output(.7, 28., (state.leadOne,), lead_in_charge=False, reset=False) == .7
  assert on.limit_rise(0., 1., 28., False, False) < 1.
  assert on.radar_state(state, 28.).leadTwo is state.leadTwo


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


def test_path_starts_from_the_averaged_lead():
  model, l = camera_lead(60.)
  path = human_following.build_trajectory(model, l, 28., 28., NS(dRel=60., vLead=25.8))
  assert path[0, 1] == pytest.approx(25.8)


def band(requests, l=None, v_ego=28., b=None):
  b = b or ps.HoldBand()
  return [b.update(r, v_ego, (l or lead(50.), lead(present=False)), False) for r in requests]


def test_band_holds_small_moves_and_follows_large_ones():
  assert band([0., .05, -.05, .08, -.08]) == [0.] * 5
  assert band([0., .3])[-1] == pytest.approx(.3 - ps.BAND)
  assert band([0., -.3])[-1] == pytest.approx(-.3 + ps.BAND)


@pytest.mark.parametrize('l,v_ego', [
  (lead(29.), 28.),               # 1.04 s gap: never above the request
  (lead(42., 26.5), 28.),         # 1.5 s now, but closing in on a short gap
  (lead(50., 20.), 28.),          # real braking needed
  (lead(50., 28., -3.), 28.),     # the lead brakes hard
  (lead(50.), 7.),                # stop and go
])
def test_band_never_holds_a_brake_back_when_it_counts(l, v_ego):
  for request in (-.05, -.3, -1.):
    assert band([.1, request], l, v_ego)[-1] <= request


def test_band_is_off_without_a_near_lead_for_hard_braking_and_on_reset():
  for l in (lead(present=False), lead(120.), lead(float('nan'))):
    assert band([0., .05], l)[-1] == .05
  assert band([0., -1.5])[-1] == -1.5
  b = ps.HoldBand()
  band([0.], b=b)
  assert b.update(-.05, 28., (lead(50.),), True) == -.05


def test_soft_launch_builds_gas_and_never_delays_a_brake():
  a, out = -.25, []
  for _ in range(30):
    a = ps.soft_launch(a, 1.4, 0.)
    out.append(a)
  assert out[0] < .4 and out[-1] == 1.4 and max(y - x for x, y in zip(out, out[1:], strict=False)) < .08
  assert ps.soft_launch(1., .1, 1.) == .1 and ps.soft_launch(0., -2., 1.) == -2. and ps.soft_launch(0., 1.4, 10.) == 1.4


def test_band_lets_go_on_the_side_that_leaves_the_leads_speed():
  slower, faster = lead(80., 26.5), lead(60., 29.5)
  assert band([.1, 0.], slower) == [.1, 0.]    # the car is faster: no gas held above the request ...
  assert band([-.1, 0.], slower) == [-.1, -.1]  # ... but a brake may stay
  assert band([-.1, 0.], faster) == [-.1, 0.]
  assert band([.1, 0.], faster) == [.1, .1]


def test_band_follows_a_request_back_to_the_leads_speed():
  slower, faster = lead(80., 27.4), lead(80., 28.6)  # 0.6 m/s off: well inside BAND_LEAVE
  assert band([.05, 0.], slower)[-1] == pytest.approx(0.)
  assert band([-.05, 0.], faster)[-1] == pytest.approx(0.)
  assert band([0., .05], slower)[-1] == 0. and band([0., -.05], faster)[-1] == 0.  # away from it: still held
  assert band([.05, 0.], lead(80., 27.95))[-1] == .05  # at its speed: held as before
