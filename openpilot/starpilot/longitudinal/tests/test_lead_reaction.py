"""Gas cap behind a lead (lead_reaction.py): eases the gas in time, never brakes, never changes a braking request."""
from types import SimpleNamespace

import pytest

from openpilot.starpilot.longitudinal import lead_reaction as lr
from openpilot.starpilot.longitudinal.lead_reaction import (GAS_FLOOR, LaneChangeBrake, Launch, LeavingLead, PlanSmoothness, TurnedOff, brake_need,
                                                               close_s, closing_speed, expected_gain, gas_cap, gentle_brake)

T_FOLLOW = 1.25
V = 20.0
ON_TIME = T_FOLLOW * V + 6.0  # m, the following distance at V


def lead(d, v, present=True, a=0.0):
  return SimpleNamespace(present=present, dRel=d, vLead=v, aLeadK=a)


NONE = lead(0.0, 0.0, present=False)


def cap(target, leads, v_ego=V, signal=False):
  return gas_cap(leads, target, v_ego, T_FOLLOW, signal)


def test_no_gas_at_the_leads_speed_and_distance():
  assert cap(0.6, (lead(ON_TIME, V), NONE)) == pytest.approx(0.0)


def test_faster_than_the_lead_only_coasts():
  assert cap(0.6, (lead(ON_TIME, V - 3.0), NONE)) == pytest.approx(GAS_FLOOR)


def test_lead_pulling_away_or_far_keeps_gas():
  assert cap(0.6, (lead(ON_TIME, V + 5.0), NONE)) == pytest.approx(0.6)
  assert cap(0.6, (lead(ON_TIME + 110.0, V), NONE)) == pytest.approx(0.6)


@pytest.mark.parametrize("target", [-3.5, -1.0, -0.3, GAS_FLOOR])
@pytest.mark.parametrize("v_lead", [0.0, 15.0, 30.0])
def test_braking_requests_are_untouched(target, v_lead):
  assert cap(target, (lead(15.0, v_lead), NONE)) == target


def test_never_raises_the_target():
  for d in (5.0, 30.0, 90.0):
    for v_lead in (0.0, 10.0, 20.0, 35.0):
      for target in (-1.0, 0.0, 0.3, 1.5):
        assert cap(target, (lead(d, v_lead), NONE)) <= target


def test_most_limiting_lead_wins():
  assert cap(0.6, (lead(ON_TIME, V + 5.0), lead(ON_TIME, V))) == pytest.approx(0.0)


def test_off_without_a_lead_in_stop_and_go_and_while_signaling():
  slow = (lead(ON_TIME, V - 3.0), NONE)
  assert cap(0.6, (NONE, NONE)) == 0.6
  assert cap(0.6, slow, signal=True) == 0.6
  assert gas_cap((lead(10.0, 5.0), NONE), 0.6, 8.0, T_FOLLOW) == 0.6


def test_fades_in_with_speed():
  got = [gas_cap((lead(5.0, v), NONE), 0.6, v, T_FOLLOW) for v in (8.0, 9.0, 10.0, 11.0, 12.0)]
  assert got == sorted(got, reverse=True) and got[0] == 0.6 and got[-1] <= 0.0


def test_bad_readings_are_ignored():
  assert cap(0.6, (lead(float("nan"), V), lead(30.0, float("inf")))) == 0.6


def settled(leads, v_ego=V, **kw):
  p = PlanSmoothness()
  for _ in range(400):
    p.update(leads, v_ego, **kw)
  return p


def test_smooth_only_while_little_braking_is_needed():
  calm = (lead(ON_TIME, V), NONE)
  assert settled(calm).factor == pytest.approx(lr.SMOOTH_FACTOR)
  for braking in (lead(ON_TIME, V, a=-3.0), lead(ON_TIME, V - 8.0), lead(12.0, V)):
    p = settled(calm)
    assert p.update((braking, NONE), V) == 0.0  # within one cycle
    p = settled(calm)
    assert p.update((lead(ON_TIME, V), braking), V) == 0.0  # the second lead counts too
  assert settled(calm).update(calm[:1], V, camera_v=V - 8.0) == 0.0  # so does a slower speed from the camera


def test_smoothness_comes_back_slowly_and_is_off_without_a_lead_at_low_speed_and_on_reset():
  calm, p = (lead(ON_TIME, V), NONE), PlanSmoothness()
  assert p.update(calm, V) == pytest.approx(lr.SMOOTH_RISE * p.dt)
  assert settled((NONE, NONE)).factor == 0.0
  assert settled((lead(20.0, 7.0), NONE), v_ego=7.0).factor == 0.0
  assert settled(calm).update(calm, V, reset=True) == 0.0
  assert settled(calm).update((lead(float("nan"), V), NONE), V) == 0.0


def test_need_grows_with_closing_lead_braking_and_a_short_gap():
  base = brake_need(lead(40.0, V - 3.0), V)
  assert brake_need(lead(40.0, V + 3.0), V) == 0.0
  assert brake_need(lead(40.0, V - 5.0), V) > base
  assert brake_need(lead(40.0, V - 3.0, a=-1.0), V) > base
  assert brake_need(lead(25.0, V - 3.0), V) > base


def ease(target, leads, v_ego=V, camera_v=None):
  return gentle_brake(leads, target, v_ego, T_FOLLOW, camera_v)


def test_a_slightly_short_gap_opens_gently():
  out = ease(-0.6, (lead(ON_TIME - 3.0, V), NONE))
  assert out == pytest.approx(-3.0 / lr.EASE_CLOSE_S / lr.EASE_TAU_S)
  assert ease(-0.01, (lead(ON_TIME - 3.0, V), NONE)) == -0.01  # never more braking than asked


@pytest.mark.parametrize("leads", [
  (lead(ON_TIME, V, a=-2.0), NONE), (lead(ON_TIME, V - 6.0), NONE), (lead(14.0, V), NONE), (lead(ON_TIME, V), lead(ON_TIME, V - 6.0)),
  (lead(float("nan"), V), NONE), (lead(ON_TIME, 0.0), NONE)])
def test_real_braking_is_untouched(leads):
  for target in (-0.3, -1.0, -3.5):
    assert ease(target, leads) == target


def test_gentle_brake_never_brakes_harder_and_never_adds_gas():
  for d in range(5, 120, 5):
    for v_lead in range(0, 36, 3):
      for a in (-3.0, -1.0, 0.0, 1.0):
        for target in (-3.5, -1.0, -0.2, 0.4):
          out = ease(target, (lead(float(d), float(v_lead), a=a), NONE))
          assert target <= out <= max(target, 0.0)


def test_a_slower_camera_speed_and_stop_and_go_keep_the_planners_braking():
  calm = (lead(ON_TIME - 3.0, V), NONE)
  assert ease(-0.6, calm, camera_v=V - 6.0) == -0.6
  assert ease(-0.6, (lead(16.0, 8.0), NONE), v_ego=8.0) == -0.6
  assert ease(-0.6, (NONE, NONE)) == -0.6


def test_not_smoother_behind_a_lead_that_pulls_away():
  assert settled((lead(ON_TIME, V + 4.0), NONE)).factor == 0.0
  assert settled((lead(ON_TIME, V + 1.0, a=2.0), NONE)).factor == 0.0
  assert settled((lead(ON_TIME, V + 1.0), NONE)).factor == pytest.approx(lr.SMOOTH_FACTOR)


def camera(d, v_from, v_to, prob=0.9):
  """A model lead that goes from v_from to v_to in 2 s and keeps that speed; relative to its own first speed only."""
  return SimpleNamespace(prob=prob, x=[d + 1.52, d + 40.0, d + 90.0], v=[v_from, v_to, v_to], t=[0.0, 2.0, 4.0])


def test_gas_starts_earlier_when_the_camera_expects_the_lead_to_pull_away():
  now = lead(ON_TIME, V)
  plain = gas_cap((now, NONE), 1.0, V, T_FOLLOW)
  ahead = gas_cap((now, NONE), 1.0, V, T_FOLLOW, False, [camera(ON_TIME, V, V + 3.0)])
  assert ahead == pytest.approx(plain + lr.GAS_LOOK_SHARE * 3.0 / lr.GAS_TAU_S)
  # a drop is left to the planner's own forecast, and the gain is limited
  assert expected_gain(now, [camera(ON_TIME, V, V - 3.0)], 0) == 0.0
  assert expected_gain(now, [camera(ON_TIME, V, V + 30.0)], 0) == lr.GAS_LOOK_MAX


@pytest.mark.parametrize("models", [
  [], [camera(ON_TIME, V, V + 3.0, prob=0.3)], [camera(ON_TIME + 30.0, V, V + 3.0)], [camera(float("nan"), V, V + 3.0)],
  [camera(ON_TIME, V, float("nan"))], [SimpleNamespace(prob=0.9, x=[], v=[], t=[])], [SimpleNamespace(prob=float("nan"), x=[ON_TIME], v=[V, V], t=[0., 2.])]])
def test_an_unusable_forecast_adds_nothing(models):
  assert expected_gain(lead(ON_TIME, V), models, 0) == 0.0
  assert expected_gain(NONE, [camera(ON_TIME, V, V + 3.0)], 0) == 0.0


def test_launch_lasts_from_a_stop_until_the_car_has_caught_up():
  launch = Launch()
  far, caught = (lead(ON_TIME + 30.0, V), NONE), (lead(ON_TIME, V), NONE)
  assert not launch.update(far, V, T_FOLLOW)              # only a stop starts it
  assert launch.update((lead(4.0, 1.0), NONE), 0.0, T_FOLLOW)
  assert launch.update((lead(8.0, 9.0), NONE), 6.0, T_FOLLOW)  # close, but still speeding up
  assert launch.update(far, V, T_FOLLOW)
  assert launch.update((lead(ON_TIME, V + 2.0), NONE), V, T_FOLLOW)  # the lead still pulls away
  assert not launch.update(caught, V, T_FOLLOW)
  assert not launch.update(far, V, T_FOLLOW)
  assert launch.update(caught, 1.0, T_FOLLOW)
  assert all(launch.update((NONE, NONE), 8.0, T_FOLLOW) for _ in range(20)) and launch.update(far, 8.0, T_FOLLOW)  # a short dropout
  assert not [launch.update((NONE, NONE), 8.0, T_FOLLOW) for _ in range(50)][-1]
  assert not launch.update(far, 8.0, T_FOLLOW)
  assert launch.update(caught, 1.0, T_FOLLOW) and not launch.update(caught, 1.0, T_FOLLOW, reset=True)


FAST = 27.7  # m/s, 62 mph


def radar(d, v, a=0.0, track=23):
  return SimpleNamespace(present=True, dRel=d, vLead=v, aLeadK=a, radarTrackId=track)


def change(first, target=-0.7, seconds=1.0, v_ego=FAST, before=None, second=NONE, camera_v=None, camera_d=None):
  """The target after `seconds` of a lane change that starts behind `before` (default: the same car)."""
  rule = LaneChangeBrake()
  assert rule.update((before or first, NONE), target, v_ego, False) == target
  for _ in range(round(seconds / lr.DT_MDL)):
    out = rule.update((first, second), target, v_ego, True, camera_v, camera_d)
  return out


def test_no_braking_for_the_gap_to_the_car_being_left():
  """Route 2f 26:19: 35 m behind a car 5 mph slower, 0.7 m/s^2 of braking while changing lanes."""
  assert change(radar(35.0, 25.2)) == pytest.approx(0.0)


def test_outside_a_lane_change_nothing_is_changed():
  rule = LaneChangeBrake()
  for target in (-3.5, -0.7, 0.0, 0.8):
    assert rule.update((radar(35.0, 25.2), NONE), target, FAST, False) == target
    assert rule.update((NONE, NONE), target, FAST, False) == target


def test_lane_change_rule_never_brakes_harder_and_never_adds_gas():
  for d in (12.0, 20.0, 35.0, 60.0):
    for v_lead in (5.0, 20.0, 27.0, 32.0):
      for a in (-4.0, -1.0, 0.0):
        for target in (-3.5, -1.0, -0.2, 0.0, 0.5):
          out = change(radar(d, v_lead, a), target)
          assert target <= out <= max(target, 0.0)


@pytest.mark.parametrize("first", [
  radar(35.0, 15.0),        # closing fast
  radar(35.0, 25.2, -1.5),  # braking hard
  radar(15.0, 26.0),        # too close
])
def test_real_braking_stays_in_a_lane_change(first):
  assert change(first, -2.0) == -2.0


def test_another_car_gets_the_planners_own_braking():
  old = radar(35.0, 25.2)
  assert change(radar(35.0, 25.2, track=7), before=old) == -0.7                     # another track
  assert change(radar(50.0, 25.2), before=old) == -0.7                              # the range jumps
  assert change(old, before=NONE) == -0.7                                           # nobody ahead when it started
  assert change(old, second=radar(60.0, 25.2, track=7)) == -0.7                     # a second car


def test_a_car_that_was_lost_does_not_come_back_in_the_same_change():
  rule, old = LaneChangeBrake(), radar(35.0, 25.2)
  rule.update((old, NONE), -0.7, FAST, False)
  assert rule.update((old, NONE), -0.7, FAST, True) > -0.7
  rule.update((NONE, NONE), -0.7, FAST, True)
  assert rule.update((old, NONE), -0.7, FAST, True) == -0.7


def test_a_long_change_and_low_speed_keep_the_planners_braking():
  assert change(radar(35.0, 25.2), seconds=lr.CHANGE_MAX_S + 0.2) == -0.7
  assert change(radar(12.0, 7.0), v_ego=8.0) == -0.7


def test_camera_past_the_old_car_allows_more_but_not_everything():
  near = radar(28.0, 23.9, -0.6)
  assert change(near, -0.9, 3.5) == -0.9
  assert change(near, -0.9, 3.5, camera_v=FAST, camera_d=60.0) > -0.6
  assert change(near, -0.9, 0.2, camera_v=FAST, camera_d=60.0) == change(near, -0.9, 0.2, camera_v=FAST)  # not from a short glitch
  assert change(radar(22.0, 15.0, -0.6), -3.0, 3.5, camera_v=FAST, camera_d=60.0) == -3.0


def test_bad_readings_keep_the_planners_braking():
  assert change(radar(35.0, float("nan"))) == -0.7
  assert change(radar(float("nan"), 25.2)) == -0.7


def test_a_slightly_long_gap_is_closed_more_gently_than_a_long_one():
  assert close_s(-5.0) == close_s(0.0) == close_s(10.0) == 40.0 and close_s(25.0) == close_s(80.0) == 25.0
  speeds = [s / close_s(s) for s in range(0, 81)]
  assert all(b > a for a, b in zip(speeds, speeds[1:], strict=False))  # a longer gap is never closed more slowly


def test_a_far_too_long_gap_closes_faster_and_a_small_one_as_before():
  assert all(closing_speed(float(s)) == pytest.approx(s / close_s(s)) for s in range(-20, 11))
  assert closing_speed(25.0) > 1.4 > 25.0 / close_s(25.0)
  assert closing_speed(28.0) <= lr.GAS_GLIDE[2]
  speeds = [closing_speed(float(s)) for s in range(-20, 81)]
  assert all(b > a or b == lr.GAS_GLIDE[2] for a, b in zip(speeds, speeds[1:], strict=False))


def test_closing_can_be_taken_back_without_the_brake():
  spare, faster, dt = 28.0, closing_speed(28.0), 0.05
  while spare > lr.GAS_GLIDE[1] + 2.0:  # follow the rule down as the gap closes
    spare -= faster * dt
    step = closing_speed(spare) - faster
    assert step / dt > -1.2 * lr.GAS_GLIDE[0]
    faster += step


def test_a_far_too_long_gap_allows_more_gas_behind_a_steady_lead():
  room = lr.STOP_M + T_FOLLOW * V
  small, large = (cap(1.0, (lead(room + s, V), NONE)) for s in (8.0, 25.0))
  assert small == pytest.approx(8.0 / close_s(8.0) / lr.GAS_TAU_S)
  assert large > 1.3 * 25.0 / close_s(25.0) / lr.GAS_TAU_S


SLOW = 5.0  # m/s, 11 mph


def turn(first, target=-0.36, model=0.6, seconds=0.4, v_ego=SLOW, prob=0.3, camera_d=40.0, second=NONE, rule=None, reset=False):
  """The target after `seconds` with the camera no longer on the car the radar reports."""
  rule = rule or TurnedOff()
  for _ in range(round(seconds / lr.DT_MDL)):
    out = rule.update((first, second), target, model, v_ego, prob, camera_d, reset)
  return out


def test_no_braking_for_a_car_that_has_turned_off():
  """Route 32 61:42: 10 m behind a car that turns right at 9 mph; the camera is past it, the radar keeps it for another second."""
  rule, gone = TurnedOff(), radar(10.0, 4.0)
  assert turn(gone, rule=rule) == pytest.approx(0.0) and rule.active and rule.quick_gas
  assert turn(gone, prob=0.95, camera_d=20.0) == pytest.approx(0.0)  # the camera is on another car, farther away
  assert turn(NONE, target=0.8, seconds=1.0, rule=rule) == 0.8 and not rule.active and rule.quick_gas
  assert turn(NONE, target=0.8, seconds=lr.TURN_GAS_S, rule=rule) == 0.8 and not rule.quick_gas


def test_a_car_the_camera_still_sees_keeps_the_planners_braking():
  assert turn(radar(10.0, 4.0), prob=0.95, camera_d=10.5) == -0.36
  assert turn(radar(10.0, 4.0), prob=None, camera_d=None) == -0.36
  assert turn(radar(10.0, 4.0), seconds=0.1) == -0.36  # not from a short glitch


def test_turned_off_never_brakes_harder_and_never_adds_gas():
  for d in (4.0, 8.0, 12.0, 24.0):
    for v_lead in (0.0, 3.0, 5.0, 9.0):
      for a in (-4.0, -1.0, 0.0):
        for target in (-3.5, -1.0, -0.2, 0.0, 0.5):
          out = turn(radar(d, v_lead, a), target)
          assert target <= out <= max(target, 0.0)


@pytest.mark.parametrize("first", [radar(12.0, 0.0), radar(10.0, 4.0, -3.0), radar(5.0, 2.0)])
def test_real_braking_stays_when_the_camera_loses_a_car(first):
  """Stopped, braking hard, or very near: it may still be there."""
  assert turn(first, -2.0, v_ego=8.0) == -2.0


def test_turned_off_is_for_a_near_car_at_low_speed_for_a_short_time():
  gone = radar(10.0, 4.0)
  assert turn(radar(40.0, 4.0), camera_d=90.0) == -0.36
  assert turn(radar(20.0, 17.0), v_ego=17.0) == -0.36
  assert turn(gone, v_ego=2.0) == -0.36
  assert turn(gone, seconds=lr.TURN_SEEN_S + lr.TURN_MAX_S + 0.1) == -0.36
  assert turn(gone, model=-0.5) == -0.36   # the driving model wants to brake too
  assert turn(gone, reset=True) == -0.36
  assert turn(radar(10.0, float("nan"))) == -0.36
  assert turn(gone, second=radar(12.0, 0.0, track=7), target=-2.0, v_ego=8.0) == -2.0  # another car stands there


def test_the_upstream_planner_uses_the_turned_off_rule_on_the_lead_candidate():
  import inspect
  from openpilot.starpilot.longitudinal.upstream import planner
  src = inspect.getsource(planner.LongitudinalPlanner.update)
  assert src.index('self.lane_change_brake.update(') < src.index('self.turned_off.update(') < src.index('candidates = [')
  assert 'turned_off=self.turned_off.quick_gas' in src


def slide(speed, target, model=0.4, seconds=2.0, v_ego=10.0, d=22.0, v_lead=5.5, a_lead=-1.5, prob=0.99, ahead=20.0, camera_v=None, path=0.0,
          start=0.0, second=NONE, rule=None):
  """The rule after `seconds` with the lead moving sideways at `speed` m/s and the camera on a car `ahead` m farther."""
  rule, out = rule or LeavingLead(), target
  for i in range(round(seconds / lr.DT_MDL)):
    first = SimpleNamespace(present=True, dRel=d, vLead=v_lead, aLeadK=a_lead, vRel=v_lead - v_ego,
                            yRel=-(start + speed * i * lr.DT_MDL + path), radarTrackId=7)
    out = rule.update((first, second), target, model, v_ego, path, prob, d + ahead, v_ego if camera_v is None else camera_v)
  return rule, out


def test_a_braking_car_that_slides_out_of_our_path_needs_no_hard_braking():
  """Route 37 17:31: 22 m behind a car that brakes for its turn; TurnedOff gives up because it brakes, the camera and the radar both see it go."""
  for side in (-1.0, 1.0):
    rule, out = slide(0.8 * side, -1.5, seconds=1.2)
    assert rule.active and rule.quick_gas and out > -0.3


def test_leaving_needs_both_the_camera_and_the_radar():
  assert slide(0.0, -1.5)[1] == -1.5                             # not moving sideways: the camera may have lost it
  assert slide(0.8, -1.5, ahead=0.5)[1] == -1.5                  # the camera still has it
  assert slide(0.0, -1.5, start=1.2)[1] == -1.5                  # off the middle, but not moving
  assert slide(-0.8, -1.5, start=2.0, seconds=1.5)[1] == -1.5    # moving in, not out
  assert slide(0.35, -1.5, seconds=2.0)[1] == -1.5               # wandering in its lane
  assert slide(0.0, -1.5, path=3.0)[1] == -1.5                   # only our path bends


def test_leaving_never_goes_past_the_planner_or_the_model():
  for d in (6.0, 12.0, 22.0, 45.0):
    for a_lead in (-4.0, -1.0, 0.0):
      for target in (-3.5, -1.0, 0.0, 0.6):
        for model in (-1.0, 0.0, 0.5):
          out = slide(0.8, target, model=model, d=d, a_lead=a_lead, seconds=1.2)[1]
          assert target <= out <= max(target, 0.0, model)


def test_leaving_keeps_braking_when_there_is_no_room_or_another_car():
  assert slide(0.8, -3.0, d=7.0, a_lead=-4.0, seconds=1.0)[1] < -2.0
  assert slide(0.8, -1.5, camera_v=2.0, ahead=8.0, seconds=1.2)[1] == -1.5  # the next car is slow
  other = SimpleNamespace(present=True, dRel=40.0, vLead=5.0, aLeadK=0.0, vRel=-5.0, yRel=0.0, radarTrackId=9)
  assert slide(0.8, -1.5, second=other, seconds=1.2)[1] == -1.5


def test_leaving_ends_for_a_car_the_radar_keeps():
  rule, out = slide(0.8, -1.5, seconds=1.2)
  rule, out = slide(0.0, -1.5, start=1.0, seconds=lr.LEAVE_LEFT_S[1] + lr.LEAVE_LATE_S, rule=rule)
  assert out == -1.5 and not rule.active


def test_highway_gas_needs_a_comfortable_gap():
  near = slide(1.0, -0.8, v_ego=24.0, v_lead=23.0, a_lead=0.0, d=22.0, seconds=1.2)
  far = slide(1.0, -0.8, v_ego=24.0, v_lead=24.0, a_lead=0.0, d=35.0, seconds=1.2)
  assert near[0].active and not near[0].free and near[1] <= 0.0
  assert far[0].free and far[1] == pytest.approx(0.4)


def test_a_highway_car_that_brakes_hard_keeps_the_planners_braking():
  """With the camera blind a car that wobbles in its lane looks like one that leaves; at speed its hard braking ends the rule (made-up crashes)."""
  easy = {'v_ego': 27.0, 'v_lead': 24.0, 'd': 45.0, 'ahead': 30.0, 'prob': 0.0, 'seconds': 1.2}
  assert slide(0.8, -1.0, a_lead=0.0, **easy)[0].active
  rule, out = slide(0.8, -3.5, a_lead=-4.0, **easy)
  assert out == -3.5 and not rule.active
