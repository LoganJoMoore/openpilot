"""Rules for a lead that is being left, has turned off or is leaving (lead_reaction.py): never harder braking, real braking stays."""
from types import SimpleNamespace

import pytest

from openpilot.starpilot.longitudinal import lead_reaction as lr
from openpilot.starpilot.longitudinal.lead_reaction import LaneChangeBrake, LeavingLead, TurnedOff, brake_need

T_FOLLOW = 1.25
V = 20.0
ON_TIME = T_FOLLOW * V + 6.0  # m, the following distance at V


def lead(d, v, present=True, a=0.0):
  return SimpleNamespace(present=present, dRel=d, vLead=v, aLeadK=a)


NONE = lead(0.0, 0.0, present=False)


def test_need_grows_with_closing_lead_braking_and_a_short_gap():
  base = brake_need(lead(40.0, V - 3.0), V)
  assert brake_need(lead(40.0, V + 3.0), V) == 0.0
  assert brake_need(lead(40.0, V - 5.0), V) > base
  assert brake_need(lead(40.0, V - 3.0, a=-1.0), V) > base
  assert brake_need(lead(25.0, V - 3.0), V) > base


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
