"""GPS slope check on the pitch handed to the car (route 0000001f: pitch read 4-5 % downhill on flat or climbing road)."""
import math

import pytest

from openpilot.selfdrive.locationd.pitch_offset import (GRADE_HOLD_S, GRADE_HOLD_WIDEN, GRADE_MAX_AGE, GRADE_TOLERANCE,
                                                        GRADE_WARMUP, GpsGradeGuard)

V = 29.0  # m/s, ~65 mph


def v_ned(grade, v=V):
  return [v, 0.0, -grade * v]  # NED: down is positive, so a climb has negative vD


def feed(guard, t0, seconds, grade, *, hz=10.0, valid=True, accuracy=0.4, v=V):
  n = int(seconds * hz)
  for i in range(n):
    guard.update(t0 + i / hz, v_ned(grade, v), accuracy, valid)
  return t0 + (n - 1) / hz


def warm(grade=0.005, seconds=3.0):
  guard = GpsGradeGuard()
  return guard, feed(guard, 0.0, seconds, grade)


def grade_of(pitch):
  return math.tan(pitch)


def test_route_1f_fake_downhill_is_held_near_the_gps_grade():
  guard, t = warm(grade=0.001)  # 61:25: GPS +0.1 %, pitch -4.3 %
  out = guard.apply(math.atan(-0.043), t)
  assert grade_of(out) == pytest.approx(0.001 - GRADE_TOLERANCE)


def test_pitch_within_tolerance_and_the_uphill_side_are_unchanged():
  guard, t = warm(grade=0.02)
  for g in (0.02 - GRADE_TOLERANCE + 1e-4, 0.02, 0.02 + GRADE_TOLERANCE - 1e-4):
    assert guard.apply(math.atan(g), t) == math.atan(g)
  assert grade_of(guard.apply(math.atan(0.08), t)) == pytest.approx(0.02 + GRADE_TOLERANCE)  # too steep a climb is held too


def test_real_hill_follows_the_gps_grade():
  guard, t = warm(grade=0.0)
  t = feed(guard, t + 0.1, 5.0, -0.05)  # a real 5 % descent
  assert guard.apply(math.atan(-0.05), t) == math.atan(-0.05)


@pytest.mark.parametrize('bad', [{'valid': False}, {'accuracy': 1.5}, {'v': 5.0}])
def test_needs_warm_good_gps(bad):
  guard = GpsGradeGuard()
  t = feed(guard, 0.0, 3.0, 0.0, **bad)
  assert not guard.active(t)
  assert guard.apply(math.atan(-0.05), t) == math.atan(-0.05)


def test_warmup():
  guard = GpsGradeGuard()
  t = feed(guard, 0.0, GRADE_WARMUP - 0.2, 0.0)
  assert not guard.active(t)
  t = feed(guard, t + 0.1, 0.5, 0.0)
  assert guard.active(t)


def test_outage_holds_the_last_grade_with_a_widening_tolerance_then_lets_go():
  guard, t = warm(grade=0.004)  # 65:09: GPS lost its fix for 13 s
  for age in (0.5, 5.0, 13.0):
    tol = GRADE_TOLERANCE + GRADE_HOLD_WIDEN * max(0.0, age - GRADE_MAX_AGE)
    assert grade_of(guard.apply(math.atan(-0.05), t + age)) == pytest.approx(0.004 - tol)
  assert not guard.active(t + GRADE_HOLD_S + 0.1)
  assert guard.apply(math.atan(-0.05), t + GRADE_HOLD_S + 0.1) == math.atan(-0.05)


def test_bad_samples_during_an_outage_keep_the_held_grade_and_recovery_warms_up_again():
  guard, t_good = warm(grade=0.004)
  t = feed(guard, t_good + 0.1, 5.0, 0.0, valid=False)
  tol = GRADE_TOLERANCE + GRADE_HOLD_WIDEN * (t - t_good - GRADE_MAX_AGE)
  assert grade_of(guard.apply(math.atan(-0.05), t)) == pytest.approx(0.004 - tol)  # still held, wider
  t = feed(guard, t + 0.1, 0.5, -0.02)  # fix back, new filter not warm yet: the held grade still applies
  assert guard.apply(math.atan(-0.05), t) != math.atan(-0.05)
  t = feed(guard, t + 0.1, 2.0, -0.02)
  assert grade_of(guard.apply(math.atan(-0.05), t)) == pytest.approx(-0.02 - GRADE_TOLERANCE, abs=1e-3)


@pytest.mark.parametrize('sample', [[math.nan, 0.0, 0.0], [V, 0.0, -0.5 * V], None])
def test_bad_values_never_raise_or_count(sample):
  guard = GpsGradeGuard()
  for i in range(30):
    guard.update(i / 10, sample, 0.4, True)
  assert not guard.active(2.9)
  assert guard.apply(0.01, 2.9) == 0.01
  assert math.isnan(warm()[0].apply(math.nan, 2.9))
