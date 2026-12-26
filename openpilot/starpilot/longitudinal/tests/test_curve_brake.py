"""Curve braking and the Accel Boost cut toward curves (curve_brake.py, route 31 7:11)."""
import inspect
import math
from types import SimpleNamespace as NS

import pytest

from openpilot.starpilot.longitudinal import curve_brake as C
from openpilot.starpilot.longitudinal.curve_brake import CurveBrake, curve_need, plan_lat

T = [10.0 * (i / 32) ** 2 for i in range(33)]


def model(v, radius=math.inf, start_m=0.0, sign=1.0):
  xs = [v * t for t in T]
  return NS(position=NS(x=xs, t=T), velocity=NS(x=[v] * 33), orientationRate=NS(z=[sign * v / radius if x >= start_m else 0.0 for x in xs]))


def need(m, v, roll=0.0):
  return curve_need(m.position.x, m.velocity.x, m.orientationRate.z, m.position.t, v, roll)


def settle(cb, target, m, v, roll=0.0):
  for _ in range(60):  # 3 s, past the averaging and the build-up limit
    out = cb.limit(target, m, v, roll, False)
  return out


def test_straight_road_and_easy_curve_are_untouched():
  for m, v in ((model(30.0), 30.0), (model(30.0, radius=450.0), 30.0), (model(18.0, radius=150.0), 18.0)):
    assert need(m, v) == 0.0
    assert settle(CurveBrake(True), 0.4, m, v) == 0.4


def test_sharp_curve_brakes_enough_to_make_it():
  v, radius, start = 18.5, 55.0, 60.0  # 41 mph toward a curve good for about 26 mph
  out = settle(CurveBrake(True), -0.1, model(v, radius, start), v)
  assert -C.MAX_BRAKE <= out < -1.0
  speed_there = math.sqrt(v ** 2 + 2 * out * (start - v * C.DELAY_S))
  assert speed_there ** 2 / radius < 3.0  # the steering limit; the plan's points are ~8 m apart here, so not exactly CURVE_LAT


def test_nearer_curve_needs_more_and_brake_is_bounded():
  v = 18.5
  needs = [need(model(v, 55.0, d), v) for d in (90.0, 70.0, 50.0)]
  assert needs == sorted(needs)
  assert settle(CurveBrake(True), 0.0, model(v, 15.0, 20.0), v) == pytest.approx(-C.MAX_BRAKE)


def test_same_left_and_right_and_bank_helps_only_its_own_side():
  v = 18.5
  assert need(model(v, 55.0, 60.0, 1.0), v) == pytest.approx(need(model(v, 55.0, 60.0, -1.0), v))
  assert need(model(v, 55.0, 60.0, 1.0), v, roll=0.03) < need(model(v, 55.0, 60.0, 1.0), v) < need(model(v, 55.0, 60.0, -1.0), v, roll=0.03)


def test_never_lets_off_a_harder_brake():
  v = 18.5
  assert settle(CurveBrake(True), -3.4, model(v, 55.0, 60.0), v) == -3.4


def test_small_excess_in_a_fast_curve_does_not_slam():
  v = 27.0  # 60 mph, 2.8 m/s^2 in the curve already (route 28 37:08)
  assert settle(CurveBrake(True), 0.0, model(v, v ** 2 / 2.8), v) > -1.0


def test_one_bad_frame_is_ignored():
  cb, v = CurveBrake(True), 18.5
  settle(cb, 0.1, model(v), v)
  assert cb.limit(0.1, model(v, 30.0, 30.0), v, 0.0, False) == 0.1
  assert all(cb.limit(0.1, model(v), v, 0.0, False) == 0.1 for _ in range(20))


def test_brake_is_smooth_when_the_need_flickers():
  cb, v = CurveBrake(True), 18.5
  near, far = model(v, 55.0, 60.0), model(v, 55.0, 80.0)
  assert need(near, v) - need(far, v) > 0.4
  out = [cb.limit(0.0, near if i % 2 else far, v, 0.0, False) for i in range(100)]
  steps = [b - a for a, b in zip(out, out[1:], strict=False)]
  assert min(steps) >= -C.BUILD_JERK * cb.dt - 1e-9
  assert max(steps) < 0.1 and max(abs(x) for x in steps[60:]) < 0.1


def test_brake_builds_quickly_and_lets_off_gently():
  cb, v = CurveBrake(True), 18.5
  sharp = model(v, 40.0, 40.0)
  assert [cb.limit(0.0, sharp, v, 0.0, False) for _ in range(20)][-1] < -1.5  # within 1 s
  settle(cb, 0.0, sharp, v)
  out = [cb.limit(0.0, model(v), v, 0.0, False) for _ in range(60)]
  assert max(b - a for a, b in zip(out, out[1:], strict=False)) <= C.EASE_JERK * cb.dt + 1e-9
  assert out[-1] == 0.0


def test_off_at_intersection_speed_after_reset_and_on_other_cars():
  assert settle(CurveBrake(True), 0.5, model(5.5, 7.0, 5.0), 5.5) == 0.5
  sharp = model(18.5, 40.0, 40.0)
  assert settle(CurveBrake(False), 0.5, sharp, 18.5) == 0.5
  cb = CurveBrake(True)
  assert settle(cb, 0.5, sharp, 18.5) < -1.0
  assert cb.limit(0.5, sharp, 18.5, 0.0, True) == 0.5
  assert cb.limit(0.5, sharp, 18.5, 0.0, False) == 0.5  # builds again from the start


@pytest.mark.parametrize('bad', [math.nan, math.inf])
def test_bad_data_adds_no_brake_and_no_boost(bad):
  m = model(18.5, 40.0, 40.0)
  m.orientationRate.z = [bad] * 33
  cb = CurveBrake(True)
  assert settle(cb, 0.2, m, 18.5) == 0.2
  assert settle(cb, 0.2, model(18.5, 40.0, 40.0), 18.5, roll=bad) == 0.2
  assert cb.boost_share(m, 0.5, 18.5, 20.0, 0.0) == 0.0
  empty = NS(position=NS(x=[], t=[]), velocity=NS(x=[]), orientationRate=NS(z=[]))
  assert settle(cb, 0.2, empty, 18.5) == 0.2
  assert plan_lat([], [], 0.0) == math.inf


def test_boost_share():
  cb = CurveBrake(True)
  assert cb.boost_share(model(18.0), 0.4, 18.0, 25.0, 0.0) == 1.0  # clear road, speeding up
  assert cb.boost_share(model(18.0, 18.0 ** 2 / 2.1, 60.0), 0.4, 18.0, 25.0, 0.0) == 0.0  # a bend ahead
  assert cb.boost_share(model(18.0, 18.0 ** 2 / 1.1, 60.0), 0.4, 18.0, 25.0, 0.0) == 1.0  # a gentle highway bend (route 32 38:20)
  slight = model(18.0, 18.0 ** 2 / 0.7, 60.0)
  assert cb.boost_share(slight, 0.4, 18.0, 25.0, 0.0) == 1.0  # a slight bend while speeding up
  assert cb.boost_share(slight, -0.15, 18.0, 25.0, 0.0) == 0.0  # ... and while the model eases off below the set speed
  assert cb.boost_share(model(18.0), -0.15, 18.0, 25.0, 0.0) == 1.0  # easing off on a straight road
  assert cb.boost_share(slight, -0.15, 18.0, 18.2, 0.0) == 1.0  # at the set speed the cruise target is in charge
  assert CurveBrake(False).boost_share(model(18.0, 100.0), -0.5, 18.0, 25.0, 0.0) == 1.0


def test_the_upstream_planner_uses_it_after_the_coast_floor():
  from openpilot.starpilot.longitudinal.upstream import planner
  src = inspect.getsource(planner.LongitudinalPlanner.update)
  assert src.index('e2e_floor') < src.index('self.curve_brake.limit(') < src.index('candidates = [')
  assert 'self.curve_brake.boost_share(' in src
