"""Road grade from accelerometer, wheel speeds and gyro (routes 0000001f and 00000022: locationd's pitch was 3-5 % off)."""
import math

import numpy as np
import pytest

from openpilot.common.transformations.orientation import rot_from_euler
from openpilot.selfdrive.locationd.road_grade import (FADE_S, GRAVITY, STALE_S, WARMUP_S, ZERO_KEY, ZERO_MAX, ZERO_SAVE_PERIOD, RoadGrade,
                                                       forward_accel, load_zero, save_zero)

V = 32.0  # m/s


def flat(_t):
  return 0.0


def hills(t):
  return 0.03 * math.sin(2 * math.pi * t / 15)


def drive(grade, t0, seconds, road, *, accel=flat, bias=0.0, locationd=0.05, sensor=True, gps=None, lag=0.0, noise=0.0, seed=0):
  """road(t): true pitch (rad); accel(t): true car acceleration; lag: aEgo delay. Returns (end, [(t, out)])."""
  rng, out = np.random.default_rng(seed), []
  n = round(seconds * 100)
  for i in range(n):
    t = t0 + i / 100
    if sensor:
      forward = accel(t) + GRAVITY * math.sin(road(t)) + bias * GRAVITY + noise * rng.standard_normal()
      grade.update(t, forward, accel(t - lag), (road(t + .005) - road(t - .005)) / .01)
    if gps is not None and i % 10 == 0:
      grade.update_gps(t, [V, 0.0, -math.sin(gps(t)) * V], 0.4, True)
    out.append((t, grade.apply(locationd, t)))
  return t0 + n / 100, out


def errors(out, road, after):
  return [abs(p - road(t)) for t, p in out if t >= after]


def test_wrong_locationd_pitch_is_not_used():
  _, out = drive(RoadGrade(), 0.0, 30.0, flat, locationd=-0.06)
  assert max(errors(out, flat, WARMUP_S + FADE_S + 0.1)) < 1e-6


def test_follows_hills_through_vibration():
  _, out = drive(RoadGrade(), 0.0, 60.0, hills, noise=0.5)
  assert max(errors(out, hills, 10.0)) < 0.012
  assert np.std([p - hills(t) for t, p in out if t > 10]) < 0.005


def test_car_acceleration_is_not_a_hill():
  accel = lambda t: 1.5 * math.sin(2 * math.pi * t / 8)  # noqa: E731
  _, out = drive(RoadGrade(), 0.0, 60.0, flat, accel=accel, lag=0.2)  # aEgo arrives late
  # unfiltered, the late aEgo alone would read as a 2.4 % hill; the 2 s fusion leaves 1.3 %
  assert max(errors(out, flat, 10.0)) < 0.0135


def test_locationd_pitch_until_warm_and_without_the_sensor():
  grade = RoadGrade()
  t, out = drive(grade, 0.0, WARMUP_S - 0.1, flat)
  assert all(p == 0.05 for _, p in out)
  t, _ = drive(grade, t, 10.0, flat)
  t, out = drive(grade, t, 5.0, flat, sensor=False)
  assert out[int(STALE_S * 100) - 5][1] == pytest.approx(0.0, abs=1e-6)
  assert out[-1][1] == 0.05
  assert max(abs(b[1] - a[1]) for a, b in zip(out, out[1:], strict=False)) < 0.0005  # fades, no step in the gas
  _, out = drive(grade, t, 10.0, flat)
  assert out[-1][1] == pytest.approx(0.0, abs=1e-6)


def test_a_noisy_sample_after_a_gap_is_not_a_step():
  grade = RoadGrade()
  t, _ = drive(grade, 0.0, 10.0, flat, locationd=0.0)
  t += STALE_S + 0.2
  grade.update(t, 2.0, 0.0, 0.0)  # 20 % if taken at face value
  assert abs(grade.apply(0.0, t)) < 1e-6
  assert not grade.healthy(t)


def test_gps_removes_a_constant_offset_and_not_hills():
  grade = RoadGrade()
  late = lambda t: hills(t - 3.0)  # noqa: E731
  _, out = drive(grade, 0.0, 900.0, hills, bias=0.01, gps=late)
  assert grade.zero == pytest.approx(0.01, abs=1.5e-3)
  assert max(errors(out, hills, 880.0)) < 0.004


def test_gps_offset_is_limited():
  grade = RoadGrade()
  drive(grade, 0.0, 1500.0, flat, gps=lambda _t: -0.08)
  assert grade.zero == ZERO_MAX


@pytest.mark.parametrize('sample', [([math.nan, 0.0, 0.0], 0.4, True), ([V, 0.0, 1.0], 1.5, True), ([V, 0.0, 1.0], 0.4, False),
                                    ([5.0, 0.0, 1.0], 0.4, True), ([V, 0.0, 10.0], 0.4, True), ([], 0.4, True), (None, 0.4, True)])
def test_bad_gps_is_ignored(sample):
  grade = RoadGrade()
  t, _ = drive(grade, 0.0, 5.0, flat)
  for i in range(3):
    grade.update_gps(t - .02 + i * .01, *sample)
  assert grade.zero == 0.0


@pytest.mark.parametrize('bad', [math.nan, math.inf, 30.0])
def test_bad_accelerometer_samples_are_ignored(bad):
  grade = RoadGrade()
  t, _ = drive(grade, 0.0, 5.0, flat)
  for i in range(100):
    grade.update(t + i / 100, bad, 0.0, 0.0)
  assert grade.sin_pitch == pytest.approx(0.0, abs=1e-9)
  assert not grade.healthy(t + 1.0)


def test_repeated_and_backward_timestamps_are_safe():
  grade = RoadGrade()
  t, _ = drive(grade, 0.0, 5.0, flat)
  grade.update(t, 0.0, 0.0, 0.0)
  grade.update(t, 5.0, 0.0, 0.0)
  assert grade.sin_pitch == pytest.approx(0.0, abs=1e-9)
  grade.update(1.0, 0.0, 0.0, 0.0)  # clock went back: warm up again
  assert not grade.healthy(1.0)
  assert grade.apply(0.05, math.nan) is not None


def test_forward_accel_uses_the_locationd_axes_and_the_calibration():
  rpy = np.array([0.0, 0.04, -0.02])
  calib_from_device = rot_from_euler(rpy).T
  car = np.array([1.2, 0.3, -9.7])
  device = calib_from_device.T @ car
  assert forward_accel([-device[2], -device[1], -device[0]], calib_from_device) == pytest.approx(1.2)
  assert math.isnan(forward_accel([], calib_from_device))


class FakeParams(dict):
  def put(self, key, value):
    self[key] = float(value)


def test_the_next_drive_starts_from_the_saved_offset():
  params, grade = FakeParams(), RoadGrade(load_zero(FakeParams()))
  t, writes = 0.0, 0
  while t < 900.0:
    t, _ = drive(grade, t, 1.0, flat, bias=-0.009, gps=flat)
    zero = grade.zero_to_save(t)
    if zero is not None:
      writes += 1
      save_zero(params, zero)
  assert 1 <= writes <= 900.0 / ZERO_SAVE_PERIOD
  assert load_zero(params) == pytest.approx(-0.009, abs=5e-4)
  _, out = drive(RoadGrade(load_zero(params)), 0.0, 10.0, flat, bias=-0.009)
  assert max(errors(out, flat, WARMUP_S + FADE_S + 0.1)) < 5e-4


@pytest.mark.parametrize('stored', [None, 0.0, 0.02, -0.03, 1.0 + ZERO_MAX + 0.001, math.nan, math.inf, b'x'])
def test_other_saved_values_are_ignored(stored):
  assert load_zero({ZERO_KEY: stored}) is None


def test_a_wrong_saved_offset_is_relearned_and_written_again():
  grade = RoadGrade(ZERO_MAX)
  t, _ = drive(grade, 0.0, 1500.0, flat, gps=flat)
  assert 0.0 <= grade.zero < 0.35 * ZERO_MAX
  assert grade.zero_to_save(t) is None  # the period starts here
  assert grade.zero_to_save(t + ZERO_SAVE_PERIOD) == grade.zero
  assert grade.zero_to_save(t + 2 * ZERO_SAVE_PERIOD + 1.0) is None  # unchanged


def test_nothing_is_saved_before_enough_gps():
  grade = RoadGrade()
  t, _ = drive(grade, 0.0, 60.0, flat, gps=flat)
  grade.zero_to_save(t)
  assert grade.zero_to_save(t + ZERO_SAVE_PERIOD + 1.0) is None


def test_storage_errors_do_not_reach_the_control_loop():
  class Broken:
    def get(self, key):
      raise OSError
    def put(self, key, value):
      raise OSError
  assert load_zero(Broken()) is None
  save_zero(Broken(), 0.01)
