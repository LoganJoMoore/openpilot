import math
import random

import pytest

from openpilot.selfdrive.locationd.pitch_offset import (PITCH_OFFSET_KEY, PITCH_OFFSET_LIMIT, PitchOffsetLearner,
                                                        load_pitch_offset, save_pitch_offset)

G = 9.81


class FakeParams:
  def __init__(self, value=None):
    self.store = {} if value is None else {PITCH_OFFSET_KEY: value}

  def get(self, key):
    return self.store.get(key)

  def put(self, key, value):
    self.store[key] = value


def grade_profile(t, mean=0.0):
  # rolling terrain: +-4% grade with two incommensurate periods, plus an optional constant slope
  return mean + 0.04 * math.sin(2 * math.pi * t / 410.0) + 0.02 * math.sin(2 * math.pi * t / 97.0 + 1.0)


def drive(learner, hours, bias, mean_grade=0.0, hz=10.0, v=22.0, seed=1, gps_valid=True, vacc=1.5, t0=0.0):
  """Synthetic drive. Returns (corrected_pitch_errors in m/s2, final t). pitch = atan(grade) + bias + noise."""
  rng = random.Random(seed)
  t, alt, errs = t0, 100.0, []
  dt = 1.0 / hz
  for _ in range(int(hours * 3600 * hz)):
    g = grade_profile(t, mean_grade)
    alt += v * dt * g / math.sqrt(1 + g * g)
    pitch = math.atan(g) + bias + rng.gauss(0.0, 0.004)
    off = learner.update(t, pitch, v, gps_valid, alt + rng.gauss(0.0, 0.15), vacc)
    errs.append(abs(math.sin(pitch - off) * G - math.sin(math.atan(g)) * G))
    t += dt
  return errs, t


def test_learns_constant_bias_and_corrects_hill_term():
  b = -0.014
  learner = PitchOffsetLearner()
  drive(learner, 2.0, b)
  assert abs(learner.offset - b) < 0.002
  # corrected sin(pitch)*g vs sin(atan(grade))*g over a fresh hour of terrain (noise-free pitch)
  err_sum, n, t = 0.0, 0, 7200.0
  for _ in range(36000):
    g = grade_profile(t)
    err_sum += math.sin(math.atan(g) + b - learner.offset) * G - math.sin(math.atan(g)) * G
    t += 0.1
    n += 1
  assert abs(err_sum / n) < 0.02
  # sign: the bias is pitch reading LOW, offset is negative, and corrected = pitch - offset raises it
  assert learner.offset < 0


def test_zero_bias_gives_zero_offset():
  learner = PitchOffsetLearner()
  drive(learner, 2.0, 0.0)
  assert abs(learner.offset) < 0.001


def test_invalid_gps_freezes_offset():
  learner = PitchOffsetLearner(initial_offset=-0.01)
  drive(learner, 1.0, -0.025, gps_valid=False)
  assert learner.offset == -0.01
  assert learner.windows_used == 0


def test_poor_vertical_accuracy_freezes_offset():
  learner = PitchOffsetLearner(initial_offset=-0.01)
  drive(learner, 1.0, -0.025, vacc=15.0)
  assert learner.offset == -0.01


def test_clamp_holds_for_large_bias():
  # |residual| = 0.1 is rejected as an outlier window, so the offset can never leave the clamp either way
  learner = PitchOffsetLearner()
  drive(learner, 2.0, -0.1)
  assert abs(learner.offset) <= PITCH_OFFSET_LIMIT
  # a bias just inside the outlier gate but beyond the clamp saturates at the clamp
  learner = PitchOffsetLearner()
  drive(learner, 3.0, -0.045)
  assert learner.offset == pytest.approx(-PITCH_OFFSET_LIMIT, abs=1e-9)


def test_low_speed_freezes_offset():
  learner = PitchOffsetLearner(initial_offset=-0.01)
  drive(learner, 1.0, -0.025, v=2.9)
  assert learner.offset == -0.01
  assert learner.windows_used == 0


def test_sustained_real_climb_learns_nothing():
  learner = PitchOffsetLearner()
  drive(learner, 2.0, 0.0, mean_grade=0.06)
  assert abs(learner.offset) < 0.002


def test_one_hz_gps_with_jitter_converges():
  rng = random.Random(5)
  learner = PitchOffsetLearner()
  b, v, alt, t = -0.014, 22.0, 100.0, 0.0
  while t < 2 * 3600:
    g = grade_profile(t)
    pitch = math.atan(g) + b + rng.gauss(0.0, 0.004)
    learner.update(t, pitch, v, True, alt + rng.gauss(0.0, 0.15), 1.5)
    step = 1.0 + rng.uniform(-0.15, 0.15)  # nominal 1 Hz, +-0.15 s timing jitter
    alt += v * step * g / math.sqrt(1 + g * g)
    t += step
  assert learner.windows_used > 500
  assert abs(learner.offset - b) < 0.002


def test_noisy_altitude_learns_with_scaled_window():
  rng = random.Random(11)
  b, v, t, alt_true = 0.0115, 25.0, 0.0, 100.0
  learner = PitchOffsetLearner()
  while t < 3 * 3600:
    g = grade_profile(t)
    pitch = math.atan(g) + b + rng.gauss(0.0, 0.004)
    learner.update(t, pitch, v, True, alt_true + rng.gauss(0.0, 8.0), 8.0)
    alt_true += v * g / math.sqrt(1 + g * g)
    t += 1.0
  assert learner.windows_used > 50
  assert abs(learner.offset - b) < 0.003


def test_window_distance_scales_with_worst_vacc_without_reset():
  learner = PitchOffsetLearner()
  assert learner._required_distance() == 50.0
  t = 0.0
  for vacc in (1.0, 1.0, 6.0):
    learner.update(t, 0.0, 10.0, True, 100.0, vacc)
    t += 1.0
  assert learner._required_distance() == pytest.approx(200.0)  # 50 * 6 / 1.5, same window still open
  assert len(learner._samples) == 3
  learner.update(t, 0.0, 10.0, True, 100.0, 15.0 - 1e-6)
  assert learner._required_distance() == pytest.approx(500.0, abs=0.01)  # the 15 m gate coincides with the 500 m cap


def test_single_gap_resets_only_that_window():
  b = -0.014
  learner = PitchOffsetLearner()
  _, t = drive(learner, 1.0, b)
  used = learner.windows_used
  # one 3 s gap (> MAX_DT) mid-drive: only the window in progress is lost
  _, t = drive(learner, 0.01, b, t0=t + 3.0, seed=7)
  _, t = drive(learner, 1.0, b, t0=t, seed=8)
  assert learner.windows_used > used + 1000
  assert abs(learner.offset - b) < 0.002
  # and a stream where every gap is 3 s learns nothing
  stale = PitchOffsetLearner()
  for i in range(2000):
    stale.update(3.0 * i, -0.02, 20.0, True, 100.0, 1.0)
  assert stale.offset == 0.0 and stale.windows_used == 0


@pytest.mark.parametrize("stored", [0.5, -0.031, float("nan"), float("inf"), "garbage", b"\xff\x00", None, [1]])
def test_out_of_range_or_corrupt_stored_value_falls_back_to_zero(stored):
  assert load_pitch_offset(FakeParams(stored)) == 0.0
  assert PitchOffsetLearner(initial_offset=stored if isinstance(stored, float) else 0.0).offset == 0.0


def test_valid_stored_value_roundtrip():
  p = FakeParams()
  save_pitch_offset(p, -0.0123)
  assert load_pitch_offset(p) == pytest.approx(-0.0123)
  assert PitchOffsetLearner(load_pitch_offset(p)).offset == pytest.approx(-0.0123)


def test_params_that_raise_do_not_break():
  class Boom:
    def get(self, key):
      raise RuntimeError("boom")

    def put(self, key, value):
      raise RuntimeError("boom")

  assert load_pitch_offset(Boom()) == 0.0
  save_pitch_offset(Boom(), 0.01)
