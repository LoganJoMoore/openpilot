"""GPS correction of a pitch that stays wrong; real hills must pass unchanged (routes 0000001f and 00000020)."""
import math

import pytest

from openpilot.selfdrive.locationd.pitch_offset import BIAS_ALLOWED, BIAS_GPS_DELAY, BIAS_MAX, GpsPitchBias

V = 29.0  # m/s, ~65 mph


def drive(tracker, t0, seconds, road, error=0.0, *, gps_hz=10, delay=BIAS_GPS_DELAY, valid=True, accuracy=0.4, v=V, gps_error=0.0):
  """road(t) is the true grade; the pitch reads road + error, GNSS reports road `delay` s late. Returns (end, [(t, out)])."""
  out = []
  n = round(seconds * 100)
  for i in range(n):
    t = t0 + i / 100
    if i % (100 // gps_hz) == 0:
      tracker.update(t, [v, 0.0, -(road(t - delay) + gps_error) * v], accuracy, valid)
    out.append((t, math.tan(tracker.apply(math.atan(road(t) + error), t))))
  return t0 + n / 100, out


def flat(_t):
  return 0.0


def hills(t):
  return 0.05 * math.sin(2 * math.pi * t / 20)  # +-5 % hills 20 s apart, as on route 00000020


@pytest.mark.parametrize('delay', [2.0, 3.0, 4.0])
def test_real_hills_pass_unchanged_although_gps_is_late(delay):
  _, out = drive(GpsPitchBias(), 0.0, 180.0, hills, delay=delay)
  assert all(g == pytest.approx(hills(t), abs=1e-3) for t, g in out)


def test_route_20_gps_offset_alone_does_not_move_the_pitch():
  _, out = drive(GpsPitchBias(), 0.0, 180.0, flat, gps_error=-0.008)
  assert all(g == pytest.approx(0.0, abs=1e-9) for _, g in out)


@pytest.mark.parametrize('error', [-0.045, 0.045])
@pytest.mark.parametrize('gps_hz', [1, 10])
def test_route_1f_lasting_error_is_removed_down_to_the_allowance(error, gps_hz):
  tracker = GpsPitchBias()
  _, out = drive(tracker, 0.0, 180.0, hills, error, gps_hz=gps_hz)
  assert all(abs(g - hills(t)) <= BIAS_ALLOWED + 3e-3 for t, g in out[-2000:])


def test_correction_moves_slowly():
  _, out = drive(GpsPitchBias(), 0.0, 120.0, flat, -0.05)
  assert max(abs(b[1] - a[1]) for a, b in zip(out, out[1:], strict=False)) < 3e-4


def test_no_correction_before_any_history():
  tracker = GpsPitchBias()
  tracker.update(0.0, [V, 0.0, 0.0], 0.4, True)
  assert tracker.apply(-0.05, 0.0) == -0.05


@pytest.mark.parametrize('bad', [{'valid': False}, {'accuracy': 1.5}, {'v': 5.0}])
def test_bad_gps_never_learns(bad):
  tracker = GpsPitchBias()
  drive(tracker, 0.0, 60.0, flat, -0.05, **bad)
  assert tracker.bias == 0.0


def test_outage_keeps_the_last_average():
  tracker = GpsPitchBias()
  t, _ = drive(tracker, 0.0, 120.0, flat, -0.05)
  bias = tracker.bias
  t, _ = drive(tracker, t, 60.0, flat, -0.05, valid=False)
  assert tracker.bias == bias
  drive(tracker, t, 0.5, flat, -0.05)  # the gap is not counted as time
  assert tracker.bias == pytest.approx(bias, abs=1e-3)


def test_average_is_limited():
  tracker = GpsPitchBias()
  drive(tracker, 0.0, 300.0, flat, -0.10)
  assert tracker.bias == -BIAS_MAX


@pytest.mark.parametrize('sample', [[math.nan, 0.0, 0.0], [V, 0.0, -0.5 * V], [], None])
def test_bad_values_never_raise_or_count(sample):
  tracker = GpsPitchBias()
  for i in range(1000):
    tracker.apply(-0.05, i / 100)
    tracker.update(i / 100, sample, 0.4, True)
  assert tracker.bias == 0.0
  assert math.isnan(tracker.apply(math.nan, 10.0))
