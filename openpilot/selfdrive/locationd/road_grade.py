"""Road grade for CC.orientationNED[1] from the accelerometer, the wheel speeds and the gyro.

The accelerometer's forward axis reads the car's acceleration plus gravity along the grade. locationd's filter has to split
the two from camera odometry, and its split drifts: on routes 0000001f and 00000022 (CR-V) its pitch was 3-5 % off for seconds
to minutes and swung +6/-7 % where the grade was about +2/-3 %, so the Honda gas added and cut torque for hills that were not
there. The wheel speeds give the split directly: sin(pitch) = (forward accel - aEgo) / g. Against the car's own gravity-included
accelerometer (CAN 148) on three routes the spread is 0.24-0.30 % (locationd pitch: 0.62-1.83 %).

The gyro carries the fast part and the accelerometer the slow one (complementary filter), so wheel speed noise and lag do not
reach the gas. A mounting or calibration offset is removed against the GNSS velocity grade over minutes; GNSS is far too late
and too smooth to be used for hills. The offset is saved and the next drive starts from it: seven CR-V routes (28-2e) each started
about 0.9 % too far downhill and took 10-25 min to get right, and until then the gas was cut and the brake put on for requests of
-0.05 to -0.2 m/s^2 (route 2e 5:19, 5:36, 5:58). Without usable accelerometer data the output fades to locationd's pitch.
"""
import math

GRAVITY = 9.81
FUSION_TAU = 2.0             # s, gyro above / accelerometer below this time constant
MAX_ACCEL_DT = 0.1           # s, a longer gap between accelerometer samples does not count as time
MAX_SIN = 0.35               # |sin(pitch)| measured above this is a bump, a wheel slip or a bad sample
STALE_S = 0.3                # s without a good sample: fade to locationd's pitch
WARMUP_S = 2.0               # s of good samples before the estimate is used
FADE_S = 2.0                 # s, full fade between the two sources
# The offset is an average of (estimate - GNSS grade) over the good GNSS time so far, at least ZERO_TAU_FIRST and at most ZERO_TAU.
# It is long because GNSS wanders: over 300 s it went from -1.45 to +0.14 % between drives whose real offset was -0.5 to -1.1 %.
ZERO_TAU = 1800.0            # s
ZERO_TAU_FIRST = 60.0        # s
ZERO_START_S = 600.0         # s a saved offset counts for at the start of a drive; the real offset moves about 0.3 % between drives
ZERO_MAX = 0.02              # limit on the zero offset
ZERO_MAX_DIFF = 0.12         # |estimate - GNSS grade| above this is a bad GNSS sample
ZERO_KEY = "LivePitchOffset"
# Saved as ZERO_TAG + offset. An older version left a different offset (locationd's pitch, within 0.03) under the same key; it is ignored.
ZERO_TAG = 1.0
ZERO_SAVE_LEARNED_S = 300.0  # s learned (or loaded) before the offset is worth saving
ZERO_SAVE_PERIOD = 60.0      # s
ZERO_SAVE_CHANGE = 1e-4      # a smaller change is not written
GPS_MIN_SPEED = 10.0         # m/s horizontal
GPS_MAX_SPEED_ACCURACY = 1.0 # m/s
GPS_MAX_GRADE = 0.15
GPS_MAX_DT = 2.5             # s, a longer gap between good GNSS samples does not count as time


def forward_accel(sensor_v, calib_from_device) -> float:
  """Raw accelerometer vector -> forward axis of the calibrated (car) frame, same axis mapping as locationd."""
  if len(sensor_v) != 3:
    return math.nan
  row = calib_from_device[0]
  return float(-row[0] * sensor_v[2] - row[1] * sensor_v[1] - row[2] * sensor_v[0])


def load_zero(params) -> float | None:
  """The offset saved by an earlier drive, or None when there is none that can be used."""
  try:
    zero = float(params.get(ZERO_KEY)) - ZERO_TAG
  except Exception:
    return None
  return zero if abs(zero) <= ZERO_MAX + 1e-6 else None


def save_zero(params, zero: float) -> None:
  try:
    params.put(ZERO_KEY, ZERO_TAG + float(zero))
  except Exception:
    pass


class RoadGrade:
  def __init__(self, zero: float | None = None):
    self.sin_pitch = 0.0                  # estimate before the zero offset
    self.zero = 0.0 if zero is None else max(-ZERO_MAX, min(ZERO_MAX, zero))
    self.learned_s = 0.0 if zero is None else ZERO_START_S  # s of good GNSS behind the offset, up to ZERO_TAU
    self._saved = zero
    self._last_save_t: float | None = None
    self.weight = 0.0                     # 1: this estimate, 0: locationd's pitch
    self._good_s = 0.0
    self._last_t: float | None = None     # last good accelerometer sample
    self._last_gps_t: float | None = None
    self._last_apply_t: float | None = None

  def update(self, t: float, accel_forward: float, a_ego: float, pitch_rate: float) -> None:
    """Once per accelerometer sample. pitch_rate: calibrated, rad/s, nose up positive."""
    if not all(math.isfinite(x) for x in (t, accel_forward, a_ego, pitch_rate)):
      return
    measured = (accel_forward - a_ego) / GRAVITY
    if abs(measured) > MAX_SIN:
      return
    dt = None if self._last_t is None else t - self._last_t
    if dt is not None and dt == 0.0:
      return
    self._last_t = t
    if dt is None or not 0.0 < dt <= STALE_S:
      if dt is None:
        self.sin_pitch = measured
      self._good_s = 0.0  # after a gap: warm up from the last estimate, one noisy sample would be a step in the gas
      return
    dt = min(dt, MAX_ACCEL_DT)
    self.sin_pitch += pitch_rate * dt
    self.sin_pitch += dt / FUSION_TAU * (measured - self.sin_pitch)
    self.sin_pitch = max(-MAX_SIN, min(MAX_SIN, self.sin_pitch))
    self._good_s = min(WARMUP_S, self._good_s + dt)

  def healthy(self, now: float) -> bool:
    return self._last_t is not None and abs(now - self._last_t) <= STALE_S and self._good_s >= WARMUP_S - 1e-6

  def update_gps(self, t: float, v_ned, speed_accuracy: float, gps_valid: bool) -> None:
    """Once per GNSS fix: the slow zero offset."""
    try:
      vn, ve, vd = (float(x) for x in v_ned)
    except (TypeError, ValueError):
      return
    if not gps_valid or not all(math.isfinite(x) for x in (t, vn, ve, vd, speed_accuracy)) or not self.healthy(t):
      return
    horizontal = math.hypot(vn, ve)
    if speed_accuracy >= GPS_MAX_SPEED_ACCURACY or horizontal < GPS_MIN_SPEED:
      return
    diff = self.sin_pitch + vd / horizontal
    if abs(vd / horizontal) > GPS_MAX_GRADE or abs(diff) > ZERO_MAX_DIFF:
      return
    dt = 0.0 if self._last_gps_t is None else t - self._last_gps_t
    self._last_gps_t = t
    if 0.0 < dt <= GPS_MAX_DT:
      self.learned_s = min(ZERO_TAU, self.learned_s + dt)
      self.zero += dt / max(ZERO_TAU_FIRST, self.learned_s) * (diff - self.zero)
      self.zero = max(-ZERO_MAX, min(ZERO_MAX, self.zero))

  def zero_to_save(self, t: float) -> float | None:
    """The offset when it is time to write it, else None."""
    if self._last_save_t is None or t < self._last_save_t:
      self._last_save_t = t
    if (self.learned_s < ZERO_SAVE_LEARNED_S or t - self._last_save_t < ZERO_SAVE_PERIOD or
        (self._saved is not None and abs(self.zero - self._saved) < ZERO_SAVE_CHANGE)):
      return None
    self._last_save_t, self._saved = t, self.zero
    return self.zero

  def apply(self, locationd_pitch: float, now: float) -> float:
    """Every control tick: the pitch to hand to the car."""
    dt = 0.0 if self._last_apply_t is None or not math.isfinite(now) else max(0.0, min(0.1, now - self._last_apply_t))
    if math.isfinite(now):
      self._last_apply_t = now
    step = dt / FADE_S
    self.weight = min(1.0, self.weight + step) if self.healthy(now) else max(0.0, self.weight - step)
    if self.weight == 0.0:
      return locationd_pitch
    pitch = math.asin(max(-1.0, min(1.0, self.sin_pitch - self.zero)))
    if not math.isfinite(locationd_pitch):
      return pitch
    return self.weight * pitch + (1.0 - self.weight) * locationd_pitch
