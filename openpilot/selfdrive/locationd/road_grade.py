"""Road grade for CC.orientationNED[1] from the accelerometer, the wheel speeds and the gyro.

The accelerometer's forward axis reads the car's acceleration plus gravity along the grade. locationd's filter has to split
the two from camera odometry, and its split drifts: on routes 0000001f and 00000022 (CR-V) its pitch was 3-5 % off for seconds
to minutes and swung +6/-7 % where the grade was about +2/-3 %, so the Honda gas added and cut torque for hills that were not
there. The wheel speeds give the split directly: sin(pitch) = (forward accel - aEgo) / g. Against the car's own gravity-included
accelerometer (CAN 148) on three routes the spread is 0.24-0.30 % (locationd pitch: 0.62-1.83 %).

The gyro carries the fast part and the accelerometer the slow one (complementary filter), so wheel speed noise and lag do not
reach the gas. A mounting or calibration offset is removed against the GNSS velocity grade over minutes; GNSS is far too late
and too smooth to be used for hills. Without usable accelerometer data the output fades to locationd's pitch.
"""
import math

GRAVITY = 9.81
FUSION_TAU = 2.0             # s, gyro above / accelerometer below this time constant
MAX_ACCEL_DT = 0.1           # s, a longer gap between accelerometer samples does not count as time
MAX_SIN = 0.35               # |sin(pitch)| measured above this is a bump, a wheel slip or a bad sample
STALE_S = 0.3                # s without a good sample: fade to locationd's pitch
WARMUP_S = 2.0               # s of good samples before the estimate is used
FADE_S = 2.0                 # s, full fade between the two sources
ZERO_TAU = 300.0             # s of good GNSS, average of (estimate - GNSS grade)
ZERO_MAX = 0.02              # limit on the zero offset
ZERO_MAX_DIFF = 0.12         # |estimate - GNSS grade| above this is a bad GNSS sample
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


class RoadGrade:
  def __init__(self):
    self.sin_pitch = 0.0                  # estimate before the zero offset
    self.zero = 0.0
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
      self.zero += dt / ZERO_TAU * (diff - self.zero)
      self.zero = max(-ZERO_MAX, min(ZERO_MAX, self.zero))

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
