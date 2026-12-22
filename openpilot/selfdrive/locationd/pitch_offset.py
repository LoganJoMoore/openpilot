import math
from collections import deque

PITCH_OFFSET_KEY = "LivePitchOffset"
PITCH_OFFSET_LIMIT = 0.03       # rad, clamp on the learned offset (and bound on a restored value)
WINDOW_DISTANCE = 50.0          # m of travel per learning window
TIME_CONSTANT = 1800.0          # s, first-order low-pass on the per-window residual
MIN_SPEED = 3.0                 # m/s, below this the window is discarded
# update() is called once per GNSS fix, so the learner expects 1-10 Hz GPS (gpsLocation 1 Hz ... gpsLocationExternal 10 Hz).
# MAX_DT must exceed the slowest expected tick interval plus jitter, or every window resets and nothing is ever learned.
MAX_DT = 2.5                    # s, a longer gap between samples discards the window
MAX_VERTICAL_ACCURACY = 15.0    # m, GNSS vertical accuracy at or above this discards the window
REFERENCE_VERTICAL_ACCURACY = 1.5  # m, window distance is WINDOW_DISTANCE at or below this vAcc
MAX_WINDOW_DISTANCE = 500.0     # m, cap on the vAcc-scaled window distance
MAX_GRADE = 0.15                # |grade| above this: window rejected as an outlier
MAX_RESIDUAL = 0.05             # |tan(pitch) - grade| above this: window rejected as an outlier
NOISE_GATE_SIGMAS = 2.0         # residual gate is widened by this many sigma of the altitude noise implied by vAcc and window length
MIN_SAMPLES = 3
SAVE_PERIOD = 60.0              # s, minimum interval between persisted writes


def sanitize_offset(value) -> float:
  """Any missing, corrupt, non-finite or out-of-range stored value becomes 0.0."""
  try:
    v = float(value)
  except (TypeError, ValueError):
    return 0.0
  if not math.isfinite(v) or abs(v) > PITCH_OFFSET_LIMIT:
    return 0.0
  return v


def load_pitch_offset(params) -> float:
  try:
    return sanitize_offset(params.get(PITCH_OFFSET_KEY))
  except Exception:
    return 0.0


def save_pitch_offset(params, offset: float) -> None:
  try:
    params.put(PITCH_OFFSET_KEY, float(offset))
  except Exception:
    pass


class PitchOffsetLearner:
  """Learns the slow accelerometer-induced pitch bias by comparing mean tan(pitch) to the GNSS altitude-slope grade.

  Corrected pitch is `pitch - offset`: a pitch that reads low (negative bias b) gives offset ~= b, so the
  correction adds |b|. Altitude grade is only trusted over >= 50 m windows of good, fast, level-enough driving.
  """

  def __init__(self, initial_offset: float = 0.0):
    self._offset = sanitize_offset(initial_offset)
    self._reset_window()
    self.windows_used = 0

  @property
  def offset(self) -> float:
    return self._offset

  def _reset_window(self) -> None:
    self._last_t: float | None = None
    self._s = 0.0
    self._vacc_max = 0.0
    self._start_t = 0.0
    self._samples: list[tuple[float, float, float]] = []  # (s, altitude, pitch)

  def update(self, t: float, pitch: float, v_ego: float, gps_valid: bool, altitude: float, vertical_accuracy: float) -> float:
    finite = all(math.isfinite(x) for x in (t, pitch, v_ego, altitude, vertical_accuracy))
    if not finite or not gps_valid or vertical_accuracy >= MAX_VERTICAL_ACCURACY or v_ego < MIN_SPEED:
      self._reset_window()
      return self._offset

    if self._last_t is not None:
      dt = t - self._last_t
      if dt > MAX_DT or dt <= 0.0:
        self._reset_window()
    if self._last_t is None:
      self._start_t = t
    else:
      self._s += v_ego * (t - self._last_t)
    self._last_t = t
    self._samples.append((self._s, altitude, pitch))
    # noisier altitude needs a longer baseline for the same grade noise; a worse sample grows the window, it never resets it
    self._vacc_max = max(self._vacc_max, vertical_accuracy)

    if self._s >= self._required_distance():
      self._close_window(t)
      self._reset_window()
    return self._offset

  def _required_distance(self) -> float:
    d = WINDOW_DISTANCE * max(1.0, self._vacc_max / REFERENCE_VERTICAL_ACCURACY)
    return min(max(d, WINDOW_DISTANCE), MAX_WINDOW_DISTANCE)

  def _close_window(self, t: float) -> None:
    n = len(self._samples)
    if n < MIN_SAMPLES:
      return
    s0, a0, _ = self._samples[0]
    s1, a1, _ = self._samples[-1]
    ds = s1 - s0
    if ds < self._required_distance():
      return
    grade = (a1 - a0) / ds
    mean_tan_pitch = sum(math.tan(p) for _, _, p in self._samples) / n
    residual = mean_tan_pitch - grade
    # grade noise from two altitude fixes of accuracy vacc over ds; without this allowance a fixed gate truncates the
    # noisy-altitude residual distribution and biases the learned offset toward zero
    residual_gate = MAX_RESIDUAL + NOISE_GATE_SIGMAS * math.sqrt(2.0) * self._vacc_max / ds
    if abs(grade) > MAX_GRADE or abs(residual) > residual_gate:
      return
    duration = t - self._start_t
    alpha = min(1.0, duration / TIME_CONSTANT)
    new = self._offset + alpha * (residual - self._offset)
    self._offset = max(-PITCH_OFFSET_LIMIT, min(PITCH_OFFSET_LIMIT, new))
    self.windows_used += 1


# GPS correction of a pitch that stays wrong, on the pitch handed to the car (CC.orientationNED[1]).
# Route 0000001f (CR-V): the calibrated pitch read 2-5 % downhill for minutes, so the Honda gas lost its gravity term and the
# car fell under the set speed. Route 00000020: the pitch was right and followed every hill, while the GNSS velocity grade
# (-vNED down / horizontal speed) arrived ~3 s late; holding the pitch near that grade tick by tick cut real 4-6 % climbs to
# 0-3 % and lost 3-5 mph. So GNSS never replaces the pitch: it is compared with the pitch of BIAS_GPS_DELAY earlier, the
# difference is averaged over BIAS_TAU, and only the part of that average beyond BIAS_ALLOWED is removed. Hills pass unchanged.
BIAS_GPS_DELAY = 3.0            # s, GNSS velocity grade behind the pitch (best correlation 2.5-3.5 s on route 00000020)
BIAS_TAU = 30.0                 # s of good samples, average of the difference
BIAS_ALLOWED = 0.01             # grade; GNSS itself was off by ~0.8 % on average on route 00000020
BIAS_MAX = 0.06                 # grade, limit on the average
BIAS_MIN_SPEED = 10.0           # m/s horizontal: below it the grade (vertical / horizontal speed) is too noisy
BIAS_MAX_SPEED_ACCURACY = 1.0   # m/s, GNSS speed accuracy at or above this discards the sample
BIAS_MAX_DT = 2.5               # s, a longer gap between good samples is not counted as time
BIAS_MAX_GRADE = 0.15           # |grade| above this is treated as a bad sample
BIAS_MAX_DIFF = 0.12            # |tan(pitch) - grade| above this is treated as a bad sample
BIAS_HISTORY_DT = 0.05          # s between kept pitch samples
BIAS_HISTORY_MATCH = 0.2        # s, a kept pitch sample must be this close to the delayed time


class GpsPitchBias:
  """Slow pitch error against the delayed GNSS velocity grade. No good GNSS: the last average is kept, not grown."""

  def __init__(self):
    self.reset()

  def reset(self) -> None:
    self.bias = 0.0                       # average of tan(pitch) - GNSS grade
    self._last_t: float | None = None     # time of the last good GNSS sample
    self._history: deque[tuple[float, float]] = deque()  # (time, tan(pitch)) as handed to apply()

  @property
  def correction(self) -> float:
    """The grade removed from the pitch: the part of the average beyond BIAS_ALLOWED."""
    return math.copysign(max(0.0, abs(self.bias) - BIAS_ALLOWED), self.bias)

  def _pitch_grade_at(self, t: float) -> float | None:
    while len(self._history) > 1 and self._history[1][0] <= t:
      self._history.popleft()
    if not self._history:
      return None
    near = min(list(self._history)[:2], key=lambda s: abs(s[0] - t))
    return near[1] if abs(near[0] - t) <= BIAS_HISTORY_MATCH else None

  def update(self, t: float, v_ned, speed_accuracy: float, gps_valid: bool) -> None:
    """Once per GNSS fix."""
    try:
      vn, ve, vd = (float(x) for x in v_ned)
    except (TypeError, ValueError):
      return
    if not gps_valid or not all(math.isfinite(x) for x in (t, vn, ve, vd, speed_accuracy)):
      return
    horizontal = math.hypot(vn, ve)
    if speed_accuracy >= BIAS_MAX_SPEED_ACCURACY or horizontal < BIAS_MIN_SPEED:
      return
    grade = -vd / horizontal
    pitch_grade = self._pitch_grade_at(t - BIAS_GPS_DELAY)
    if pitch_grade is None or abs(grade) > BIAS_MAX_GRADE or abs(pitch_grade - grade) > BIAS_MAX_DIFF:
      return
    dt = 0.0 if self._last_t is None else t - self._last_t
    self._last_t = t
    if 0.0 < dt <= BIAS_MAX_DT:
      self.bias += dt / BIAS_TAU * (pitch_grade - grade - self.bias)
      self.bias = max(-BIAS_MAX, min(BIAS_MAX, self.bias))

  def apply(self, pitch: float, now: float) -> float:
    """Every control tick: remembers this pitch for the delayed comparison and returns the pitch to hand to the car."""
    if not math.isfinite(pitch) or not math.isfinite(now):
      return pitch
    grade = math.tan(pitch)
    if self._history and now < self._history[-1][0]:
      self._history.clear()
    if not self._history or now - self._history[-1][0] >= BIAS_HISTORY_DT:
      self._history.append((now, grade))
      while now - self._history[0][0] > BIAS_GPS_DELAY + 2.0:
        self._history.popleft()
    correction = self.correction
    return pitch if correction == 0.0 else math.atan(grade - correction)
