import math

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
