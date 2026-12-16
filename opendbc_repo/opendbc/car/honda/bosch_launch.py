"""Smooth Launch window for the Bosch-A Civic (always on there; no toggle).

The window state machine is Edward's #179 (Biscuit-Labs/openpilot, Accord only there), ported to the Civic gas path:
it opens at a standstill under openpilot long with no pedal, starts a timer when the car first moves, and ends
LAUNCH_FREEZE_S after that (normal end), or at once on a cancel or pedal (abort). While it is open the gas lookup uses the
launch gain instead of the learned gas factor and the gas learner is frozen.
Differences from #179: Civic only; the gain is learned (LaunchGainLearner below) instead of a constant; no hand-over of the gas
factor at a normal end (the gas learner keeps its own value and no gas key is written).

LaunchGainLearner: per launch, not RLS. One launch that completes (normal end of the window) moves the gain by one step in the
direction of its error; an aborted launch (cancel, driver pedal, or the planner braking / stopping during the window, which is how a
lead cut-in shows from here) moves nothing. #179 has no error metric; this one is ours (see launch_error).
"""
import math

LAUNCH_FREEZE_S = 1.0   # window ends this long after vEgo first exceeds LAUNCH_MOVE_V
LAUNCH_MOVE_V = 0.3     # m/s
LAUNCH_STOPPED_V = 0.05  # m/s, "at a standstill" for opening the window
LAUNCH_FACTOR = 1.1     # starting gas factor used by the lookup while the window is open (the learner's start value)


class LaunchWindow:
  def __init__(self, dt: float):
    self.dt = dt
    self.reset()

  def reset(self):
    self.open = False
    self.move_s = None  # seconds since vEgo first exceeded LAUNCH_MOVE_V, None until it did
    self.completed = False  # True for exactly the tick the window ends normally

  def update(self, stopping: bool, long_active: bool, driver_pedal: bool, v_ego: float) -> bool:
    """One tick. Returns self.open. self.completed is set on the tick of a normal end only."""
    self.completed = False
    if not long_active or driver_pedal:
      self.reset()
      return False
    if not self.open:
      if stopping or v_ego < LAUNCH_STOPPED_V:
        self.open = True
        self.move_s = None
      return self.open
    if self.move_s is None:
      if v_ego > LAUNCH_MOVE_V and not stopping:
        self.move_s = 0.0
    else:
      self.move_s += self.dt
      if self.move_s >= LAUNCH_FREEZE_S:
        self.open = False
        self.move_s = None
        self.completed = True
    return self.open


GAIN_MIN = 0.9
GAIN_MAX = 1.4
GAIN_STEP = 0.1
ERROR_DEADBAND = 0.05  # m/s^2: a mean request-minus-achieved inside this moves nothing
MEASURE_FROM_S = 0.5   # after motion start; the first 0.5 s is actuator lag, not gain
MEASURE_MIN_TICKS = 20
MIN_MEAN_REQUEST = 0.3  # m/s^2: a launch that never asked for this carries no information about the gain


def clamp_gain(gain) -> float:
  try:
    gain = float(gain)
  except (TypeError, ValueError, OverflowError):
    return LAUNCH_FACTOR
  if not math.isfinite(gain):
    return LAUNCH_FACTOR
  return min(GAIN_MAX, max(GAIN_MIN, gain))


class LaunchGainLearner:
  def __init__(self):
    self.gain = LAUNCH_FACTOR
    self.launches = 0  # completed, measured launches this drive
    self.last_error = None
    self._reset_launch()

  def _reset_launch(self):
    self._n = 0
    self._sum_req = 0.0
    self._sum_a = 0.0
    self._tainted = False

  def load(self, gain):
    self.gain = clamp_gain(gain)

  def launch_error(self):
    """Mean requested accel minus mean achieved accel over the measured span of the launch (m/s^2); positive = under-delivered."""
    return self._sum_req / self._n - self._sum_a / self._n

  def update(self, window: LaunchWindow, accel_req: float, a_ego: float, stopping: bool, gas_limited: bool = False) -> bool:
    """One tick, after window.update. Returns True on the tick the gain was stepped."""
    if window.completed:
      stepped = False
      if not self._tainted and self._n >= MEASURE_MIN_TICKS and self._sum_req / self._n >= MIN_MEAN_REQUEST:
        err = self.launch_error()
        self.last_error = err
        self.launches += 1
        if err > ERROR_DEADBAND:
          self.gain = clamp_gain(round(self.gain + GAIN_STEP, 4))
          stepped = True
        elif err < -ERROR_DEADBAND:
          self.gain = clamp_gain(round(self.gain - GAIN_STEP, 4))
          stepped = True
      self._reset_launch()
      return stepped
    if not window.open or window.move_s is None:
      self._reset_launch()  # closed (aborted) or still standing: nothing carried over
      return False
    if stopping or accel_req < 0.0 or not (math.isfinite(accel_req) and math.isfinite(a_ego)):
      self._tainted = True
    if window.move_s >= MEASURE_FROM_S and gas_limited:
      self._tainted = True  # a release ramp capped the gas on a measured tick: the error would be fit against a capped gas
    if window.move_s >= MEASURE_FROM_S:
      self._n += 1
      self._sum_req += accel_req
      self._sum_a += a_ego
    return False
