"""Smoother Stops: brake earlier and evenly for a stop the driving model already expects (upstream planner, Experimental Mode's model target).

Route 43 18:58 and 30:01: at red lights with no car ahead the model's 10 s path already ended almost stopped 390-410 ft before the stop,
but it asked for only 0.2-0.5 m/s^2 there and for 2.5-3.1 at the end; 1.2-1.4 all the way would have done.

The setting (0 off to 10) is how sure the model has to be: at 1 its speed 10 s ahead must stay under SHARE[0] of the present speed, at 10
under SHARE[1]. From then on the car brakes at the rate that reaches the stopping point evenly. The model puts that point farther ahead
again as the car gets close, so a point once found moves closer at once and away only slowly. It only ever adds braking: the model, a lead,
the curve brake and everything after them can still ask for more. When the model expects to keep going, it lets go.
"""
import math

from openpilot.common.realtime import DT_MDL
from openpilot.starpilot.saved_source import read_saved

KEY = 'SmootherStops'
DEFAULT = 1.0                # the most careful level, also the registry default (params_keys.h)
MAX_LEVEL = 10.0
SHARE = (0.28, 0.55)         # expected speed / present speed that counts as stopping, at level 1 and at MAX_LEVEL
RELEASE = 0.20               # added to the share: from there on the model is not stopping any more
CONFIRM_S = 0.8              # s the model has to expect the stop ...
CLEAR_S = 0.3                # ... and to have dropped it
MIN_START_V = 7.0            # m/s; slower, the model's own stop is short anyway
MIN_V = 3.0                  # m/s; under this the model finishes the stop
SURE_V = 4.5                 # m/s at the end of the path: the path really ends at the stop
BEYOND = 0.25                # s^2/m: the path is still moving at its end, the stop is this times v^2 farther
MARGIN = (0.5, 3.0)          # m kept before the stopping point, used up before braking harder
AWAY = 0.25                  # share of the driven distance by which a found point may move away
NEED_MIN = 0.3               # m/s^2; less is left to the model
MAX_BRAKE = 2.0              # m/s^2 this may ask for; more is up to the model
BUILD_JERK = 1.0             # m/s^3
EASE_JERK = 1.5              # m/s^3
MAX_LAT = 1.5                # m/s^2 along the path: a slowdown for a bend is not a stop


def read_level(params) -> float:
  """The saved level; an absent key is the default, Safe Mode or an unusable value is off."""
  try:
    if read_saved(params, 'SafeMode', 8) not in ((None, True), (b'0', True)):
      return 0.0
    raw, readable = read_saved(params, KEY, 32)
    level = DEFAULT if raw is None else float(raw)
  except (OSError, RuntimeError, TypeError, ValueError):
    return 0.0
  return level if readable and math.isfinite(level) and 0.0 <= level <= MAX_LEVEL else 0.0


def stop_share(level: float) -> float:
  return SHARE[0] + (SHARE[1] - SHARE[0]) * min(max((level - 1.0) / (MAX_LEVEL - 1.0), 0.0), 1.0)


class SmoothStop:
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.level = 0.0  # plannerd refreshes it
    self.reset()

  def refresh(self, params) -> None:
    self.level = read_level(params)

  def reset(self) -> None:
    self.seen = self.gone = 0.0
    self.active = False
    self.room: float | None = None  # m to the stopping point
    self.brake = 0.0

  def _ease(self, target: float) -> float:
    self.active, self.room = False, None
    self.brake = max(self.brake - EASE_JERK * self.dt, 0.0)
    return min(target, -self.brake) if self.brake > 0.0 else target

  def limit(self, target: float, *, path_end: float, end_speed: float, path_lat: float, v_ego: float, lead: bool, allowed: bool) -> float:
    """The model target, or the even braking for the stop it expects when that is more."""
    if not allowed or not all(map(math.isfinite, (target, path_end, end_speed, v_ego))) or (self.level <= 0.0 and self.brake <= 0.0):
      self.reset()
      return target
    end_speed = max(end_speed, 0.0)
    share = stop_share(self.level)
    if self.level <= 0.0 or lead:
      self.seen = 0.0
      return self._ease(target)
    if not self.active:
      expected = v_ego >= MIN_START_V and end_speed < share * v_ego and path_lat < MAX_LAT
      self.seen = self.seen + self.dt if expected else 0.0
      if self.seen < CONFIRM_S:
        return self._ease(target)
      self.active, self.gone, self.brake = True, 0.0, max(-target, self.brake, 0.0)
    keeps_going = end_speed > (share + RELEASE) * v_ego and end_speed > SURE_V
    self.gone = self.gone + self.dt if keeps_going else 0.0
    if self.gone >= CLEAR_S or v_ego < MIN_V:
      self.seen = 0.0
      return self._ease(target)

    room = path_end + BEYOND * end_speed ** 2 * min(max((end_speed - SURE_V) / 2.0 + 0.25, 0.0), 1.0)
    driven = v_ego * self.dt
    if self.room is not None:
      room = min(room, self.room - driven + AWAY * driven)
    self.room = max(room, 0.5)
    even = v_ego ** 2 / 2.0
    margin = min(max(self.room - even / max(self.brake, 0.6), MARGIN[0]), MARGIN[1])
    need = min(even / max(self.room - margin, 0.5), MAX_BRAKE)
    if need < NEED_MIN:
      need = 0.0
    self.brake = min(max(need, self.brake - EASE_JERK * self.dt), max(self.brake, -target) + BUILD_JERK * self.dt)
    self.brake = min(self.brake, MAX_BRAKE)
    return min(target, -self.brake)
