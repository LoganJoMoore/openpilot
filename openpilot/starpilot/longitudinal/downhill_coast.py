import math

from openpilot.common.constants import CV
from openpilot.starpilot.saved_source import read_saved

KEY = 'CoastDownhills'
SURPLUS_KEY = 'DownhillSpeedSurplus'
ROLL_KEY = 'CoastToLowerSpeed'
MAX_SURPLUS_MPH = 25
MIN_DOWNHILL_PITCH = -math.atan(.01)   # orientationNED pitch, negative = nose down
MAX_PITCH = math.radians(20.)
MIN_SET_SPEED = 5.  # m/s
GRAVITY = 9.81
# The car's own zero-pedal decel on level road, learned by Honda Coast Before Braking: decel = c0 + c2 * v^2
FIT_KEYS = ('HondaCoastC0', 'HondaCoastC2', 'HondaCoastSamples')
FIT_MIN_SAMPLES = 200
FIT_MIN_DECEL, FIT_MAX_DECEL = .1, .7
# Coast to Lower Speeds: slowing to a lower target never goes gentler than this, so a descent still gets the car there (m/s^2)
ROLL_MIN_DECEL = .15


def free_accel(fit: tuple[float, float] | None, speed: float, pitch: float) -> float:
  """The car's accel with no pedals at this speed and pitch (negative pitch = nose down)."""
  if fit is None:
    return -5.65 * math.sin(pitch) - .3  # same fit as the planner's get_coast_accel
  decel = min(max(fit[0] + fit[1] * speed ** 2, FIT_MIN_DECEL), FIT_MAX_DECEL)
  return -GRAVITY * math.sin(pitch) - decel


def _enabled(params, key: str, default: bool = False) -> bool:
  """The saved toggle; an absent key is its registry default (params_keys.h)."""
  saved = read_saved(params, key, 8)
  return (saved == (b'1', True) or (default and saved == (None, True))) and \
    read_saved(params, 'SafeMode', 8) in ((None, True), (b'0', True))


def read_surplus(params) -> float:
  try:
    if not _enabled(params, KEY):
      return 0.
    raw, readable = read_saved(params, SURPLUS_KEY, 32)
    surplus = float(raw) if raw is not None else 0.
    if readable and 0. <= surplus <= MAX_SURPLUS_MPH:
      return surplus * CV.MPH_TO_MS
  except (OSError, RuntimeError, TypeError, ValueError):
    pass
  return 0.


def speed_error(set_speed: float, speed: float, accel: float, pitch: float, *, limit: float, delay: float) -> float | None:
  if (not all(map(math.isfinite, (set_speed, speed, accel, pitch, limit, delay))) or
      not 0. < set_speed < limit or speed < set_speed or not -math.radians(20.) <= pitch <= -math.atan(.01)):
    return None
  # Only delay cruise braking. Never create positive speed error or chase the allowance.
  return min(0., limit - (speed + max(0., accel) * max(0., delay)))


def read_coast_fit(params) -> tuple[float, float] | None:
  """The car's learned (c0, c2), or None when it has none that can be used."""
  try:
    saved = [read_saved(params, key, 64) for key in FIT_KEYS]
    if any(raw is None or not readable for raw, readable in saved):
      return None
    c0, c2, samples = (float(raw) for raw, _ in saved)
  except (OSError, RuntimeError, TypeError, ValueError):
    return None
  if not all(map(math.isfinite, (c0, c2, samples))) or samples < FIT_MIN_SAMPLES:
    return None
  if any(not FIT_MIN_DECEL <= c0 + c2 * v ** 2 <= FIT_MAX_DECEL for v in (8., 32.)):
    return None
  return c0, c2


class DownhillCoast:
  """Coast Downhills for the upstream planner: a floor under the cruise candidate at the accel the car has with no pedals.

  Tracking the free-rolling accel, not zero, is what makes it a coast: a zero target brakes on a steep descent and adds gas
  on a shallow one. It starts on a descent at or above the set speed. Once started it also covers the run-out after the
  descent, so the car rolls back down to the set speed instead of braking to it. It never affects lead or model braking.
  """
  def __init__(self):
    self.surplus_mps = 0.
    self.fit: tuple[float, float] | None = None
    self.active = False
    self.set_speed = 0.

  def refresh(self, params):
    self.surplus_mps = read_surplus(params)
    self.fit = read_coast_fit(params) if self.surplus_mps > 0. else None

  def free_accel(self, speed: float, pitch: float) -> float:
    return free_accel(self.fit, speed, pitch)

  def update(self, *, allowed: bool, set_speed: float, speed: float, accel: float, pitch: float, limit: float,
             delay: float) -> float | None:
    """Return the lowest accel the cruise candidate needs, or None for ordinary cruise. limit caps the allowance."""
    limit = min(limit, set_speed + self.surplus_mps)
    if (not allowed or self.surplus_mps <= 0. or not all(map(math.isfinite, (set_speed, speed, accel, pitch, limit, delay))) or
        not MIN_SET_SPEED <= set_speed < limit or speed < set_speed or abs(pitch) > MAX_PITCH):
      self.active = False
      return None
    if pitch <= MIN_DOWNHILL_PITCH:
      self.active = True
    elif set_speed != self.set_speed:
      self.active = False  # the driver changed the set speed off the descent: go to it normally
    self.set_speed = set_speed
    if not self.active:
      return None
    return min(self.free_accel(speed, pitch), limit - (speed + max(0., accel) * max(0., delay)))


class RollDown:
  """Coast to Lower Speeds for the upstream planner: when the target speed drops below the car's speed (the driver lowered
  the set speed, or the speed limit controller applied a lower limit), the cruise candidate slows the car at its own
  free-rolling rate instead of braking at up to A_CRUISE_MIN. Near the target the ordinary cruise response is already gentler
  than the floor, so the car settles onto the target as before. On a descent the floor is ROLL_MIN_DECEL, so it still slows.
  Lead and model candidates are never changed, so a lead, a stop or a curve still brakes as hard as it needs. Default on.
  """
  def __init__(self):
    self.enabled = False
    self.fit: tuple[float, float] | None = None
    self.active = False

  def refresh(self, params):
    try:
      self.enabled = _enabled(params, ROLL_KEY, default=True)  # default on
    except (OSError, RuntimeError, TypeError, ValueError):
      self.enabled = False
    self.fit = read_coast_fit(params) if self.enabled else None

  def update(self, *, allowed: bool, target: float, speed: float, pitch: float) -> float | None:
    """Return the lowest accel the cruise candidate may ask for while above the target, or None for ordinary cruise."""
    self.active = bool(allowed and self.enabled and all(map(math.isfinite, (target, speed, pitch))) and
                       MIN_SET_SPEED <= target < speed and abs(pitch) <= MAX_PITCH)
    if not self.active:
      return None
    return min(free_accel(self.fit, speed, pitch), -ROLL_MIN_DECEL)
