import math

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.starpilot.saved_source import read_saved

KEY = 'CoastDownhills'
SURPLUS_KEY = 'DownhillSpeedSurplus'
ROLL_KEY = 'CoastToLowerSpeed'
MAX_SURPLUS_MPH = 25
MIN_DOWNHILL_PITCH = -math.atan(.01)   # orientationNED pitch, negative = nose down
MAX_PITCH = math.radians(20.)
MIN_SET_SPEED = 5.  # m/s
SET_SPEED_CHANGE = .2  # m/s; smaller moves (Match Dashboard Speed's slow ratio) are not a driver set-speed change
GRAVITY = 9.81
# The Downhill Speed Surplus setting is the allowance at SURPLUS_SPEED[1]; it shrinks to SURPLUS_SHARE at SURPLUS_SPEED[0] (route 2b 8:03
# and 8:28 ran 35 and 37 mph with 25 set and a 10 mph setting).
SURPLUS_SPEED = (25. * CV.MPH_TO_MS, 70. * CV.MPH_TO_MS)
SURPLUS_SHARE = .35
OVERSPEED_MIN = 2. * CV.MPH_TO_MS   # RollDown brakes past at least this much over, also with Coast Downhills off
FLOOR_EASE_S = 1.0          # s, see RollDown.eased
# Easing onto a lower target: near it the car slows at most SETTLE_GAIN * (speed SETTLE_AHEAD_S from now - target), so it does not dip under
SETTLE_GAIN = .35           # 1/s
SETTLE_AHEAD_S = 1.0        # s
# The car's own zero-pedal decel on level road, learned by Honda Coast Before Braking: decel = c0 + c2 * v^2
FIT_KEYS = ('HondaCoastC0', 'HondaCoastC2', 'HondaCoastSamples')
FIT_MIN_SAMPLES = 200
FIT_MIN_DECEL, FIT_MAX_DECEL = .1, .7
# Coast to Lower Speeds: slowing to a lower target never goes gentler than this, so a descent still gets the car there (m/s^2)
ROLL_MIN_DECEL = .15
# Coast instead of braking (same setting): the model's own slowing (Experimental mode) is held at the coast floor unless the
# car has to slow. "Has to" (must_slow): a stop ahead in the model plan, a relevant lead, or a curve.
STOP_PLAN_FRACTION = .6     # the model plan's lowest speed below this share of vEgo: a stop (light, sign) is ahead
STOP_PLAN_DROP = 8.         # m/s, or this far below vEgo
LEAD_TIME_GAP = 2.5         # s, a lead nearer than this gap (+ LEAD_MIN_DIST) is followed by its own rules
LEAD_MIN_DIST = 15.         # m
LEAD_CLOSING_V = 1.         # m/s, a lead slower than vEgo by this ...
LEAD_CLOSING_TIME = 6.      # s ... within this time gap is being approached
CURVE_LAT_ACCEL = 1.5       # m/s^2, model plan lateral accel above this within CURVE_HORIZON_S is a curve
CURVE_HORIZON_S = 6.


def must_slow(*, v_ego: float, plan_t, plan_v, plan_yaw_rate, lead_present: bool, lead_d: float, lead_v: float,
              curve_offset: float) -> bool:
  """True when slowing is needed: a stop ahead, a relevant lead or a curve. Missing or bad model data counts as needed."""
  try:
    plan_v, plan_t, plan_yaw_rate = list(plan_v), list(plan_t), list(plan_yaw_rate)
  except TypeError:
    return True
  if not plan_v or not all(map(math.isfinite, (v_ego, *plan_v))):
    return True
  low = min(plan_v)
  if low < STOP_PLAN_FRACTION * v_ego or low < v_ego - STOP_PLAN_DROP:
    return True
  if lead_present and math.isfinite(lead_d) and math.isfinite(lead_v):
    if lead_d < LEAD_TIME_GAP * v_ego + LEAD_MIN_DIST or (lead_v < v_ego - LEAD_CLOSING_V and lead_d < LEAD_CLOSING_TIME * v_ego):
      return True
  if not math.isfinite(curve_offset) or curve_offset < 0.:
    return True
  for t, v, r in zip(plan_t, plan_v, plan_yaw_rate, strict=False):
    if t > CURVE_HORIZON_S:
      break
    if not math.isfinite(r) or abs(r) * v > CURVE_LAT_ACCEL:
      return True
  return False


def free_accel(fit: tuple[float, float] | None, speed: float, pitch: float) -> float:
  """The car's accel with no pedals at this speed and pitch (negative pitch = nose down)."""
  if fit is None:
    return -5.65 * math.sin(pitch) - .3  # same fit as the planner's get_coast_accel
  decel = min(max(fit[0] + fit[1] * speed ** 2, FIT_MIN_DECEL), FIT_MAX_DECEL)
  return -GRAVITY * math.sin(pitch) - decel


def scaled_surplus(surplus: float, set_speed: float) -> float:
  """The allowance at this set speed, from the setting."""
  low, high = SURPLUS_SPEED
  return surplus * (SURPLUS_SHARE + (1. - SURPLUS_SHARE) * min(max((set_speed - low) / (high - low), 0.), 1.))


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
    limit = min(limit, set_speed + scaled_surplus(self.surplus_mps, set_speed))
    if (not allowed or self.surplus_mps <= 0. or not all(map(math.isfinite, (set_speed, speed, accel, pitch, limit, delay))) or
        not MIN_SET_SPEED <= set_speed < limit or speed < set_speed or abs(pitch) > MAX_PITCH):
      self.active = False
      return None
    if pitch <= MIN_DOWNHILL_PITCH:
      self.active = True
    elif abs(set_speed - self.set_speed) > SET_SPEED_CHANGE:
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
  A descent that speeds the car up past the allowance (above the target, or above the lowest speed since the target last changed) is
  braked with ordinary cruise force, and the last bit down to the target is eased.
  Lead and model candidates are never changed, so a lead, a stop or a curve still brakes as hard as it needs. Default on.
  """
  def __init__(self):
    self.enabled = False
    self.fit: tuple[float, float] | None = None
    self.active = False
    self.target = 0.
    self.low = math.inf  # lowest speed since the target last changed
    self.eased: float | None = None  # the floor, eased over FLOOR_EASE_S: it follows every wiggle of the measured acceleration otherwise

  def refresh(self, params):
    try:
      self.enabled = _enabled(params, ROLL_KEY, default=True)  # default on
    except (OSError, RuntimeError, TypeError, ValueError):
      self.enabled = False
    self.fit = read_coast_fit(params) if self.enabled else None

  def update(self, *, allowed: bool, target: float, speed: float, pitch: float, accel: float = 0., delay: float = 0.,
             surplus: float = 0.) -> float | None:
    """Return the lowest accel the cruise candidate may ask for while above the target, or None for ordinary cruise.
    surplus: the Coast Downhills setting in m/s, 0 when off."""
    if not math.isfinite(accel):
      accel = 0.
    if abs(target - self.target) > SET_SPEED_CHANGE:
      self.low, self.eased = math.inf, None
    self.target = target
    if math.isfinite(speed):
      self.low = min(self.low, speed)
    self.active = bool(allowed and self.enabled and all(map(math.isfinite, (target, speed, pitch))) and
                       MIN_SET_SPEED <= target < speed and abs(pitch) <= MAX_PITCH)
    if not self.active:
      self.eased = None
      return None
    settle = -SETTLE_GAIN * max(0., speed + min(0., accel) * SETTLE_AHEAD_S - target)
    limit = max(target, self.low) + max(scaled_surplus(surplus, target), OVERSPEED_MIN)
    over = speed + max(0., accel) * max(0., delay) - limit
    floor = max(self.coast_floor(speed, pitch), settle)
    floor = min(floor, -over) if over > 0. else floor
    # braking past the allowance is never eased
    self.eased = floor if self.eased is None or over > 0. else self.eased + (floor - self.eased) * min(1., DT_MDL / FLOOR_EASE_S)
    return self.eased

  def coast_floor(self, speed: float, pitch: float) -> float:
    """The gentlest slowing allowed: the car's own coast, never gentler than ROLL_MIN_DECEL (a descent still slows)."""
    return min(free_accel(self.fit, speed, pitch), -ROLL_MIN_DECEL)

  def model_floor(self, *, allowed: bool, speed: float, pitch: float, need: bool) -> float | None:
    """Coast instead of braking for the model's (e2e) candidate: its floor, or None when slowing is needed or not allowed."""
    if not (allowed and self.enabled and not need and all(map(math.isfinite, (speed, pitch))) and
            speed >= MIN_SET_SPEED and abs(pitch) <= MAX_PITCH):
      return None
    return self.coast_floor(speed, pitch)

  def cruise_speed(self, predicted: float, speed: float, target: float) -> float:
    """The speed the cruise candidate works from. The planner's predicted speed trails a slowing car: on route 2b 6:38 it still read
    above the 25 mph target with the car under it, so the braking went on down to 23. Under the target it never counts as above it."""
    return min(predicted, target) if self.enabled and speed < target else predicted
