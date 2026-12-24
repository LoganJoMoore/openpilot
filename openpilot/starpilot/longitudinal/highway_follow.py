"""Closer Highway Following: a shorter following time at highway speeds for every personality (upstream planner only).

The personality's following time is unchanged up to FADE_SPEED[0], shortened by the setting from FADE_SPEED[1] and faded in
between, but never so fast that the gap in meters shrinks as speed rises (a large setting is fully in a little above 60 mph). It never
goes below MIN_FOLLOW, and a time already below that is left alone. The MPC's stopping distance, braking
comfort and danger-zone terms are unchanged; the danger zone keeps its share of the shorter gap.
"""
import math

from openpilot.common.constants import CV
from openpilot.starpilot.saved_source import read_saved

KEY = 'HighwayFollowReduction'
DEFAULT = 0.15               # s, also the registry default (params_keys.h)
MAX_REDUCTION = 0.5          # s; MIN_FOLLOW caps it sooner for aggressive (0.25) and standard (0.45)
MIN_FOLLOW = 1.0             # s
FADE_SPEED = (45. * CV.MPH_TO_MS, 60. * CV.MPH_TO_MS)


def read_reduction(params) -> float:
  """The saved seconds; an absent key is the default, Safe Mode or an unusable value is no change."""
  try:
    if read_saved(params, 'SafeMode', 8) not in ((None, True), (b'0', True)):
      return 0.0
    raw, readable = read_saved(params, KEY, 32)
    seconds = DEFAULT if raw is None else float(raw)
  except (OSError, RuntimeError, TypeError, ValueError):
    return 0.0
  return seconds if readable and math.isfinite(seconds) and 0.0 <= seconds <= MAX_REDUCTION else 0.0


def follow_time(base: float, v_ego: float, reduction: float) -> float:
  if not all(map(math.isfinite, (base, v_ego, reduction))) or reduction <= 0.0:
    return base
  start, end = FADE_SPEED
  cut = min(reduction, MAX_REDUCTION, max(0.0, base - MIN_FOLLOW))
  if v_ego <= start or cut <= 0.0:
    return base
  target = base - cut * min(1.0, (v_ego - start) / (end - start))
  # A cut this large would make speed * time peak inside the fade and then drop: hold the peak gap until the full cut fits.
  peak = max(start, (base * (end - start) + cut * start) / (2.0 * cut))
  if v_ego > peak and peak < end:
    target = max(target, peak * (base - cut * (peak - start) / (end - start)) / v_ego)
  return target


class HighwayFollow:
  def __init__(self):
    self.reduction = 0.0  # plannerd refreshes it

  def refresh(self, params) -> None:
    self.reduction = read_reduction(params)

  def mpc_args(self) -> dict[str, float]:
    """Extra LongitudinalMpc.update arguments; empty (stock call) when off."""
    return {'follow_reduction': self.reduction} if self.reduction > 0.0 else {}
