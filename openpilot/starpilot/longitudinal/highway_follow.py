"""Closer Highway Following: a shorter following time at highway speeds for every personality (upstream planner only).

The setting is the real time gap: with it, the car settles about (personality's time - setting) seconds behind a steady lead, e.g.
aggressive 1.25 s at 0.4 is 0.85 s. The MPC keeps STANDSTILL_M on top of its following time, which made that 1.05 s at 60 mph and the
setting look as if it stopped at 1 s, so that distance is taken out of the time here. Settings below WHOLE_CUT take out only their
share of it, so that a small setting stays a small change. Nothing changes up to FADE_SPEED[0]; all of it applies from FADE_SPEED[1].
The gap in meters therefore shrinks while speeding up through the fade. There is no minimum following time. The MPC's stopping
distance, braking comfort and danger-zone terms are unchanged.
"""
import math

from openpilot.common.constants import CV
from openpilot.starpilot.saved_source import read_saved

KEY = 'HighwayFollowReduction'
DEFAULT = 0.0                # s (off), also the registry default (params_keys.h)
MAX_REDUCTION = 0.5          # s; the full cut applies to every personality
STANDSTILL_M = 6.0           # m, the MPC's STOP_DISTANCE
WHOLE_CUT = 0.3              # s; from this setting on all of STANDSTILL_M counts as part of the gap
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
  cut = min(reduction, MAX_REDUCTION)
  if v_ego <= start:
    return base
  standstill = STANDSTILL_M / v_ego * min(1.0, cut / WHOLE_CUT)
  return base - (cut + standstill) * min(1.0, (v_ego - start) / (end - start))


class HighwayFollow:
  def __init__(self):
    self.reduction = 0.0  # plannerd refreshes it

  def refresh(self, params) -> None:
    self.reduction = read_reduction(params)

  def mpc_args(self) -> dict[str, float]:
    """Extra LongitudinalMpc.update arguments; empty (stock call) when off."""
    return {'follow_reduction': self.reduction} if self.reduction > 0.0 else {}
