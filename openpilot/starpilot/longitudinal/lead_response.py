"""Faster Lead Reaction: copies a speed change of the lead sooner, at every speed and for every personality (upstream planner only).

The setting is how many seconds sooner the car makes the same speed change as the lead. The MPC reacts mostly to the gap, which a speed
change of the lead only builds up over seconds (3-3.5 s later in simulation). Here the speed difference itself is added to the lead
candidate, which costs no steady gap: behind a lead at our speed nothing is added. Showing the MPC the lead's future instead gained 0.15 s
for a whole second of it (2027-01-02).
"""
import math

import numpy as np

from openpilot.starpilot.saved_source import read_saved

KEY = 'LeadReactionReduction'
DEFAULT = 0.0          # s (off), also the registry default (params_keys.h)
MAX_REDUCTION = 1.0    # s
# m/s^2 per m/s of speed difference that makes the setting true: the mean over six lead speed changes at 25-68 mph in simulation
GAIN_AT = (0.0, 0.25, 0.5, 0.75, 1.0)  # s, the setting
GAIN = ((1.25, (0.0, 0.033, 0.071, 0.120, 0.183)),  # by the personality's following time: aggressive, standard, relaxed
        (1.45, (0.0, 0.027, 0.054, 0.088, 0.130)),
        (1.75, (0.0, 0.024, 0.050, 0.082, 0.124)))
STOP_M = 6.0           # m, the MPC's standstill gap
MAX_ADD = 1.0          # m/s^2, both ways
FAR_S = (1.0, 2.5)     # s of spare gap; all of it up to the first, nothing from the second: a far lead is left to the MPC
CLOSE_IN = (12.0, 1.5)  # s, m/s; a spare gap may be closed at (gap / first) m/s, at most the second, without being braked for
NEAR = (0.6, 0.9)      # share of the wanted gap; no extra gas up to the first, all of it from the second
LEAD_BRAKES = (-1.0, -0.3)  # m/s^2; no extra gas behind a lead braking harder than the first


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


def _ramp(x: float, low: float, high: float) -> float:
  return min(max((x - low) / (high - low), 0.0), 1.0)


def gain(reduction: float, follow: float) -> float:
  """follow: the personality's own following time, before Closer Highway Following."""
  times, rows = zip(*GAIN, strict=True)
  return float(np.interp(follow, times, [np.interp(reduction, GAIN_AT, row) for row in rows]))


def _added(lead, v_ego: float, t_follow: float, k: float) -> float:
  d, v_lead, a_lead = float(lead.dRel), float(lead.vLead), float(lead.aLeadK)
  if not all(map(math.isfinite, (d, v_lead, a_lead))):
    return 0.0
  wanted = t_follow * v_lead + STOP_M
  spare = d - wanted
  weight = 1.0 - _ramp(spare / max(v_ego, 5.0), *FAR_S)
  closing = v_ego - v_lead
  if closing > 0.0:
    return -min(k * weight * max(0.0, closing - min(max(spare, 0.0) / CLOSE_IN[0], CLOSE_IN[1])), MAX_ADD)
  return min(-k * closing * weight, MAX_ADD) * _ramp(d / wanted, *NEAR) * _ramp(a_lead, *LEAD_BRAKES)


class LeadResponse:
  def __init__(self):
    self.reduction = 0.0  # plannerd refreshes it
    self.added = 0.0

  def refresh(self, params) -> None:
    self.reduction = read_reduction(params)

  def update(self, leads, target: float, v_ego: float, t_follow: float, follow: float, *, allowed: bool = True,
             gas: bool = True) -> float:
    """The lead candidate with the speed difference added. The nearest lead may add gas, every lead may add braking.
    t_follow: the following time in use; follow: the personality's own.
    gas: False (FCW, stopping) leaves only the added braking, so that it does not drop out in an emergency."""
    self.added = 0.0
    if self.reduction <= 0.0 or not allowed or not all(map(math.isfinite, (target, v_ego, t_follow, follow))):
      return target
    present = sorted((lead for lead in leads if lead is not None and bool(lead.present)), key=lambda lead: float(lead.dRel))
    if not present:
      return target
    k = gain(min(self.reduction, MAX_REDUCTION), follow)
    added = [_added(lead, v_ego, t_follow, k) for lead in present]
    self.added = min(added) if min(added) < 0.0 else added[0]
    if not gas:
      self.added = min(self.added, 0.0)
    return target + self.added
