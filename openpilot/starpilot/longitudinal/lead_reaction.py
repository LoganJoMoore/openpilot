"""Smoother following behind a lead (verified Bosch-A Hondas, upstream planner).

The planner copies the lead's speed 2-5 s late, passes it and then corrects the other way: gas, brake, gas (routes 29 6:54, 2d 23:42, 43:33,
45:34 of 1d0dbbb037cf4572). Behind a lead whose speed drifts over 40 s the car swung 1.3 times as much as the lead. Three pieces:

1. gas_cap: no more gas than brings the car to the lead's speed and closes the spare gap. It only lowers gas and never brakes. The lead's
   speed counts what the camera model expects it to gain (its forecast was 25% closer than the radar's acceleration 4 s ahead), and Launch
   keeps the cap off after a stop until the gap has closed: with it the car fell back to 2.6 s behind a lead that pulled away (was 2.1 s).
2. gentle_brake: while next to no braking is needed, no harder braking than a gentle return to the gap.
3. PlanSmoothness: a smoother lead plan while next to no braking is needed.

2 and 3 stop within one cycle once brake_need says real braking is needed, the gap is short or the camera sees a slower lead. All are off
below GAS_V_MPS[0] (stop and go). Simulation on logged drives and made-up hard brakes only, not road tested."""
import math

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA

# gas_cap
STOP_M = 6.0                # m, the MPC's standstill gap
GAS_TAU_S = 7.0             # s to take the speed difference out over
GAS_CLOSE_S = 25.0          # s to close the gap beyond the following distance over
GAS_LOOK_S = 2.0            # s ahead; the speed the camera expects the lead to gain by then ...
GAS_LOOK_SHARE = 0.9        # ... counts this much ...
GAS_LOOK_MAX = 4.0          # m/s; ... and at most this
LOOK_PROB = 0.5             # least model probability, and how far the camera's range may be off: max(m, share of the range)
LOOK_MATCH = (6.0, 0.2)
GAS_FLOOR = -0.05           # m/s^2; the cap never goes below about a coast
GAS_V_MPS = (8.0, 12.0)     # off below the first speed, all of it from the second
# Launch
LAUNCH_V_MPS = (5.0, 15.0)  # a launch starts below the first speed and cannot end below the second
LAUNCH_GAP_S = 0.1          # s; it ends once the gap is within this of the following distance ...
LAUNCH_PULL = 0.5           # m/s; ... and the lead is no more than this faster
LAUNCH_LOST_S = 2.0         # s without a lead that end it; one lost reading at 17 mph on route 29 8:18 must not
# gentle_brake
EASE_TAU_S = 5.0            # s to take the speed difference out over ...
EASE_CLOSE_S = 15.0         # ... and to open the missing gap over
EASE_NEED = (0.1, 0.35)     # m/s^2 of braking needed: gentle up to the first, the planner's own braking from the second
EASE_GAP_S = (1.0, 1.2)     # s; the planner's own braking below the first gap, gentle from the second ...
EASE_GAP_SHARE = (0.65, 0.85)  # ... and the same for the share of the following distance that is there
# plan smoothness
SMOOTH_FACTOR = 4.0         # the lead MPC's jerk factor while little braking is needed (its own: 0.5 aggressive, 1.0 standard / relaxed)
SMOOTH_NEED = (0.05, 0.35)  # m/s^2 of braking needed: smoothest up to the first, the personality's own factor from the second
SMOOTH_GAP_S = (1.1, 1.5)   # s; the personality's own factor below the first gap_ahead, smoothest from the second
SMOOTH_PULL_AWAY = (1.5, 3.5)  # m/s; a lead faster than us by the second (counting NEED_LOOK_S of its speeding up) gets the personality's factor
SMOOTH_RISE = 1.0           # per s; it gets smoother this fast, and stops at once
# brake_need
NEED_GAP = (0.7, 4.0)       # s, m; the gap that braking has to keep
NEED_LOOK_S = 1.5           # s the lead's present braking is assumed to go on
GAP_LOOK_S = 5.0            # s; gap_ahead looks this far, so that the car does not drift into a short gap while everything is still calm
LEAD_BRAKES = (-1.3, -0.7)  # m/s^2; a lead braking harder than the first always gets the planner's own braking


def _ramp(x: float, zero: float, one: float) -> float:
  return min(max((x - zero) / (one - zero), 0.0), 1.0)


def expected_gain(lead, model_leads, index: int) -> float:
  """The speed (m/s) the camera model expects this lead to gain in GAS_LOOK_S; 0.0 without a gain or a model lead at the same range."""
  if not lead.present or index >= len(model_leads):
    return 0.0
  model = model_leads[index]
  if not model.prob > LOOK_PROB or not len(model.x) or len(model.v) < 2 or len(model.v) != len(model.t):
    return 0.0
  d = float(lead.dRel)
  if not abs(float(model.x[0]) - RADAR_TO_CAMERA - d) <= max(LOOK_MATCH[0], LOOK_MATCH[1] * d):
    return 0.0
  gain = GAS_LOOK_SHARE * (float(np.interp(GAS_LOOK_S, model.t, model.v)) - float(model.v[0]))
  return min(max(gain, 0.0), GAS_LOOK_MAX) if math.isfinite(gain) else 0.0


def _spare(lead, t_follow: float) -> float:
  return float(lead.dRel) - (t_follow * float(lead.vLead) + STOP_M)


def gas_cap(leads, target: float, v_ego: float, t_follow: float, signal: bool = False, model_leads=()) -> float:
  """`target` (m/s^2), lowered to the cap of the most limiting lead."""
  if signal or target <= GAS_FLOOR or v_ego <= GAS_V_MPS[0]:
    return target
  cap = math.inf
  for i, lead in enumerate(leads):
    if not lead.present:
      continue
    d, v = float(lead.dRel), float(lead.vLead)
    if math.isfinite(d) and math.isfinite(v):
      cap = min(cap, (v + expected_gain(lead, model_leads, i) + _spare(lead, t_follow) / GAS_CLOSE_S - v_ego) / GAS_TAU_S)
  if cap >= target:
    return target
  return target + _ramp(v_ego, *GAS_V_MPS) * (max(cap, GAS_FLOOR) - target)


class Launch:
  """True from a (near) stop until the car has caught up with the lead."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.active = False
    self.lost_s = 0.0

  def update(self, leads, v_ego: float, t_follow: float, reset: bool = False) -> bool:
    leads = [lead for lead in leads if lead.present]
    self.lost_s = 0.0 if leads else self.lost_s + self.dt
    if reset:
      self.active = False
    elif v_ego < LAUNCH_V_MPS[0]:
      self.active = True
    elif not leads:
      self.active = self.active and self.lost_s < LAUNCH_LOST_S
    elif self.active and v_ego > LAUNCH_V_MPS[1]:
      caught_up = (min(_spare(lead, t_follow) for lead in leads) / v_ego < LAUNCH_GAP_S and
                   min(float(lead.vLead) for lead in leads) - v_ego < LAUNCH_PULL)
      self.active = not caught_up
    return self.active


def brake_need(lead, v_ego: float, camera_v: float | None = None) -> float:
  """The constant braking (m/s^2) that keeps NEED_GAP to this lead, if it goes on braking as it does now for NEED_LOOK_S."""
  v = float(lead.vLead)
  slow = v if camera_v is None else min(v, camera_v)
  closing = max(0.0, v_ego - slow) + max(0.0, -float(lead.aLeadK)) * NEED_LOOK_S
  return closing ** 2 / (2.0 * max(float(lead.dRel) - (NEED_GAP[0] * slow + NEED_GAP[1]), 1.0))


def gap_ahead(lead, v_ego: float) -> float:
  """The gap (s) to this lead now, less what the car closes in GAP_LOOK_S at the present speeds."""
  return (float(lead.dRel) - GAP_LOOK_S * max(0.0, v_ego - float(lead.vLead))) / max(v_ego, 5.0)


def _calm(lead, v_ego: float, camera_v: float | None, need: tuple[float, float]) -> float:
  """1 while next to no braking is needed for this lead, 0 once real braking is."""
  return min(1.0 - _ramp(brake_need(lead, v_ego, camera_v), *need), _ramp(float(lead.aLeadK), *LEAD_BRAKES))


def gentle_brake(leads, target: float, v_ego: float, t_follow: float, camera_v: float | None = None) -> float:
  """The lead candidate, braking no harder than a gentle return to the lead's speed and gap while little braking is needed. The MPC makes up
  a slightly short gap by dropping 3-4 mph under the lead's speed, which then takes gas again."""
  leads = [lead for lead in leads if lead.present]
  if target >= 0.0 or not leads or v_ego <= GAS_V_MPS[0]:
    return target
  weight, gentle, speed = _ramp(v_ego, *GAS_V_MPS), 0.0, max(v_ego, 5.0)
  for i, lead in enumerate(leads):
    camera = camera_v if i == 0 else None
    d, a = float(lead.dRel), min(float(lead.aLeadK), 0.0)
    v = float(lead.vLead) if camera is None else min(float(lead.vLead), camera)
    if not all(math.isfinite(x) for x in (d, v, a)):
      return target
    weight = min(weight, _calm(lead, v_ego, camera, EASE_NEED), _ramp(d / speed, *EASE_GAP_S),
                 _ramp(d / (t_follow * speed + STOP_M), *EASE_GAP_SHARE))
    gentle = min(gentle, (v + a + (d - (t_follow * v + STOP_M)) / EASE_CLOSE_S - v_ego) / EASE_TAU_S)
  return target + weight * max(0.0, gentle - target)


class PlanSmoothness:
  """The least jerk factor for the lead MPC. A high factor for good was too slow for a braking lead (18 more crashes in 320 simulated hard
  brakes), so it is high only while next to no braking is needed and drops to the personality's own within one cycle."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.factor = 0.0

  def update(self, leads, v_ego: float, camera_v: float | None = None, reset: bool = False) -> float:
    leads = [lead for lead in leads if lead.present]
    if reset or not leads or not all(math.isfinite(float(x)) for lead in leads for x in (lead.dRel, lead.vLead, lead.aLeadK)):
      self.factor = 0.0
      return self.factor
    weight = _ramp(v_ego, *GAS_V_MPS)
    for i, lead in enumerate(leads):
      weight = min(weight, _calm(lead, v_ego, camera_v if i == 0 else None, SMOOTH_NEED),
                   _ramp(gap_ahead(lead, v_ego), *SMOOTH_GAP_S))
    # the first lead pulling away: a smooth plan would add gas late and let the gap grow
    faster = float(leads[0].vLead) - v_ego + max(0.0, float(leads[0].aLeadK)) * NEED_LOOK_S
    weight = min(weight, 1.0 - _ramp(faster, *SMOOTH_PULL_AWAY))
    self.factor = min(weight * SMOOTH_FACTOR, self.factor + SMOOTH_RISE * self.dt)
    return self.factor
