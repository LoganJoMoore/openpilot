"""Lead comfort on a Bosch-A Honda with the radar on (upstream planner): brake later for a far moving lead, no gas when too close.

far_lead_floor: the MPC wants its full time gap back early, so on routes 26 (41:41, 52:53) and 27 (30:23) it braked 0.3-0.7
m/s^2 for leads 50-90 m ahead when 0.1-0.4 was enough, with the model asking for none. While the lead is moving and there is
room beyond the following gap, the lead candidate brakes no harder than NEED_MULT times the constant decel that matches the
lead's speed at the following gap. A lead that keeps closing raises that need, so the MPC's own brake returns by itself.

near_lead_cap: route 27 14:28 closed to 6.6 m at 17 mph while the MPC still asked +0.3, because the model expected the lead to
keep speeding up. Under NEAR_V the target is capped by the gap and speed difference as they are now. Route 37 37:09: creeping at
6 mph 7 m behind a lead it still asked +0.4, the lead braked and the driver had to; so at creeping speed the cap starts sooner, and the
camera's distance counts when it is the shorter one (there the radar read 2 m more).

Both change only the plan; radar points, should_stop and the model's own braking are untouched. Log replay only, not driven.
"""
import math

import numpy as np

STOP_M = 6.0            # mpc.STOP_DISTANCE
FAR_MIN_V = 13.5        # m/s
FAR_MIN_V_LEAD = 8.0    # m/s, a lead that is really moving
FAR_MIN_TTC = 7.0       # s
FAR_FADE_TTC = 2.0      # s, eases in over this much more TTC
FAR_MAX_LEAD_DECEL = 1.2  # m/s^2, a lead braking harder is left to the MPC
FAR_LOOKAHEAD = 1.5     # s the lead's present braking is assumed to go on
FAR_FADE_S = 0.4        # s of gap beyond the following gap over which it eases in
FAR_MIN_ROOM = 5.0      # m
NEED_MULT = 1.15
NEAR_V = (2.0, 13.0)    # m/s; below it the stop gap's crawl cap owns the gas, above it the MPC does
NEAR_GAP_M, NEAR_GAP_S = 4.0, 0.8
NEAR_CREEP_M = 6.0      # m, instead of NEAR_GAP_M at creeping speed: the distance the car stops at
NEAR_CREEP_V = (5.0, 9.0)  # m/s, creeping below the first, NEAR_GAP_M from the second
NEAR_CAMERA_M = 3.0     # m the camera's distance may be shorter than the radar's and still be the same car
NEAR_BASE, NEAR_K_V, NEAR_K_D = 0.3, 0.7, 0.3
NEAR_MIN = -0.6         # m/s^2, never brakes harder than this by itself


def _leads(leads):
  out = [lead for lead in leads if lead is not None and bool(getattr(lead, 'present', False))]
  return out if all(math.isfinite(float(v)) for lead in out for v in (lead.dRel, lead.vLead, lead.aLeadK)) else []


def far_lead_floor(leads, target: float, v_ego: float, t_follow: float, camera_v: float | None = None) -> float:
  """The lead candidate, let off to what the worst present lead needs. camera_v: the model's speed for the lead, if sure."""
  leads = _leads(leads)
  if target >= 0.0 or not leads or v_ego < FAR_MIN_V:
    return float(target)
  floor, weight = 0.0, 1.0
  for lead in leads:
    d, v_lead, decel = float(lead.dRel), float(lead.vLead), max(0.0, -float(lead.aLeadK))
    if camera_v is not None and math.isfinite(camera_v):
      v_lead = min(v_lead, camera_v)  # the radar speed can lag a braking lead
    if not bool(getattr(lead, 'radar', False)) or v_lead < FAR_MIN_V_LEAD or decel > FAR_MAX_LEAD_DECEL:
      return float(target)
    room = d - (t_follow * v_lead + STOP_M)
    closing = max(0.0, v_ego - v_lead)
    ttc = d / max(closing, 0.1)
    weight = min(weight, float(np.clip(room / (FAR_FADE_S * v_ego), 0.0, 1.0)), float(np.clip((ttc - FAR_MIN_TTC) / FAR_FADE_TTC, 0.0, 1.0)))
    if closing > 0.0:
      closing += decel * FAR_LOOKAHEAD
    floor = min(floor, -NEED_MULT * closing ** 2 / (2.0 * max(room, FAR_MIN_ROOM)))
  return float(target + weight * max(0.0, floor - target))


def near_lead_cap(leads, target: float, v_ego: float, camera_d: float | None = None) -> float:
  """The final target, capped while too close behind the nearest radar lead at low speed. It only lowers.
  camera_d: the model's distance to its first lead, from the radar, if sure."""
  radar = [lead for lead in _leads(leads) if bool(getattr(lead, 'radar', False)) and float(lead.dRel) > 0.0]
  if not radar or not NEAR_V[0] <= v_ego <= NEAR_V[1]:
    return float(target)
  lead = min(radar, key=lambda x: float(x.dRel))
  d = float(lead.dRel)
  if camera_d is not None and 0.0 < d - camera_d < NEAR_CAMERA_M:
    d = camera_d
  gap_m = float(np.interp(v_ego, NEAR_CREEP_V, (NEAR_CREEP_M, NEAR_GAP_M)))
  short = d - (gap_m + NEAR_GAP_S * v_ego)
  if short >= 0.0:
    return float(target)
  return float(min(target, max(NEAR_MIN, NEAR_BASE + NEAR_K_V * (float(lead.vLead) - v_ego) + NEAR_K_D * short)))
