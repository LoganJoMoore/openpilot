"""Eases off the gas behind a lead before the car is faster than it (verified Bosch-A Hondas, upstream planner).

The planner's own gas follows the lead's speed 2-5 s late: it still speeds up when the lead has stopped pulling away, passes the lead's
speed and then has to brake (routes 29 6:54, 2d 23:42, 43:33, 45:34 of 1d0dbbb037cf4572). This caps the gas at what brings the car to the
lead's speed, plus whatever closes the spare gap, over GAS_TAU_S. It only ever lowers gas: it never brakes, never touches a braking
request, and does nothing below GAS_V_MPS[0] (stop and go) or while a turn signal is on (passing)."""
import math

STOP_M = 6.0                # m, the MPC's standstill gap
GAS_TAU_S = 6.0             # s to take the speed difference out over
GAS_CLOSE_S = 15.0          # s to close the gap beyond the following distance over
GAS_FLOOR = -0.05           # m/s^2; the cap never goes below about a coast
GAS_V_MPS = (8.0, 12.0)     # off below the first speed, all of it from the second


def gas_cap(leads, target: float, v_ego: float, t_follow: float, signal: bool = False) -> float:
  """`target` (m/s^2), lowered to the cap of the most limiting lead."""
  if signal or target <= GAS_FLOOR or v_ego <= GAS_V_MPS[0]:
    return target
  cap = math.inf
  for lead in leads:
    if not lead.present:
      continue
    d, v = float(lead.dRel), float(lead.vLead)
    if math.isfinite(d) and math.isfinite(v):
      spare = d - (t_follow * v + STOP_M)
      cap = min(cap, (v + spare / GAS_CLOSE_S - v_ego) / GAS_TAU_S)
  if cap >= target:
    return target
  weight = min((v_ego - GAS_V_MPS[0]) / (GAS_V_MPS[1] - GAS_V_MPS[0]), 1.0)
  return target + weight * (max(cap, GAS_FLOOR) - target)
