"""Pedal smoothing: less gas / brake back-and-forth, always on for verified Bosch-A Hondas (radar on or vision-only).

49 bookmarks on CR-V routes 17, 1d, 1f, 20, 22, 23, 28 line up with gas and brake moving back and forth, not with single jumps: about 5.3
m/s^2 of movement a minute in the 20 s before a bookmark, 1.8 elsewhere. Three independent pieces:

1. gas_rise: gas builds at a limited rate and a light brake lets off gently. Inside the planner loop, so the plan knows about it.
2. CommandFilter: small moves of the final command are followed slowly, big ones at once. Only what the car gets: the planner keeps its own
   value (feeding the filtered one back made the gap drift by 15-22 m).
3. LeadAverage: with room to spare, the lead MPC follows the lead's recent average speed instead of every wiggle of the reading.

A brake request is never delayed or reduced by 1 and 2. 3 fades out when the gap is short, the closing time is short or the lead brakes, and
only the lead MPC sees it: Stock Brake Feel, the near-lead cap and the stop gap keep the raw lead. Replay and simulation only, not road tested."""
import math

from openpilot.common.realtime import DT_MDL
from openpilot.starpilot.longitudinal.bosch_a_toggles import vehicle_supported
from openpilot.starpilot.longitudinal.honda_bosch_a_long import _BoundedLead, _BoundedRadarState

MIN_SPEED = 4.5             # m/s; below this nothing is shaped (stops and launches)
# gas_rise
GAS_JERK = 0.55             # m/s^3, gas building at speed ...
GAS_JERK_LOW = 1.0          # ... at low speed, and at least this with a turn signal on
GAS_JERK_LOW_V = 8.0        # m/s; GAS_JERK_LOW up to here ...
GAS_JERK_V = 12.0           # ... GAS_JERK from here
LIGHT_BRAKE = -0.6          # m/s^2; a brake lighter than this lets off at LIGHT_BRAKE_JERK, a deeper one as before
LIGHT_BRAKE_JERK = 1.0      # m/s^3
COAST = -0.05               # m/s^2; above this the gas rate applies
# CommandFilter
RISE_TAU = 1.5              # s; a small rise is followed this slowly ...
RISE_FULL = 0.6             # m/s^2; ... and one this big at once
EASE_MIN_SPEED = 8.0        # m/s
EASE_TAU = 2.0              # s; without a lead in charge, small gas moves are eased both ways
EASE_RISE_FULL = 0.5        # m/s^2
EASE_FALL_FULL = 0.3        # m/s^2
EASE_FLOOR = -0.1           # m/s^2; a request below this is a brake request: passes at once
EASE_CLOSING = -1.0         # m/s; a lead closing faster than this: a lower request passes at once
EASE_MAX_ABOVE = 0.1        # m/s^2; never command more than this above the request
# boost_share
BOOST_BRAKE = -0.2          # m/s^2; no Accel Boost from here down, all of it from 0 up ...
BOOST_SLOW_V = (6.0, 11.0)  # m/s; ... below the first speed, as before from the second (at speed it only added gas / brake movement)
# LeadAverage
AVG_TAU = 4.0               # s
AVG_MAX = 1.0               # m/s; never farther than this from the reading
AVG_ACCEL_CUT = 0.7         # share of the lead's acceleration left out at full weight
AVG_RESET_V = 4.0           # m/s; a reading this far from the average starts it again: another car ...
AVG_RESET_D = 8.0           # m; ... and so does a range jump of more than max(this, AVG_RESET_D_FRAC * range)
AVG_RESET_D_FRAC = 0.15


def _ramp(x: float, zero: float, one: float) -> float:
  return min(max((x - zero) / (one - zero), 0.0), 1.0)


def _follow(prev: float, target: float, dt: float, tau: float, full: float) -> float:
  """Move toward target: a small difference with time constant tau, a difference of `full` or more at once."""
  err = target - prev
  return prev + err * max(dt / (tau + dt), min(1.0, abs(err) / full))


def gas_rise(prev: float, target: float, v_ego: float, blinker: bool, dt: float = DT_MDL) -> float:
  """The target with its rise limited; prev is last cycle's planner target. Never above target, and a lower target passes unchanged."""
  if target <= prev or v_ego < MIN_SPEED:
    return target
  jerk = GAS_JERK_LOW + (GAS_JERK - GAS_JERK_LOW) * _ramp(v_ego, GAS_JERK_LOW_V, GAS_JERK_V)
  if blinker:
    jerk = max(jerk, GAS_JERK_LOW)
  if prev >= COAST:
    return min(target, prev + jerk * dt)
  if prev >= LIGHT_BRAKE:
    target = min(target, prev + LIGHT_BRAKE_JERK * dt)
  return min(target, max(COAST, prev + jerk * dt))


def boost_share(model_accel: float, v_ego: float) -> float:
  """Share of Accel Boost that is kept. Its constant part was also added while the model asked to brake: on route 2b 10:52 and 11:17 it
  turned the model's -0.3 into -0.05 and the car crept toward two red lights."""
  return max(_ramp(model_accel, BOOST_BRAKE, 0.0), _ramp(v_ego, *BOOST_SLOW_V))


class CommandFilter:
  """The command for the car from the planner's target; see the module docstring."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.rise: float | None = None   # after the slow small rises
    self.out: float | None = None    # after the easing

  def update(self, target: float, v_ego: float, *, lead_in_charge: bool, closing: bool, reset: bool) -> float:
    if reset or v_ego < MIN_SPEED or self.rise is None or self.out is None or not math.isfinite(target):
      self.rise = self.out = target if math.isfinite(target) else None
      return target
    self.rise = _follow(self.rise, target, self.dt, RISE_TAU, RISE_FULL) if target > self.rise else target
    falls = self.rise < self.out
    if v_ego < EASE_MIN_SPEED or (falls and (lead_in_charge or closing or target <= EASE_FLOOR)):
      self.out = self.rise
    else:
      self.out = _follow(self.out, self.rise, self.dt, EASE_TAU, EASE_FALL_FULL if falls else EASE_RISE_FULL)
      self.out = min(self.out, target + EASE_MAX_ABOVE)
    return self.out


class LeadAverage:
  """leadOne with its recent average speed while there is room to spare; the raw lead otherwise."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.mean: float | None = None
    self.d = 0.0
    self.weight = 0.0  # for replay/debug

  def update(self, lead, v_ego: float):
    self.weight = 0.0
    if not lead.present:
      self.mean = None
      return lead
    d, v, a = float(lead.dRel), float(lead.vLead), float(lead.aLeadK)
    if not all(math.isfinite(x) for x in (d, v, a, v_ego)):
      self.mean = None
      return lead
    if self.mean is None or abs(v - self.mean) > AVG_RESET_V or abs(d - self.d) > max(AVG_RESET_D, AVG_RESET_D_FRAC * d):
      self.mean = v
    self.d = d
    self.mean += (v - self.mean) * self.dt / AVG_TAU
    speed = max(v_ego, 5.0)
    contact_s = d / max(speed - v, 0.1)
    self.weight = _ramp(d / speed, 1.5, 1.9) * _ramp(contact_s, 9.0, 13.0) * _ramp(a, -1.0, -0.5)
    if self.weight <= 0.0:
      return lead
    v_avg = v + self.weight * min(max(self.mean - v, -AVG_MAX), AVG_MAX)
    return _BoundedLead(lead, vLead=v_avg, vRel=float(lead.vRel) + v_avg - v, aLeadK=a * (1.0 - self.weight * AVG_ACCEL_CUT))


class PedalSmoothing:
  """The three pieces for the upstream planner; every method passes its input through on any other car."""
  def __init__(self, CP, dt: float = DT_MDL):
    self.enabled = vehicle_supported(CP)
    self.dt = dt
    self.command = CommandFilter(dt)
    self.average = LeadAverage(dt)

  def radar_state(self, radar_state, v_ego: float):
    """radarState for the lead MPC."""
    if not self.enabled:
      return radar_state
    lead = self.average.update(radar_state.leadOne, v_ego)
    return radar_state if lead is radar_state.leadOne else _BoundedRadarState(radar_state, lead, radar_state.leadTwo)

  def boost(self, model_accel: float, boosted: float, v_ego: float) -> float:
    """The boosted model target with the boost faded out while the model asks to brake at low speed."""
    return boosted if not self.enabled else model_accel + (boosted - model_accel) * boost_share(model_accel, v_ego)

  def limit_rise(self, prev: float, target: float, v_ego: float, blinker: bool, reset: bool) -> float:
    return target if reset or not self.enabled else gas_rise(prev, target, v_ego, blinker, self.dt)

  def output(self, target: float, v_ego: float, leads, *, lead_in_charge: bool, reset: bool) -> float:
    if not self.enabled:
      return target
    closing = any(lead.present and lead.vRel < EASE_CLOSING for lead in leads)
    return self.command.update(target, v_ego, lead_in_charge=lead_in_charge, closing=closing, reset=reset)
