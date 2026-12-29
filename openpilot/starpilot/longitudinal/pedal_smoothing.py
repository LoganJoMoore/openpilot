"""Pedal smoothing: less gas / brake back-and-forth, always on for verified Bosch-A Hondas (radar on or vision-only).

1. gas_rise: gas builds at a limited rate and a light brake lets off gently. Inside the planner loop, so the plan knows about it.
2. CommandFilter: with no car ahead, small moves of the final command are followed slowly, big ones at once. Only what the car gets: the
   planner keeps its own value.
3. soft_launch: from a stop the gas builds in about half a second instead of jumping (-0.25 to +1.36 in 0.2 s on route 2c 4:37).

Behind a car the command is the planner's own: filtering it there, averaging the lead's speed and holding small moves made the car lag the
lead and swing past its speed (removed 2026-12-28, see lead_reaction.py). A brake request is never delayed or reduced."""
import math

from openpilot.common.realtime import DT_MDL
from openpilot.starpilot.longitudinal.bosch_a_toggles import vehicle_supported

MIN_SPEED = 4.5             # m/s; below this nothing is shaped (stops and launches)
# gas_rise
GAS_JERK = 0.55             # m/s^3, gas building at speed ...
GAS_JERK_LOW = 1.0          # ... at low speed, and at least this with a turn signal on
GAS_JERK_LOW_V = 8.0        # m/s; GAS_JERK_LOW up to here ...
GAS_JERK_V = 12.0           # ... GAS_JERK from here
TURN_JERK = 1.5             # m/s^3, right after a car ahead has turned off (lead_reaction.TurnedOff), like a launch
LIGHT_BRAKE = -0.6          # m/s^2; a brake lighter than this lets off at LIGHT_BRAKE_JERK, a deeper one as before
LIGHT_BRAKE_JERK = 1.0      # m/s^3
COAST = -0.05               # m/s^2; above this the gas rate applies
# CommandFilter
RISE_TAU = 1.5              # s; a small rise is followed this slowly ...
RISE_FULL = 0.6             # m/s^2; ... and one this big at once
EASE_MIN_SPEED = 8.0        # m/s
EASE_TAU = 2.0              # s; small gas moves are eased both ways
EASE_RISE_FULL = 0.5        # m/s^2
EASE_FALL_FULL = 0.3        # m/s^2
EASE_FLOOR = -0.1           # m/s^2; a request below this is a brake request: passes at once
HANDOVER_JERK = 1.0         # m/s^3; when a car appears ahead, what the filter still held back is given at this rate
EASE_MAX_ABOVE = 0.1        # m/s^2; never command more than this above the request
# soft_launch
LAUNCH_STEP = 0.3           # m/s^2 at once ...
LAUNCH_JERK = 1.5           # m/s^3; ... and the rest at this rate, up to MIN_SPEED
# boost_share
BOOST_BRAKE = -0.2          # m/s^2; no Accel Boost from here down, all of it from 0 up ...
BOOST_SLOW_V = (6.0, 11.0)  # m/s; ... below the first speed, as before from the second (at speed it only added gas / brake movement)


def _ramp(x: float, zero: float, one: float) -> float:
  return min(max((x - zero) / (one - zero), 0.0), 1.0)


def _follow(prev: float, target: float, dt: float, tau: float, full: float) -> float:
  """Move toward target: a small difference with time constant tau, a difference of `full` or more at once."""
  err = target - prev
  return prev + err * max(dt / (tau + dt), min(1.0, abs(err) / full))


def gas_rise(prev: float, target: float, v_ego: float, blinker: bool, dt: float = DT_MDL, turned_off: bool = False) -> float:
  """The target with its rise limited; prev is last cycle's planner target. Never above target, and a lower target passes unchanged."""
  if target <= prev or v_ego < MIN_SPEED:
    return target
  jerk = GAS_JERK_LOW + (GAS_JERK - GAS_JERK_LOW) * _ramp(v_ego, GAS_JERK_LOW_V, GAS_JERK_V)
  if blinker:
    jerk = max(jerk, GAS_JERK_LOW)
  if turned_off:
    jerk = max(jerk, TURN_JERK)
  if prev >= COAST:
    return min(target, prev + jerk * dt)
  if prev >= LIGHT_BRAKE:
    target = min(target, prev + max(LIGHT_BRAKE_JERK, jerk if turned_off else 0.0) * dt)
  return min(target, max(COAST, prev + jerk * dt))


def boost_share(model_accel: float, v_ego: float) -> float:
  """Share of Accel Boost that is kept. Its constant part was also added while the model asked to brake: on route 2b 10:52 and 11:17 it
  turned the model's -0.3 into -0.05 and the car crept toward two red lights."""
  return max(_ramp(model_accel, BOOST_BRAKE, 0.0), _ramp(v_ego, *BOOST_SLOW_V))


def soft_launch(prev: float, target: float, v_ego: float, dt: float = DT_MDL) -> float:
  """The target with the first gas after a stop building at LAUNCH_JERK. A lower target passes unchanged."""
  if v_ego >= MIN_SPEED or target <= LAUNCH_STEP:
    return target
  return min(target, max(prev, LAUNCH_STEP) + LAUNCH_JERK * dt)


class CommandFilter:
  """The command for the car from the planner's target; see the module docstring."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.rise: float | None = None   # after the slow small rises
    self.out: float | None = None    # after the easing
    self.held = 0.0                  # what is held back of the target

  def update(self, target: float, v_ego: float, *, lead: bool, reset: bool) -> float:
    if reset or v_ego < MIN_SPEED or self.rise is None or self.out is None or not math.isfinite(target):
      self.rise = self.out = target if math.isfinite(target) else None
      self.held = 0.0
      return target
    if lead:
      self.held = max(0.0, self.held - HANDOVER_JERK * self.dt)
      self.rise = self.out = target - self.held
      return self.out
    self.rise = _follow(self.rise, target, self.dt, RISE_TAU, RISE_FULL) if target > self.rise else target
    falls = self.rise < self.out
    if v_ego < EASE_MIN_SPEED or (falls and target <= EASE_FLOOR):
      self.out = self.rise
    else:
      self.out = _follow(self.out, self.rise, self.dt, EASE_TAU, EASE_FALL_FULL if falls else EASE_RISE_FULL)
      self.out = min(self.out, target + EASE_MAX_ABOVE)
    self.held = max(0.0, target - self.out)
    return self.out


class PedalSmoothing:
  """The pieces for the upstream planner; every method passes its input through on any other car."""
  def __init__(self, CP, dt: float = DT_MDL):
    self.enabled = vehicle_supported(CP)
    self.dt = dt
    self.command = CommandFilter(dt)

  def boost(self, model_accel: float, boosted: float, v_ego: float) -> float:
    """The boosted model target with the boost faded out while the model asks to brake at low speed."""
    return boosted if not self.enabled else model_accel + (boosted - model_accel) * boost_share(model_accel, v_ego)

  def limit_rise(self, prev: float, target: float, v_ego: float, blinker: bool, reset: bool, standstill: bool = False,
                 turned_off: bool = False) -> float:
    if reset or not self.enabled:
      return target
    target = soft_launch(prev, target, v_ego, self.dt)
    return target if standstill else gas_rise(prev, target, v_ego, blinker, self.dt, turned_off)

  def output(self, target: float, v_ego: float, leads, *, reset: bool) -> float:
    return target if not self.enabled else self.command.update(target, v_ego, lead=any(lead.present for lead in leads), reset=reset)
