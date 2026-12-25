"""Steady gas map for the CR-V 5G on the Bosch-A harness, replacing the learned gas and wind factors.

Why: the car does not change, the learned factors did. On six routes (00000028-0000002e, 143 min of clean gas driving above 40 mph) the
same gas gave the same force on every route (GAS_PER_ACCEL within 6 %) at every highway speed, while the learned gas factor
wandered between 0.64 and 1.2 (0.84 is right) and the wind factor made up for it. openpilot's own feedback is off for Bosch
Honda, so a wrong factor stayed in the gas for minutes: too much light braking and slowing more than asked.

  gas = (request + hill + coast_decel(v) + trim) * GAS_PER_ACCEL

Trim is a slow additive correction (10 s) from request minus measured acceleration, with the request delayed the way the car
delays it. It covers load, wind and a small slope error.

Below LOW_SPEED the car gives less for the same gas (about 700 units per m/s^2, but only 2 min of clean data), so the old lookup
stays with its factor held at LOW_GAS_FACTOR, the middle of what the learner had saved on those routes (0.79-1.21). Learning only
at low speed was tried in the simulation and drifted further off. Between LOW_SPEED and FULL_SPEED the two are blended. The first
second of a launch still uses the learned launch gain (bosch_launch.py). The saved factors are left alone.

Evidence: closed-loop simulation with the measured car on those routes, behind a lead: miss from the request 0.063 -> 0.048
m/s^2, braking 41 -> 32 s per 10 min. The miss stays lower with the map 12 % wrong; the braking gain needs the coast fit.
Not road tested.
"""
import math
from collections import deque

from opendbc.car import DT_CTRL
from opendbc.car.honda.values import CAR

STEADY_GAS_CARS = frozenset((CAR.HONDA_CRV_5G,))

GAS_PER_ACCEL = 1.0 / 0.00163  # gas units per m/s^2
COAST_C0 = 0.193    # m/s^2, level-road deceleration with the gas off: C0 + C2 * v^2
COAST_C2 = 2.49e-4
LOW_SPEED = 5.0     # m/s: old lookup with fixed factors only, below
FULL_SPEED = 9.0    # m/s: steady map only, above
LOW_GAS_FACTOR = 0.98
LOW_WIND_FACTOR = 1.0

DT = 2 * DT_CTRL    # the 50 Hz gas frames
CAR_DELAY_TICKS = 8  # 0.16 s from the gas command until the car starts to respond
CAR_LAG_S = 0.45    # s, first order after that
TRIM_RATE = 0.1     # 1/s
TRIM_MAX = 0.15     # m/s^2


def coast_decel(v_ego: float) -> float:
  return COAST_C0 + COAST_C2 * v_ego * v_ego


def steady_weight(v_ego: float) -> float:
  """0: old lookup, 1: steady map."""
  return min(1.0, max(0.0, (v_ego - LOW_SPEED) / (FULL_SPEED - LOW_SPEED)))


class SteadyGas:
  def __init__(self):
    self.trim = 0.0
    self._delayed: deque = deque(maxlen=CAR_DELAY_TICKS + 1)
    self._expected = 0.0

  def update(self, accel: float, a_ego: float, active: bool, learn: bool):
    """One tick. active: openpilot is driving the pedals. learn: gas is on and not limited, so the error belongs to the map."""
    if not (math.isfinite(accel) and math.isfinite(a_ego)):
      return
    if not active or not self._delayed:
      # start from what the car does now, so taking over from the driver or a stop is not an error
      self._delayed.clear()
      self._delayed.extend([accel] * (CAR_DELAY_TICKS + 1))
      self._expected = a_ego
      return
    self._delayed.append(accel)
    self._expected += DT / (CAR_LAG_S + DT) * (self._delayed[0] - self._expected)
    if learn:
      self.trim = min(TRIM_MAX, max(-TRIM_MAX, self.trim + TRIM_RATE * DT * (self._expected - a_ego)))

  def force(self, accel: float, hill: float) -> float:
    """Wanted acceleration including the slope and the trim; at or below -coast_decel the gas is off."""
    return accel + hill + self.trim

  def gas(self, force: float, v_ego: float, gas_max: float) -> float:
    return min(gas_max, max(0.0, (force + coast_decel(v_ego)) * GAS_PER_ACCEL))
