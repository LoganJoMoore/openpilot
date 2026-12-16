"""Odyssey gas-response feedback loop: a delayed request-vs-aEgo error becomes an additive trim in gas counts.

Ported from pselden/opendbc commit 15e0dfe70d (opendbc/car/honda/odyssey.py, class OdysseyGasResponse, and how
carcontroller.py calls it). Upstream code by Paul Selden, ported from brikowski/opendbc. The constants below are the
source's numbers, unchanged.

Not road-validated on this fork. Static and replay tests only; it needs an Odyssey drive.

Ported: the 25-frame (0.5 s) request delay, the 0.3 s error filter, P 200 counts per m/s^2, I 200 counts per m/s^2 per
second, the 10 counts per frame slew, the warmup branch, the "residual must agree with the latest error" clip, anti-windup
on the integral, the withdrawal of added gas on qualified excess, and the -60 gas bridge (road-speed mild negative requests).
Not ported: the full brikowski domain state machine, grade compensation and the pitch-peak reset, the uphill gas cap (so the
500 counts per m/s^2 gain is never used; 200 always), the -200 mid-band trim, creep brake, coast learning (handled by
CivicCoastLearner), and the gear / shift-activity drivetrain reset (carstate does not decode those signals here).
"""
import math
from collections import deque

import numpy as np

from opendbc.car import DT_CTRL
from opendbc.car.common.filter_simple import FirstOrderFilter

# Frozen switch. A module constant on purpose: a new Param needs the aarch64 params .so rebuilt.
ODYSSEY_GAS_RESPONSE_ENABLED = True

ODYSSEY_LOW_SPEED_DOMAIN_VEGO = 5.0
ODYSSEY_GAS_BRIDGE_ENTRY = -0.101
ODYSSEY_GAS_BRIDGE_COMMAND = -60.0

ODYSSEY_RESPONSE_ERROR_TAU = 0.3
ODYSSEY_RESPONSE_DELAY_FRAMES = 25  # 0.5 s Bosch longitudinal delay at 50 Hz
ODYSSEY_RESPONSE_MAX_COUNTS = 100.0
ODYSSEY_RESPONSE_COUNTS_PER_ACCEL = 200.0
ODYSSEY_RESPONSE_SLEW_COUNTS = 10.0
ODYSSEY_COAST_RELEASE_ERROR = 0.20
ODYSSEY_UPDATE_DT = DT_CTRL * 2  # the loop runs on the 50 Hz command frames only


class OdysseyGasResponse:
  """Compare delayed gas requests and response."""
  def __init__(self):
    self.correction = 0.0
    self.integral = 0.0
    self.requests = deque(maxlen=ODYSSEY_RESPONSE_DELAY_FRAMES + 1)
    self.error = FirstOrderFilter(0.0, ODYSSEY_RESPONSE_ERROR_TAU, ODYSSEY_UPDATE_DT, initialized=False)

  def reset(self):
    self.__init__()

  def update(self, request, aego, eligible, limits=(-ODYSSEY_RESPONSE_MAX_COUNTS, ODYSSEY_RESPONSE_MAX_COUNTS)):
    if not eligible or not all(math.isfinite(v) for v in (request, aego, *limits)):
      self.reset()
      return 0.0

    self.requests.append(request)
    lower, upper = limits
    if len(self.requests) > ODYSSEY_RESPONSE_DELAY_FRAMES:
      delayed_request = self.requests[0]
      residual = self.error.update(delayed_request - aego)
      # Delayed feedback must agree with the latest acceleration error.
      residual = float(np.clip(residual, min(request - aego, 0.0), max(request - aego, 0.0)))
      proportional = ODYSSEY_RESPONSE_COUNTS_PER_ACCEL * residual
      integral = float(np.clip(self.integral + ODYSSEY_RESPONSE_COUNTS_PER_ACCEL * residual * ODYSSEY_UPDATE_DT,
                               lower, upper))
      target = proportional + integral
      # Retain the offset at zero error without accumulating beyond usable gas authority.
      if lower <= target <= upper or (target > upper and residual < 0.0) or (target < lower and residual > 0.0):
        self.integral = integral
      target = float(np.clip(proportional + self.integral, lower, upper))
      if target > 0.0 and residual < -ODYSSEY_COAST_RELEASE_ERROR:
        # Withdraw added gas on qualified excess without discarding the learned offset.
        target = min(target, max(0.0, self.correction + proportional))
    else:
      # Observed excess acceleration can reduce gas before the delayed observer is ready.
      proportional = float(np.clip(ODYSSEY_RESPONSE_COUNTS_PER_ACCEL * min(request - aego, 0.0), lower, 0.0))
      target = float(np.clip(self.correction, lower, upper))
      # Scale withdrawal of an issued correction to the current reverse error.
      if (request - aego) * target < 0.0:
        target = float(np.clip(target + ODYSSEY_RESPONSE_COUNTS_PER_ACCEL * (request - aego), lower, max(target, 0.0)))
      if request < aego:
        target = min(target, max(self.correction, 0.0) + proportional)
      # Seed the offset after accounting for the current proportional reduction.
      self.integral = target - proportional
    self.correction = float(np.clip(target, self.correction - ODYSSEY_RESPONSE_SLEW_COUNTS,
                                    self.correction + ODYSSEY_RESPONSE_SLEW_COUNTS))
    return self.correction


def apply_gas_response(response, base_gas, request, aego, long_active, braking, gas_pressed, gas_max):
  """Additive trim on the base gas command, in counts. Returns the final gas in [0, gas_max].

  The loop is eligible only while long control is active, not braking, the driver is off the gas, and the base gas is
  positive; otherwise it resets (as the source does on its reset conditions) and the base gas passes through unchanged.
  Never makes a zero gas positive."""
  eligible = bool(long_active and not braking and not gas_pressed and base_gas > 0.0)
  correction = response.update(request, aego, eligible, limits=(-base_gas, gas_max - base_gas))
  if not eligible:
    return base_gas
  return float(np.clip(base_gas + correction, 0.0, gas_max))


def update_gas_bridge(accel, v_ego, gas_pedal_force, min_gas, long_active, braking, coast_withhold,
                      gas_pressed, previous_gas_positive, bridge_active) -> tuple[bool, float | None]:
  """Select the -60 pre-throttle bridge on road-speed mild negative requests coming from non-positive gas."""
  if (not long_active or braking or coast_withhold or gas_pressed or v_ego < ODYSSEY_LOW_SPEED_DOMAIN_VEGO or
      not math.isfinite(accel) or not math.isfinite(gas_pedal_force)):
    return False, None
  if ODYSSEY_GAS_BRIDGE_ENTRY <= accel < 0.0 and gas_pedal_force > min_gas and (bridge_active or not previous_gas_positive):
    return True, ODYSSEY_GAS_BRIDGE_COMMAND
  return False, None
