"""Slower into curves for verified Bosch-A Hondas (upstream planner, Experimental Mode's model target only).

Route 31 7:11: the car reached a sharp construction curve at 41 mph. Accel Boost had added 0.15-0.4 m/s^2 for 20 s, part of it while the model
already asked to slow; Curve Speed then took off a fixed 0.5 m/s^2 at most, and steering ran into its 3 m/s^2 lateral limit. Two pieces:

1. curve_need: the braking that brings the car to a speed the steering can hold at every point of the model's path. Used when it is more than
   the model asks for; it never lets off a brake.
2. boost_share: no Accel Boost while the model's path bends, sooner when the model also eases off below the set speed.

Both only see what the model sees: a curve it finds late is still found late. Replay and simulation only, not road tested."""
import math

from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.realtime import DT_MDL

# curve_need
CURVE_LAT = 2.5             # m/s^2 in the curve; steering is limited to 3.0 (drive_helpers.MAX_LATERAL_ACCEL_NO_ROLL)
CURVE_LAT_RANGE = (1.5, 3.0)  # m/s^2, with the road's bank added
HORIZON_S = 6.0             # s of the plan, like Curve Speed
DELAY_S = 0.3               # s until the brakes act
MIN_ROOM_S = 1.5            # s; a point nearer than this counts as this far: no slam for a small excess already in the curve
NEED = (0.5, 1.0)           # m/s^2; a need up to the first is left to the model, all of it from the second
MAX_BRAKE = 3.0             # m/s^2
MIN_V = (6.0, 9.0)          # m/s; off below the first speed (turns at intersections), all of it from the second
NEED_TAU = 0.12             # s, averaged twice: far along the plan the need jumps by 0.5 m/s^2 from frame to frame, and the brake followed in steps
BUILD_JERK = 3.0            # m/s^3, the curve brake building ...
EASE_JERK = 1.5             # m/s^3; ... and letting off
# boost_share
BOOST_LAT = (1.2, 2.0)      # m/s^2 along the plan: all of the boost up to the first, none from the second (from 0.8 it cost 1.6 mph in
                            # a gentle highway bend, route 32 38:20)
BOOST_EASE = (-0.1, 0.05)   # m/s^2 asked by the model: none up to the first, all of it from the second ...
BOOST_EASE_LAT = (0.3, 0.6)  # m/s^2 along the plan: ... only where the road starts to bend (on straight roads it made the car sag below the set speed) ...
BOOST_ROOM = (1.0, 2.0)     # m/s below the set speed: ... from the second; at the set speed the cruise target is in charge


def _ramp(x: float, zero: float, one: float) -> float:
  return min(max((x - zero) / (one - zero), 0.0), 1.0)


def curve_need(xs, vs, yaw_rates, ts, v_ego: float, roll: float) -> float:
  """Braking (m/s^2, >= 0) needed to be slow enough at every point of the plan. Bad data: 0."""
  need = 0.0
  for x, v, yaw_rate, t in zip(xs, vs, yaw_rates, ts, strict=False):
    if t > HORIZON_S:
      break
    if not (math.isfinite(x) and math.isfinite(v) and math.isfinite(yaw_rate)):
      return 0.0
    curvature = yaw_rate / max(v, 1.0)
    if abs(curvature) < 1e-4:
      continue
    lat = min(max(CURVE_LAT + math.copysign(1.0, curvature) * roll * ACCELERATION_DUE_TO_GRAVITY, CURVE_LAT_RANGE[0]), CURVE_LAT_RANGE[1])
    room = max(x - v_ego * DELAY_S, v_ego * MIN_ROOM_S, 1.0)
    need = max(need, (v_ego ** 2 - lat / abs(curvature)) / (2.0 * room))
  return need


def plan_lat(vs, yaw_rates, roll: float) -> float:
  """The highest lateral acceleration along the plan (m/s^2); infinite for bad data, so nothing is added then."""
  lat = [abs(v * r - roll * ACCELERATION_DUE_TO_GRAVITY) for v, r in zip(vs, yaw_rates, strict=False)]
  return max(lat, default=math.inf) if all(map(math.isfinite, lat)) else math.inf


class CurveBrake:
  def __init__(self, enabled: bool, dt: float = DT_MDL):
    self.enabled = enabled
    self.dt = dt
    self.need_1 = 0.0  # averaged once ...
    self.need = 0.0  # ... and twice
    self.brake = 0.0  # what the curve asks for

  def reset(self) -> None:
    self.need_1 = self.need = self.brake = 0.0

  def limit(self, target: float, model, v_ego: float, roll: float, reset: bool) -> float:
    """The model target, or the braking the curve ahead needs when that is more."""
    if not self.enabled or reset or not (math.isfinite(v_ego) and math.isfinite(roll)):
      self.reset()
      return target
    need = curve_need(model.position.x, model.velocity.x, model.orientationRate.z, model.position.t, v_ego, roll)
    gain = self.dt / (NEED_TAU + self.dt)
    self.need_1 += (min(need, MAX_BRAKE) - self.need_1) * gain  # capped: one wild frame stays under NEED
    self.need += (self.need_1 - self.need) * gain
    brake = self.need * _ramp(self.need, *NEED) * _ramp(v_ego, *MIN_V)
    self.brake = min(max(brake, self.brake - EASE_JERK * self.dt), self.brake + BUILD_JERK * self.dt)
    return min(target, -self.brake) if self.brake > 0.0 else target

  def boost_share(self, model, model_accel: float, v_ego: float, v_target: float, roll: float) -> float:
    """Share of Accel Boost that is kept."""
    if not self.enabled:
      return 1.0
    lat = plan_lat(model.velocity.x, model.orientationRate.z, roll)
    easing = (1.0 - _ramp(model_accel, *BOOST_EASE)) * _ramp(lat, *BOOST_EASE_LAT) * _ramp(v_target - v_ego, *BOOST_ROOM)
    return (1.0 - _ramp(lat, *BOOST_LAT)) * (1.0 - easing)
