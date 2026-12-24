"""The angle-loop Accord's rack map.

The Accord on the angle-loop EPS firmware (39990-TVA,A16x / A34x) takes the angle it publishes on 0x14A as its setpoint,
and that angle is not linear in the road-wheel angle. VehicleModel steers in a centre-equivalent (linear) angle with one
steer ratio, so latcontrol_angle maps its angle through this table before sending it. The modified-EPS angle mode
(meps/) steers in the EPS's own rack-linear angle and needs no map, except a small measured one on the 5G CR-V.
"""

import math

from opendbc.car.honda.values import CAR, HondaFlags


def _piecewise(x, xp, fp):
  for x0, x1, f0, f1 in zip(xp, xp[1:], fp, fp[1:], strict=False):
    if x <= x1:
      return f0 + (f1 - f0) * (x - x0) / (x1 - x0)
  return fp[-1]


# Honda Accord on the angle-loop EPS firmware (39990-TVA,A16x / A34x). Measured, not traced: the overall ratio
# (wheel angle / road-wheel angle) by published wheel angle over 82 routes. Not measurements: 0-23 deg (pinned by
# convention, not identified), 31-61 deg (interpolated across two bins that failed the lag test), 236+ deg (frozen;
# above 303 deg the data is parking speed). A compensation curve for calc_curvature's k = d/L, not the rack's true
# geometry. Bands: shape +/-0.12, level +/-0.57.
_ACCORD_ANGLE_LOOP_RATIO_BP = [0, 23, 31, 61, 76, 95, 116, 151, 178, 227, 236, 303, 380]
_ACCORD_ANGLE_LOOP_RATIO = [16.88, 16.88, 16.88, 16.25, 15.97, 15.45, 15.03, 14.68, 14.45, 14.09, 14.25, 12.98, 12.31]
# The on-centre ratio every angle drive ran; CP.steerRatio, so the learner's seed. The map is relative to the centre.
ACCORD_ANGLE_LOOP_STEER_RATIO = 16.84

# The measured map above as (linear, published) axes: the served map unless Understeer Correction is on.
# An overall ratio R, not a local gain: the road wheels are at published / R(published) = linear / R(0).
ACCORD_ANGLE_LOOP_MEASURED_VGR_ANGLE_BP = [float(a) for a in (*range(_ACCORD_ANGLE_LOOP_RATIO_BP[-1] + 1), 500)]
ACCORD_ANGLE_LOOP_MEASURED_VGR_LINEAR_BP = [a * _ACCORD_ANGLE_LOOP_RATIO[0] / _piecewise(a, _ACCORD_ANGLE_LOOP_RATIO_BP, _ACCORD_ANGLE_LOOP_RATIO)
                                            for a in ACCORD_ANGLE_LOOP_MEASURED_VGR_ANGLE_BP]

# Traced: the published-angle correction table of the 39990-TVA-A160 image (V9B stock and the V300 angle PTM carry the
# same words; this table is not selected by the variant code). FUN_0003bd7c builds the rotor-linear angle (0.1 deg) as
#   lin = ((((acc >> 3) * [0xC613A]) >> 8) * [0xC6432]) >> 14        acc = accumulated resolver counts
# and FUN_0003e6d8 publishes 0x14A STEER_ANGLE = lin + C(acc), where FUN_0003e600 interpolates C (0.1 deg) over the
# index (|acc| * 45) >> 9 with X at 0xC6892 and Y at 0xC68A2, holding Y past the last knot.
# Checked on six torque-era routes of a 2.0T Touring car: the 0x18F rate word per deg/s of the published angle varies 20 % by
# angle band (6.9 at centre, 8.3 past 150 deg); per deg/s of the angle recovered with this table it is flat to 0.7 %.
# Against yaw rate on the V300 routes 98/99/9a (overall ratio by band, 45-150 deg) this table is within 1.2 %, the
# measured map within 1-3 %; past 180 deg the car quickens 2-5 % more than this table (linkage, not in the EPS) and
# less than the measured map's frozen tail (9 % at 300+ deg). Few samples there: parking speed only.
# Not checked: the A340 compile's table (the A34x family shares this flag).
# Served only with the HondaAngleUndersteerCorrection setting (default off): the measured map above stays the default.
# The words below are the update file's (V9B stock, V300 rev 2), which an EPS flashed with the angle PTM runs.
# Two units read before any flash (keys TVAA6 and TWAA1; page 0xC6000 CRC word 0xD895ECBA) carried a factory set
#   X [0, 784, 1162, 1503, 1858, 2284, 4340, 12160]   Y [0, 44, 60, 70, 75, 74, 49, -52]   0xC613A = 1157
# which differs by at most 0.4 deg of published angle below the last knot. The software id is the same for both, so
# the fork cannot tell which one an EPS holds.
_ACCORD_TVA_A160_C_X = [0, 784, 1162, 1503, 1858, 2284, 4340, 11513]  # 0xC6892, index units
_ACCORD_TVA_A160_C_Y = [0, 43, 59, 69, 73, 72, 45, -52]  # 0xC68A2, 0.1 deg added to the linear angle
_ACCORD_TVA_A160_K613A = 1159
_ACCORD_TVA_A160_K6432 = 900
# rotor-linear degrees per index unit: acc = index * 512 / 45, lin = acc * K613A * K6432 / (8 * 256 * 16384) tenths
_ACCORD_TVA_A160_DEG_PER_INDEX = (512 / 45) * _ACCORD_TVA_A160_K613A * _ACCORD_TVA_A160_K6432 / (8 * 256 * 16384) / 10


def _build_accord_tva_a160_rack(max_angle=500.0):
  """The firmware table alone: (centre-equivalent rack angle, published angle) knots, both in degrees."""
  rotor_bp = [x * _ACCORD_TVA_A160_DEG_PER_INDEX for x in _ACCORD_TVA_A160_C_X]
  angle_bp = [r + y / 10.0 for r, y in zip(rotor_bp, _ACCORD_TVA_A160_C_Y, strict=True)]
  # centre-equivalent: scale the rotor-linear axis so the map has unit slope on centre, as VehicleModel's one ratio expects
  centre_slope = angle_bp[1] / rotor_bp[1]
  rack_bp = [r * centre_slope for r in rotor_bp]
  if angle_bp[-1] < max_angle:  # C is held past its last knot: published and rotor-linear move one for one
    rack_bp.append(rack_bp[-1] + (max_angle - angle_bp[-1]) * centre_slope)
    angle_bp.append(max_angle)
  return rack_bp, angle_bp


def _accord_tangent(rack_deg, steer_ratio=ACCORD_ANGLE_LOOP_STEER_RATIO):
  """Rack angle -> the angle VehicleModel's linear curvature law needs for the same path.

  The road wheels sit at rack / R and the path curvature goes with tan(road wheel angle), where VehicleModel uses the
  angle itself. R * tan(rack / R) is the centre-equivalent angle whose linear curvature equals the true one; speed, slip
  and wheelbase cancel. 0.004 % at 10 deg, 1.5 % at 200 deg, 6 % at 400 deg of rack angle. On routes 98/99/9a the firmware table alone
  left -2.3 / -3.1 / -5.0 % at 178-227 / 227-303 / 303-400 deg; with this term -0.5 / +0.2 / +0.7 %.
  """
  return math.degrees(steer_ratio * math.tan(math.radians(rack_deg) / steer_ratio))


def _build_accord_tva_a160_inverse():
  rack_bp, knot_bp = _build_accord_tva_a160_rack()
  # one degree steps (plus the firmware knots) follow the tangent's curve between knots
  angle_bp = sorted({*(float(a) for a in range(int(knot_bp[-1]) + 1)), *knot_bp})
  linear_bp = [_accord_tangent(_piecewise(a, knot_bp, rack_bp)) for a in angle_bp]
  return linear_bp, angle_bp


ACCORD_ANGLE_LOOP_FIRMWARE_VGR_LINEAR_BP, ACCORD_ANGLE_LOOP_FIRMWARE_VGR_ANGLE_BP = _build_accord_tva_a160_inverse()


def get_honda_vgr_inverse(flags, understeer_correction=False):
  """The rack map for these CarParams flags, or None (only the angle-loop Accord has one).

  understeer_correction (the HondaAngleUndersteerCorrection setting) serves the firmware table with tangent geometry in
  place of the measured map.
  """
  if not int(flags) & int(HondaFlags.EPS_ANGLE_LOOP_FW):
    return None
  if understeer_correction:
    return ACCORD_ANGLE_LOOP_FIRMWARE_VGR_LINEAR_BP, ACCORD_ANGLE_LOOP_FIRMWARE_VGR_ANGLE_BP
  return ACCORD_ANGLE_LOOP_MEASURED_VGR_LINEAR_BP, ACCORD_ANGLE_LOOP_MEASURED_VGR_ANGLE_BP


# 5G CR-V on the modified-EPS angle mode. The EPS angle (0x6A2) is rack-linear, but the car's path is not linear in it: the
# gyro's curvature over the angle-based one (steady wheel, eight routes, 2026-12-15..23) is 1.00 at 15-40 deg, 1.05 at 40-80,
# 1.05 at 80-120, 1.07 at 120-170, 1.07 at 170-250 and 1.06 past that, the same left and right. Without it tight turns were
# driven 5-7 % tighter than asked and controlsState.curvature did not show it. Kept a little under the measurement.
CRV_5G_MEPS_GAIN_BP = [0., 30., 60., 100., 145., 250., 500.]
CRV_5G_MEPS_GAIN = [1.0, 1.0, 1.04, 1.05, 1.06, 1.065, 1.065]
CRV_5G_MEPS_ANGLE_BP = [float(a) for a in range(501)]
CRV_5G_MEPS_LINEAR_BP = [a * _piecewise(a, CRV_5G_MEPS_GAIN_BP, CRV_5G_MEPS_GAIN) for a in CRV_5G_MEPS_ANGLE_BP]


def get_meps_vgr_inverse(car_fingerprint):
  """The measured curvature map of a car on the modified-EPS angle mode, or None (only the 5G CR-V has one)."""
  return (CRV_5G_MEPS_LINEAR_BP, CRV_5G_MEPS_ANGLE_BP) if car_fingerprint == CAR.HONDA_CRV_5G else None


# Two coordinates, and it matters which one a value is in:
#
#   linear    centre-equivalent steering angle.  What VehicleModel produces from a
#             curvature using a single steer ratio, and the coordinate a steer ratio
#             and an angle offset are only meaningful in.
#   physical  the angle the EPS publishes as 0x14A STEER_ANGLE, i.e. what
#             CS.steeringAngleDeg carries.  The rack map takes linear -> physical.
#
# Vehicle dynamics and parameter learning belong in linear; actuator feedback and
# angle-indexed actuator maps belong in physical.

def vgr_linear_to_physical(linear_deg: float, inverse) -> float:
  """Centre-equivalent angle -> the angle the EPS will publish."""
  if inverse is None:
    return linear_deg
  linear_bp, angle_bp = inverse
  return math.copysign(float(_interp(abs(linear_deg), linear_bp, angle_bp)), linear_deg)


def vgr_physical_to_linear(physical_deg: float, inverse) -> float:
  """Published EPS angle -> centre-equivalent angle.  Inverse of the above.

  Both breakpoint arrays are monotonically increasing, so the same interpolation
  run with the axes swapped is an exact inverse at the knots.
  """
  if inverse is None:
    return physical_deg
  linear_bp, angle_bp = inverse
  return math.copysign(float(_interp(abs(physical_deg), angle_bp, linear_bp)), physical_deg)


def _interp(x, xp, fp):
  # Local so this module stays importable without numpy on the car-port side.
  if x <= xp[0]:
    return fp[0]
  if x >= xp[-1]:
    return fp[-1]
  lo, hi = 0, len(xp) - 1
  while hi - lo > 1:
    mid = (lo + hi) // 2
    if xp[mid] <= x:
      lo = mid
    else:
      hi = mid
  span = xp[hi] - xp[lo]
  if span <= 0:
    return fp[lo]
  return fp[lo] + (fp[hi] - fp[lo]) * (x - xp[lo]) / span
