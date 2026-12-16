"""Angle profiles: panda's vehicle-model row for each car the angle-mode EPS builds (0x15, 0x16) run on.

Panda (safety/modes/honda.h HONDA_ANGLE_VM_PARAMS) selects one with a 4-bit index next to the angle bit
(HondaSafetyFlags.ANGLE, 4096): bits 2:0 in safety param bits 15:13, bit 3 in param bit 8 (256), which is a profile
bit only with the angle bit set (otherwise it is the Nidec Odyssey TWN word). Every angle-mode car has a row: the EPS takes
and publishes (0x6A2, or its gateway / carry stand-ins) the rack-linear angle in steering-wheel degrees at the on-center
ratio, so the 3.6 m/s^2 angle is the standard vehicle model at that ratio. The angle bit with profile 0 is the Accord
angle-loop EPS firmware on Bosch (HondaFlags.EPS_ANGLE_LOOP_FW, its own rule), and on Nidec never steers. These rows and
the panda rows must match: test_honda.py checks both against this file.

Adding a car: the next free index, slip_factor = calc_slip_factor(VehicleModel(CP)) of that platform, steer_ratio = the
on-center ratio (what paramsd learns on that car's routes; not the CarSpecs ratio of a VGR rack), wheelbase = CarSpecs.
"""
from dataclasses import dataclass

from opendbc.car.honda.values import CAR, HondaSafetyFlags

ANGLE_PROFILE_SHIFT = 13
ANGLE_PROFILE_HI_BIT = 256   # profile bit 3, only with the angle bit (honda.h HONDA_PARAM_ANGLE_PROFILE_HI)
MAX_ANGLE_PROFILE = 15
_ANGLE_BIT = int(HondaSafetyFlags.ANGLE)
ISO_LATERAL_ACCEL = 3.0
MAX_LATERAL_ACCEL = ISO_LATERAL_ACCEL + 9.81 * 0.06  # panda's ~3.6 m/s^2 (road roll)
MAX_ANGLE_LINEAR = 578.4  # deg, panda's cap (HONDA_ANGLE_MAX_LINEAR)


@dataclass(frozen=True)
class AngleProfile:
  """a panda row (honda.h HONDA_ANGLE_VM_PARAMS[index - 1])"""
  index: int
  slip_factor: float
  steer_ratio: float
  wheelbase: float


@dataclass(frozen=True)
class OwnGeometry:
  """a platform's own on-center vehicle model: its EPS clamp (at 4.0 m/s^2) and paramsd's starting ratio come from this"""
  steer_ratio: float  # on-center: what paramsd learns on that platform's routes (not the CarSpecs ratio of a VGR rack)
  wheelbase: float    # CarSpecs
  slip_factor: float  # calc_slip_factor(VehicleModel(CP))


# A platform may use a row only if, over 5-40 m/s, 0.90 <= row limit / own limit <= 1.00: never looser than its own model,
# and at most 10 % less authority (openpilot asks for <= 3.0 m/s^2, panda allows 3.6). Rows are scarce (4 bits, 15 rows),
# so platforms share rows where that holds (test_angle_profiles.py checks it). The orchestrator allocates the indices.
PANDA_ROWS: dict[int, AngleProfile] = {
  1: AngleProfile(1, -0.000782, 16.28, 2.66),     # HONDA_CRV_5G's own; also HONDA_INSIGHT (0.91-1.00)
  2: AngleProfile(2, -0.000448, 14.99, 2.70),     # HONDA_CIVIC (Nidec)'s own
  3: AngleProfile(3, -0.000638, 16.0, 2.70),      # HONDA_CIVIC_BOSCH's own
  4: AngleProfile(4, -0.00035, 17.81, 3.00),      # HONDA_ODYSSEY's own (one public route)
  5: AngleProfile(5, -0.00075, 18.01, 3.18),      # HONDA_RIDGELINE's own
  6: AngleProfile(6, -0.001329, 17.47, 2.82),     # HONDA_PILOT's own (one public route, EPS image unrecorded)
  7: AngleProfile(7, -0.000973, 17.0, 2.53),      # HONDA_FIT's own (one public route, no highway)
  8: AngleProfile(8, -0.0008, 16.40, 2.83),       # HONDA_ACCORD's own (TVA angle build 0x15's clamp model)
  9: AngleProfile(9, -0.0006125, 15.435, 2.78),   # HONDA_ACCORD_9G's own (T2F EPS; slip = calc_slip_factor, K_us pending)
  # ACURA_RDX_3G's own. Its own row (not row 1) because panda reads this row's measured angle from the 0x18F carry
  # (honda.h HONDA_ANGLE_PROFILE_CARRY, meps/carry_18f.py): the RDX gateway drops 0x6A2
  10: AngleProfile(10, -0.00077, 16.79, 2.75),
  11: AngleProfile(11, -0.00049, 17.38, 2.75),    # HONDA_CLARITY's own
}

# MEASURED (owner 11-23): on-center SR and understeer K_us from each platform's routes, in the EPS's linear unit
# (rwd-xray lab/FLEET_0x0C_LINEAR_SPEC_20261123.md "Measured understeer"; SH-2A stage3/kus, THR kefit_logs/kus_fleet, V850
# README). Of the SR-fixed and joint fits, the pair giving the smaller angle at 30 m/s, with slip = -(K_us - 1 sigma).
OWN_GEOMETRY: dict[str, OwnGeometry] = {
  CAR.ACURA_RDX_3G: OwnGeometry(16.79, 2.75, -0.00077),       # TJB, 8 routes / 74 seg (joint fit, a_y floor)
  CAR.ACURA_RDX_3G_MMR: OwnGeometry(16.79, 2.75, -0.00077),
  CAR.HONDA_CRV_5G: OwnGeometry(16.28, 2.66, -0.000782),      # TLA A220, 6 routes (SR fixed, a_y floor)
  CAR.HONDA_CIVIC: OwnGeometry(14.99, 2.70, -0.000448),       # TEG A010, 16 routes / 533 seg (SR fixed)
  CAR.HONDA_CIVIC_BOSCH: OwnGeometry(16.0, 2.70, -0.000638),  # TGG A120 6 routes + TBA C020 1 route (SR fixed)
  CAR.HONDA_INSIGHT: OwnGeometry(17.66, 2.70, -0.00074),      # TXM, 1 route (joint fit)
  # TVA build 0x15 (rwd-xray lab/v850-emu/tva/port15/spec_tva.py "geometry"): the EPS's own clamp model. SR 16.40 / K_us
  # 0.0008 = the yaw fit on 3 public V300 Accord drives (~64 min engaged); WB = CarSpecs. paramsd learned 16.70-16.86 there
  # and the angle-loop curve starts at 16.88 (steer_ratio.py), so 16.40 is the smaller-angle (cautious) pair of the two, the
  # rule above. The EPS's linear unit is 0.1 deg at its on-centre ratio (NQ = 16384 / 28.7), so 0x6A2 = 0x14A near centre.
  CAR.HONDA_ACCORD: OwnGeometry(16.40, 2.83, -0.0008),
  CAR.HONDA_RIDGELINE: OwnGeometry(18.01, 3.18, -0.00075),    # T6Z A110, 132 seg (joint fit; low-speed bands confirm SR 18)
  CAR.HONDA_PILOT: OwnGeometry(17.47, 2.82, -0.001329),       # public 2017 Touring route (0x91 yaw, GPS-scaled; SR fixed, floor)
  CAR.HONDA_ODYSSEY: OwnGeometry(17.81, 3.00, -0.00035),      # public route, THR-A030 hardware (joint fit, floor)
  CAR.HONDA_FIT: OwnGeometry(17.0, 2.53, -0.000973),          # public route T5R-C030, 6-18 m/s only (SR fixed, floor)
  # T2F-L310, owner's route 12-01 (paramsd median, constant-ratio rack). Slip = calc_slip_factor(VehicleModel(CP)): the
  # route's 9 local segments give only 8 steady cornering windows (K_us 0.00064 +- 0.00018, too thin to adopt). The EPS
  # clamp (rwd-xray lab/t2f-angle build_t2f.py) is built on these same numbers.
  CAR.HONDA_ACCORD_9G: OwnGeometry(15.435, 2.78, -0.0006125),
  # TRW A020. Until 12-11 the Clarity had its own panda rule: the EPS's 4.0 m/s^2 clamp table (angle_ref AMAX, held as
  # 1/v^2 past its 30 m/s knot) at 0.9, converted to the linear unit, scaled for car-to-car spread with the measured K_us of
  # the owner's car (0.00062, 1295 segments) and a second Clarity (0.00049, one highway route). This row is measured like
  # every other: slip = the cautious K_us 0.00049; SR 17.38 = paramsd's learned ratio on the owner's car, the smaller-angle
  # of the two measurements (the yaw-derived centre ratio is 17.58, 9 routes 09-29). Against the old rule, 5-30 m/s:
  # 0.94-1.02 at its knots (+2.3 % at 5-12 m/s); past 30 m/s the old table had stopped growing (+6 % at 35 m/s, +20 % at
  # 40). The EPS's own clamp is wider up to ~42 m/s, and openpilot's 3.0 m/s^2 request stays inside it above that.
  CAR.HONDA_CLARITY: OwnGeometry(17.38, 2.75, -0.00049),
}

CAR_ROWS: dict[str, int] = {
  CAR.ACURA_RDX_3G: 10,
  CAR.ACURA_RDX_3G_MMR: 10,
  CAR.HONDA_CRV_5G: 1,
  CAR.HONDA_INSIGHT: 1,
  CAR.HONDA_CIVIC: 2,
  CAR.HONDA_CIVIC_BOSCH: 3,
  CAR.HONDA_ODYSSEY: 4,
  CAR.HONDA_RIDGELINE: 5,
  CAR.HONDA_PILOT: 6,
  CAR.HONDA_FIT: 7,
  CAR.HONDA_ACCORD: 8,
  CAR.HONDA_ACCORD_9G: 9,
  CAR.HONDA_CLARITY: 11,
}

ANGLE_PROFILES: dict[str, AngleProfile] = {car: PANDA_ROWS[row] for car, row in CAR_ROWS.items()}


def own_geometry(CP) -> OwnGeometry | None:
  return OWN_GEOMETRY.get(CP.carFingerprint)


def own_angle_limit(v_ego: float, geometry: OwnGeometry, accel: float = 4.0) -> float:
  """the platform's own model (deg, linear, uncapped): the EPS clamp table is this at 4.0 m/s^2"""
  v = max(v_ego, 1.0)
  return accel / v ** 2 * geometry.steer_ratio * geometry.wheelbase * (1.0 - geometry.slip_factor * v ** 2) * 57.29577951308232


def angle_profile(CP) -> AngleProfile | None:
  """The car's angle profile, None for a car without a row (no angle mode)."""
  return ANGLE_PROFILES.get(CP.carFingerprint)


def safety_param_bits(profile: AngleProfile) -> int:
  assert 1 <= profile.index <= MAX_ANGLE_PROFILE
  return ((profile.index & 7) << ANGLE_PROFILE_SHIFT) | (ANGLE_PROFILE_HI_BIT if profile.index & 8 else 0)


def angle_param_mask(param: int) -> int:
  """The angle bits of a Honda safety param (honda.h honda_param_without_angle): the angle bit and bits 15:13, and bit 8
  only when the angle bit is set."""
  return _ANGLE_BIT | (7 << ANGLE_PROFILE_SHIFT) | (ANGLE_PROFILE_HI_BIT if param & _ANGLE_BIT else 0)


def vm_angle_limit(v_ego: float, profile: AngleProfile, accel: float = MAX_LATERAL_ACCEL) -> float:
  """steering-wheel angle (deg, linear) for a lateral acceleration at speed, the panda vehicle model, capped"""
  v = max(v_ego, 1.0)
  deg = accel / v ** 2 * profile.steer_ratio * profile.wheelbase * (1.0 - profile.slip_factor * v ** 2) * 57.29577951308232
  return min(deg, MAX_ANGLE_LINEAR)
