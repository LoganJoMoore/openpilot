"""Angle mode: openpilot sends a steering-wheel angle target in 0xE4 to an angle-mode EPS build, protocol v3 only, builds
0x15 and 0x16 (meps/protocol.py, rwd-xray lab/PROTOCOL_V3_20261125.md). Every other build (v1 0x04-0x0A, v2 0x0B-0x0D, the prototypes
0x0E-0x14, a build this openpilot does not know yet) is unsupported: eps_cal_status faults it ("unsupported_build" /
"unknown_build") and nothing steers. The EPS owns the whole driver-override law, so openpilot never sends YIELD.

Chosen at startup by the setting ANGLE_MODE_PARAM (Night Star / Galaxy row "Angle Mode", default on): card's startup
hook (openpilot starpilot/car/honda/honda_meps_angle_mode.py) calls apply_angle_mode, which on a car with an angle-mode EPS
image sets HondaFlags.MEPS_ANGLE_MODE and steerControlType = angle. Off: the angle image runs its stock torque mode
with the stock tune (torque frames; the v3 front end reads any non-angle frame as stock mode). On an EPS that is not a v3
build, the 0x6A4 interlock never reports ready and no 0x6A2 arrives, so nothing steers (panda: 0x6A2 is an RX check).

0xE4 in angle mode (every frame, 100 Hz; CarController, hondacan._create_steering_control_v3):
  steering: byte 2 = 0x4C DRIVE (bits 3:2 = 3 with the request bit 0 mark an angle frame; never the 0x0C YIELD frame),
           bytes 0-1 the target, byte 3 0. Only while the EPS reports in 0x6A4 that it runs MODE 1 (eps_cal_status.angle_ready) and
           lateral is active.
  otherwise: STANDBY, byte 2 = 0x0D with target 0, so the EPS selects its angle table set at LKAS idle.
Panda (safety bit HondaSafetyFlags.ANGLE, honda.h): the marker only as STANDBY while lateral is not allowed; the
  request bit never in angle mode. Steering: the standard angle rule of the other angle brands, |target| <= the
  3.6 m/s^2 angle of the car's row (std_angle_limit, angle_profiles.py) and per-frame step <= the 3.6 m/s^3 jerk step (std_angle_step), at speed - 1 m/s,
  with the last target reset to the measured angle after a blocked frame or while not steering. No exemptions: the
  sender applies the same limits to every frame.
Units: bytes 0-1 = the EPS's rack-linear angle (0x6A2), 0.1 deg/bit, raw = -10 * CS.steeringAngleDeg.

Limits (all inside the EPS's own, so its jump-reject fault and its clamps never act in normal driving):
  - per-frame step <= 0.6 x the EPS jump threshold (4 deg/10 ms below 5 m/s, 1 deg/10 ms from 15 m/s; the EPS
    allows 0.8 x at the worst frame spacing) and <= 0.9 x the EPS reference slew (5 m/s^3 lateral jerk, 170 deg/s cap)
  - the target moves as a rate- and acceleration-limited trajectory: rate <= TARGET_RATE(v), acceleration <=
    TARGET_ACCEL(v) (~1.5 x the wheel acceleration openpilot produced hands-off in torque mode, p99), braking ahead of
    the target so it never overshoots
  - the Steering Angle Rate Limit setting (HondaEpsAngleRateLimit, deg/s, 0 = off; CarController passes it) lowers the
    rate cap further
  - engage: the trajectory starts at the measured angle and wheel rate, its limits ramp
    from ENGAGE_FLOOR to full and the effort fade eases the loop in over ENGAGE_FADE_S (no override setting shapes it)
  - |desired| <= panda's 3.6 m/s^2 angle; the sent angle never moves more than panda's 3.6 m/s^3 jerk step per frame
  - override: nothing changes, the target stays the plan and the EPS lets go of the wheel by itself
  - not active: the target is the measured angle (the Tesla pattern), so the first target the EPS sees equals its own
    angle.
"""
import numpy as np

from opendbc.car import DT_CTRL
from opendbc.car import structs
from opendbc.car.lateral import ISO_LATERAL_ACCEL
from opendbc.car.honda.scalar_math import clip, interp
from opendbc.car.honda.angle_profiles import AngleProfile, angle_profile, own_geometry, safety_param_bits, vm_angle_limit
from opendbc.car.honda.values import CAR, HondaFlags, HondaSafetyFlags, is_angle_image

ANGLE_MODE_PARAM = "HondaMepsAngleMode"   # BOOL, default "1" (params_keys.h); read once at startup
RAW_PER_DEG = -10.0           # 0x14A STEER_ANGLE factor is -0.1

# EPS limits (angle_ref.py v3: JUMP, SLEW, AMAX), speed m/s
_V = [0., 5., 8., 10., 12., 15., 20., 25., 30.]
EPS_JUMP_DEG = [4.0, 4.0, 3.1, 2.5, 1.9, 1.0, 1.0, 1.0, 1.0]                     # per 10 ms
EPS_SLEW_DEG_S = [170.0, 170.0, 170.0, 143.9, 103.1, 69.7, 43.8, 31.8, 25.3]
ANGLE_STEP_DEG = [min(0.6 * j, 0.9 * s * DT_CTRL) for j, s in zip(EPS_JUMP_DEG, EPS_SLEW_DEG_S, strict=True)]
# target trajectory (v2): rate and acceleration limits by speed, engage fade
_VT = [0., 5., 10., 15., 20., 30.]
TARGET_RATE_DEG_S = [150., 150., 100., 60., 40., 25.]
TARGET_ACCEL_DEG_S2 = [450., 600., 450., 300., 225., 180.]    # 1.5 x torque-mode hands-off p99 (11-15 route)
ENGAGE_S, ENGAGE_FLOOR = 1.5, 0.15    # limits ramp 15% -> 100% after the request rises; ENGAGE_S = default engage time
ENGAGE_FADE_S = 1.25                  # the engage fade CarController uses (the EPS owns the override law: no override setting shapes it)
RAW_MAX = 32767


def angle_build(CP) -> bool:
  """An EPS image that can run angle mode: a car with an angle profile (angle_profiles.py), only on an angle PTM image, which reports '+' in both separator slots (39990+TJB+A220,
  39990+TRW+A020); a torque PTM image (39990-TJB,A220) keeps torque mode whatever the setting says."""
  if not CP.flags & HondaFlags.EPS_MODIFIED:
    return False
  return angle_profile(CP) is not None and angle_image(CP)


def angle_image(CP) -> bool:
  return bool(CP.flags & HondaFlags.EPS_DECLARED) or any(fw.ecu == "eps" and is_angle_image(fw.fwVersion) for fw in CP.carFw)


# EPS that cannot be queried over CAN: the angle image is declared by the owner (DECLARED_EPS_PARAM, default off) instead of
# read from the firmware version. The 9th-gen Accord's T2F EPS talks to the car only through the LKAS serial line (rwd-xray
# lab/t2f-angle, image 39990+T2F+L310, build 0x15). Declaring it on a stock EPS steers nothing: the stock EPS never sends
# 0x6A4, so eps_cal_status never reports the angle build ready and openpilot sends no angle target (and, with angle mode
# chosen, no torque either; turning the declaration off restores the stock torque path).
DECLARED_EPS_PARAM = "HondaAccordT2FAngleEps"
DECLARED_EPS_CARS = frozenset((CAR.HONDA_ACCORD_9G,))


def declare_angle_eps(CP, declared: bool):
  """Startup, before apply_angle_mode: a declared angle EPS on a car whose EPS cannot be queried counts as an angle image."""
  if declared and CP.carFingerprint in DECLARED_EPS_CARS:
    CP.flags |= HondaFlags.EPS_MODIFIED.value | HondaFlags.EPS_DECLARED.value
  return CP


def apply_angle_mode(CP, requested: bool):
  """Startup choice. Only a car with an angle profile on its angle PTM image can run the angle build; every other car is
  untouched."""
  if angle_image(CP) and not (requested and angle_build(CP)):
    # an angle image with angle mode off runs its STOCK torque mode (v2 MODE 0): stock tune (interface.py), and no
    # modified-EPS behaviour anywhere (steer maps, PTM calibration, thresholds, controller)
    CP.flags &= ~(HondaFlags.EPS_MODIFIED.value | HondaFlags.EPS_DECLARED.value)
  if requested and angle_build(CP):
    CP.flags |= HondaFlags.MEPS_ANGLE_MODE.value
    CP.steerControlType = structs.CarParams.SteerControlType.angle
    # panda's angle rule (honda.h HONDA_PARAM_ANGLE), the standard angle rule: request/payload/target only while lateral
    # is allowed, |target| within the 3.6 m/s^2 angle, per-frame steps within the 3.6 m/s^3 jerk step, the first target
    # within one step of the wheel
    CP.safetyConfigs[-1].safetyParam |= HondaSafetyFlags.ANGLE.value
    # panda's vehicle-model row (0x6A2, or its gateway / carry stand-in, the RX check), in param bits 15:13 and 8. The EPS
    # publishes wheel degrees at the on-center ratio, so the vehicle model starts paramsd at that ratio (the CarSpecs
    # ratio of a VGR rack is not it: the RDX's 11.95 against 16.2 learned).
    CP.safetyConfigs[-1].safetyParam |= safety_param_bits(angle_profile(CP))
    CP.steerRatio = own_geometry(CP).steer_ratio  # the platform's own ratio (rows may be shared)
    # as the other angle cars (torque_data/override.toml): maxLateralAccel is the angle-mode limit the UI torque bar's
    # lateral-acceleration estimate is scaled to. The torque-mode value (0.32, the Accord's measured max via substitute.toml)
    # pegs the bar at a tenth of what openpilot can command; controls clip lateral accel at ISO_LATERAL_ACCEL (3.0, no roll).
    # Nothing else reads it in angle mode (the torque controller is not used, controls use their own limit).
    CP.maxLateralAccel = ISO_LATERAL_ACCEL
    # every angle build steers down to standstill (the proof gates' parking cases); an angle image keeps the stock tune
    # (interface.py), which may carry a stock minimum steer speed, so angle mode sets these itself
    CP.steerAtStandstill = True
    CP.minSteerSpeed = -1.0
  return CP


def angle_mode(CP) -> bool:
  return bool(CP.flags & HondaFlags.MEPS_ANGLE_MODE)


def std_angle_limit(v_ego: float, profile: AngleProfile) -> float:
  """The 3.6 m/s^2 steering-wheel angle (deg, rack-linear), panda's absolute limit at this speed: the car's vehicle-model
  row (angle_profiles.vm_angle_limit)."""
  return vm_angle_limit(max(float(v_ego), 1.0), profile)


def std_angle_step(v_ego: float, profile: AngleProfile) -> float:
  """Per-frame step (deg) from the 3.6 m/s^3 jerk limit: jerk = accel = 3.6, so the 3.6 m/s^2 angle per second."""
  return std_angle_limit(v_ego, profile) * DT_CTRL


def angle_limit(v_ego: float, profile: AngleProfile) -> float:
  """The sender's clamp: panda's row (each car's EPS clamp is never tighter where openpilot asks, angle_profiles.py)."""
  return std_angle_limit(v_ego, profile)


def angle_to_raw(angle_deg: float) -> int:
  return int(max(-RAW_MAX, min(RAW_MAX, round(angle_deg * RAW_PER_DEG))))


class AngleModeSender:
  """Turns actuators.steeringAngleDeg (rack-linear) into the 0xE4 angle target. update() returns (raw, steering).
  profile: the car's angle profile (angle_profiles.py): the limits come from panda's row for it."""
  def __init__(self, profile: AngleProfile):
    self.profile = profile
    self.apply_angle = 0.0
    self.apply_rate = 0.0
    self.active_frames = 0
    self.sent_active = False
    self.out_angle = 0.0      # the angle actually sent (= apply_angle once the effort fade is done)

  def update(self, lat_active: bool, desired_deg: float, measured_deg: float, v_ego: float,
             angle_ready: bool, measured_rate_deg_s: float = 0.0, engage_s: float = ENGAGE_S,
             rate_limit_deg_s: float = 0.0, effort_fade: bool = True) -> tuple[int, bool]:
    active = bool(lat_active and angle_ready)
    if active and not self.sent_active and abs(float(measured_deg)) > std_angle_limit(v_ego, self.profile):
      # no engage while the wheel is beyond panda's 3.6 m/s^2 angle: the first target must be within one step of the
      # wheel and inside the limit, so panda would block every frame (the Hyundai EV9 path gates the request the same
      # way). CarController reports the dropped request to the loop-running interlock, so it does not count.
      active = False
    if not active:
      self.apply_angle, self.apply_rate = float(measured_deg), float(measured_rate_deg_s)
      self.out_angle = float(measured_deg)
      self.active_frames, self.sent_active = 0, False
      return 0, False
    lim = angle_limit(v_ego, self.profile)
    # clamp the target, not the output, so the output still moves along the limited trajectory (from a measured angle
    # above the clamp it walks down to it instead of jumping, which the EPS would reject)
    target = float(clip(float(desired_deg), -lim, lim))
    fade = 1.0 if engage_s <= 0.0 else min(1.0, ENGAGE_FLOOR + (1.0 - ENGAGE_FLOOR) * self.active_frames * DT_CTRL / engage_s)
    # step: 0.6 x the EPS jump threshold and panda's jerk step (the 3.6 m/s^3 standard)
    step = min(float(interp(v_ego, _V, ANGLE_STEP_DEG)), std_angle_step(v_ego, self.profile))
    rate_cap = min(float(interp(v_ego, _VT, TARGET_RATE_DEG_S)), step / DT_CTRL)
    if rate_limit_deg_s > 0.0:                # Steering Angle Rate Limit (Night Star / Galaxy), 0 = off
      rate_cap = min(rate_cap, rate_limit_deg_s)
    rate_max = fade * rate_cap
    accel_max = fade * float(interp(v_ego, _VT, TARGET_ACCEL_DEG_S2))
    err = target - self.apply_angle
    # exact discrete braking curve: the fastest rate from which the trajectory can still stop at the target with
    # accel_max per frame (the continuous sqrt(2*A*e) overshoots by a frame)
    ad = accel_max * DT_CTRL
    brake = ad * (((0.25 + 2.0 * abs(err) / (ad * DT_CTRL)) ** 0.5) - 0.5) if ad > 0 else 0.0
    rate_des = float(np.sign(err)) * min(rate_max, brake, abs(err) / DT_CTRL)
    self.apply_rate += float(clip(rate_des - self.apply_rate, -accel_max * DT_CTRL, accel_max * DT_CTRL))
    # rate_max shapes rate_des only, so a wheel already turning faster at engage eases down at accel_max instead of being
    # stopped in one frame; the EPS's own per-frame jump limit stays a hard bound
    step_rate = step / DT_CTRL
    self.apply_rate = float(clip(self.apply_rate, -step_rate, step_rate))
    self.apply_angle += self.apply_rate * DT_CTRL
    # effort fade: the EPS loop pushes in proportion to (target - wheel), so sending wheel + w * (trajectory - wheel)
    # scales its effort by w. w eases 0 -> 1 (smoothstep) over engage_s after the request rises, so the loop takes the
    # wheel over gently instead of pulling it onto the trajectory at full stiffness. The sent angle still moves at most
    # the EPS's per-frame jump limit.
    out = self.apply_angle
    if effort_fade and engage_s > 0.0:
      x = min(1.0, (self.active_frames + 1) * DT_CTRL / engage_s)
      w = x * x * (3.0 - 2.0 * x)
      out = float(measured_deg) + w * (self.apply_angle - float(measured_deg))
    if not self.sent_active:
      self.out_angle = float(measured_deg)   # panda: the first target within one step of the measured angle
    std_lim = std_angle_limit(v_ego, self.profile)
    self.out_angle = float(clip(self.out_angle + clip(out - self.out_angle, -step, step), -std_lim, std_lim))
    self.active_frames += 1
    self.sent_active = True
    return angle_to_raw(self.out_angle), True
