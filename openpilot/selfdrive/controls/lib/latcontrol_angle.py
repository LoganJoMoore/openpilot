import math

from openpilot.cereal import log
from opendbc.car.structs import car
from opendbc.car.honda.honda_meps_angle_mode import angle_mode as honda_angle_mode
from opendbc.car.honda.steer_ratio import get_honda_vgr_inverse, get_meps_vgr_inverse, vgr_linear_to_physical
from opendbc.car.honda.values import HondaFlags
from openpilot.selfdrive.controls.lib.latcontrol import LatControl
from openpilot.starpilot.car.subaru.angle_tune import _ascent_angle_tracking_target, _ascent_low_speed_angle_target

# TODO This is speed dependent
STEER_ANGLE_SATURATION_THRESHOLD = 2.5  # Degrees


class LatControlAngle(LatControl):
  def __init__(self, CP, CI, dt):
    super().__init__(CP, CI, dt)
    self.is_ascent = CP.brand == 'subaru' and CP.carFingerprint == 'SUBARU_ASCENT_2023'
    self.ascent_angle_target = None
    self.sat_check_min_speed = 5.
    # Accord on the angle-loop EPS: the EPS angle loop lags 0.3-0.6 s, so a raw angle-error rule flags ordinary turn
    # entries; its carcontroller limits the setpoint itself (lateral accel/jerk, error clip), so use carOutput instead
    self.is_accord_angle_loop = CP.brand == "honda" and bool(CP.flags & HondaFlags.EPS_ANGLE_LOOP_FW)
    # honda: every angle-mode Honda (the modified EPS too) limits its own setpoint, so use carOutput there as well
    self.use_steer_limited_by_safety = CP.brand in ("tesla", "hyundai") or (
      CP.brand == "honda" and CP.steerControlType == car.CarParams.SteerControlType.angle)
    # CP.flags bits are per brand; None (no variable-ratio rack map) leaves the angle as VehicleModel gives it. The Honda
    # modified-EPS angle mode steers in the EPS's raw (rack-linear) angle from 0x6A2, or on the Accord (gateway) from 0x14A
    # through the firmware's own map inverted (opendbc honda/meps/linear_angle.py, tva_angle.py), already linear, so no VGR
    # table there except the 5G CR-V's small measured one; Ray's Accord angle-loop EPS takes the published angle and keeps it
    self.honda_flags = CP.flags if CP.brand == "honda" and not honda_angle_mode(CP) else None
    self.vgr_inverse = get_honda_vgr_inverse(self.honda_flags) if self.honda_flags is not None else None
    if CP.brand == "honda" and honda_angle_mode(CP):  # measured on the 5G CR-V: large angles turn tighter than linear
      self.vgr_inverse = get_meps_vgr_inverse(CP.carFingerprint)

  def use_understeer_correction(self, enabled):
    """The HondaAngleUndersteerCorrection setting, read once at startup: the angle-loop Accord's firmware rack map."""
    if self.honda_flags is not None:
      self.vgr_inverse = get_honda_vgr_inverse(self.honda_flags, understeer_correction=bool(enabled))

  def update(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, curvature_limited, lat_delay):
    angle_log = log.ControlsState.LateralAngleState.new_message()

    if not active:
      angle_log.active = False
      angle_steers_des = float(CS.steeringAngleDeg)
      self.ascent_angle_target = angle_steers_des
    else:
      angle_log.active = True
      angle_steers_des = math.degrees(VM.get_steer_from_curvature(-desired_curvature, CS.vEgo, params.roll))
      # (the angle-loop Accord's rack map is one of these, steer_ratio.py: its firmware publishes no rack-linear angle)
      if self.vgr_inverse is not None:
        # VehicleModel's angle is centre-equivalent (one steer ratio); the EPS takes the angle it publishes
        angle_steers_des = vgr_linear_to_physical(angle_steers_des, self.vgr_inverse)
      angle_steers_des += params.angleOffsetDeg
      if self.is_ascent:
        if self.ascent_angle_target is None:
          self.ascent_angle_target = float(CS.steeringAngleDeg)
        self.ascent_angle_target = _ascent_low_speed_angle_target(
          angle_steers_des, self.ascent_angle_target, CS.vEgo, bool(CS.steeringPressed), self.dt)
        angle_steers_des = _ascent_angle_tracking_target(
          self.ascent_angle_target, CS.steeringAngleDeg, CS.vEgo, bool(CS.steeringPressed))

    if self.use_steer_limited_by_safety:
      # these cars' carcontrollers calculate max lateral accel and jerk, so we can rely on carOutput for saturation
      angle_control_saturated = steer_limited_by_safety
    else:
      # for cars which use a method of limiting torque such as a torque signal (Nissan and Toyota)
      # or relying on EPS (Ford Q3), carOutput does not capture maxing out torque  # TODO: this can be improved
      angle_control_saturated = abs(angle_steers_des - CS.steeringAngleDeg) > STEER_ANGLE_SATURATION_THRESHOLD
    angle_log.saturated = bool(self._check_saturation(angle_control_saturated, CS, False, curvature_limited))
    angle_log.steeringAngleDeg = float(CS.steeringAngleDeg)
    angle_log.steeringAngleDesiredDeg = angle_steers_des
    return 0, float(angle_steers_des), angle_log
