import math

import numpy as np
from opendbc.car import ACCEL_MAX_TAKEOFF, ACCELERATION_DUE_TO_GRAVITY

from opendbc.can import CANPacker
from opendbc.car import Bus, DT_CTRL, rate_limit, make_tester_present_msg, structs
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.honda.scalar_math import clip, interp
from opendbc.car.honda import hondacan
from opendbc.car.honda.angle_profiles import angle_profile
from opendbc.car.honda.honda_meps_angle_mode import ENGAGE_FADE_S, RAW_PER_DEG, AngleModeSender, angle_mode
from opendbc.car.honda.meps import protocol as meps_protocol
from opendbc.car.honda.accord_mvl_stock import AccordMvlStock, qualified as mvl_stock_qualified
from opendbc.car.honda.bcan_blinker import BcanBlinker
from opendbc.car.honda.modified_eps import below_min_steer_speed, current_settings
from opendbc.car.honda.nidec_interceptor import NidecInterceptor, create_command, qualified as interceptor_qualified
from opendbc.car.honda.bosch_longitudinal import BoschLongitudinal, qualified as bosch_long_qualified
from opendbc.car.honda import pcm_acc
from opendbc.car.honda.insight_long import InsightCoastLog
from opendbc.car.honda.bosch_longitudinal import get_honda_bosch_wind_brake_mps2
from opendbc.car.carlog import carlog
from opendbc.car.honda.values import CAR, CruiseButtons, HondaFlags, CarControllerParams
from opendbc.car.interfaces import CarControllerBase
from opendbc.car.lateral import apply_steer_angle_limits_vm, get_max_angle_delta_vm
from opendbc.car.vehicle_model import VehicleModel

VisualAlert = structs.CarControl.HUDControl.VisualAlert
LongCtrlState = structs.CarControl.Actuators.LongControlState
SteerControlType = structs.CarParams.SteerControlType
# honda.h HONDA_ACCORD_ANGLE_PARAMS.steer_ratio (the Accord's CarSpecs ratio); the angle setpoint limits use it
ACCORD_ANGLE_LIMIT_STEER_RATIO = CAR.HONDA_ACCORD.config.specs.steerRatio


def compute_gb_honda_bosch(accel, speed):
  # TODO returns 0s, is unused
  return 0.0, 0.0


def compute_gb_honda_nidec(accel, speed):
  creep_brake = 0.0
  creep_speed = 2.3
  creep_brake_value = 0.15
  if speed < creep_speed:
    creep_brake = (creep_speed - speed) / creep_speed * creep_brake_value
  gb = float(accel) / 4.8 - creep_brake
  return np.clip(gb, 0.0, 1.0), np.clip(-gb, 0.0, 1.0)


# A Nidec hybrid's COMPUTER_BRAKE_HYBRID reaches 320, the stock ACC camera's own ceiling (00000042--6d427003af segs
# 5/10). Under the Nidec 255 the Clarity's hardest braking was ~-2.7 m/s2, mostly regen, against a -3.5 plan
# (00000047--ac3b1f5def seg 6, the driver finished the stop at -6 to -9).
# The command is the inverse of the Clarity's measured brake curve (aEgo 0.15 s after the command, openpilot braking
# alone, 00000042/43/47): regen alone and linear to ~52, a knee where regen saturates (~10k on 0x183) and friction
# starts, then friction carries the rest. Decel = -1.24e-4*regen - 1.47*pressure - 0.34 explains 93% of it; the top
# knot (320 <-> 3.3 m/s2) is that fit extrapolated (3.3-3.8 by speed), placed so -4.0 less wind_brake reaches the
# ceiling up to ~75 mph.
# The brake fraction (accel / 4.8, after wind_brake) is read as the brake's share of the decel in m/s2.
HYBRID_DECEL_BP = [0.0, 0.3, 0.7, 1.0, 1.27, 1.5, 1.7, 1.85, 2.2, 2.55, 2.7, 3.3]
HYBRID_COMMAND_V = [0.0, 8.0, 22.0, 38.0, 52.0, 95.0, 112.0, 130.0, 150.0, 170.0, 200.0, 320.0]
HYBRID_BRAKE_MAX = 320


def hybrid_brake_command(brake_fraction: float, v_ego: float = 10.0) -> int:
  measured = float(np.interp(brake_fraction * 4.8, HYBRID_DECEL_BP, HYBRID_COMMAND_V))
  # The curve was measured at 5-35 mph. Below ~3 mph regen fades out and the brake is all friction, so the road-tested
  # linear command (fraction * 256, the final-stop and hold behavior of 00000039/3a/3b) stays a floor, fading by ~7 mph.
  linear_floor = brake_fraction * 256.0 * float(np.interp(v_ego, [1.3, 3.0], [1.0, 0.0]))
  return int(np.clip(max(measured, linear_floor), 0, HYBRID_BRAKE_MAX))


def compute_gas_brake(accel, speed, CP):
  if CP.flags & HondaFlags.BOSCH:
    return compute_gb_honda_bosch(accel, speed)
  else:
    return compute_gb_honda_nidec(accel, speed)


# TODO not clear this does anything useful
def actuator_hysteresis(brake, braking, brake_steady):
  # hyst params
  brake_hyst_on = 0.02    # to activate brakes exceed this value
  brake_hyst_off = 0.005  # to deactivate brakes below this value
  brake_hyst_gap = 0.01   # don't change brake command for small oscillations within this value

  # *** hysteresis logic to avoid brake blinking. go above 0.1 to trigger
  if (brake < brake_hyst_on and not braking) or brake < brake_hyst_off:
    brake = 0.
  braking = brake > 0.

  # for small brake oscillations within brake_hyst_gap, don't change the brake command
  if brake == 0.:
    brake_steady = 0.
  elif brake > brake_steady + brake_hyst_gap:
    brake_steady = brake - brake_hyst_gap
  elif brake < brake_steady - brake_hyst_gap:
    brake_steady = brake + brake_hyst_gap
  brake = brake_steady

  return brake, braking, brake_steady


def brake_pump_hysteresis(apply_brake, apply_brake_last, last_pump_ts, ts):
  pump_on = False

  # reset pump timer if:
  # - there is an increment in brake request
  # - we are applying steady state brakes and we haven't been running the pump
  #   for more than 20s (to prevent pressure bleeding)
  if apply_brake > apply_brake_last or (ts - last_pump_ts > 20. and apply_brake > 0):
    last_pump_ts = ts

  # once the pump is on, run it for at least 0.2s
  if ts - last_pump_ts < 0.2 and apply_brake > 0:
    pump_on = True

  return pump_on, last_pump_ts


def process_hud_alert(hud_alert):
  alert_fcw = False
  alert_steer_required = False

  # Make sure FCW is prioritized over steering required
  # TODO: implement separate available LDW alert
  if hud_alert == VisualAlert.fcw:
    alert_fcw = True
  elif hud_alert in (VisualAlert.steerRequired, VisualAlert.ldw):
    alert_steer_required = True

  return alert_fcw, alert_steer_required


# ICBM counter sync (ICBMCounterSync, STATUS 77). Route 25b seg 3: the car stepped its set speed only
# after two consecutive injected SCM_BUTTONS frames whose 2-bit COUNTER followed its own last frame
# (3 of 3 clean pairs stepped, a lone in-sequence frame did not); the packer's free-running counter
# hit that by chance. Synced presses go out right after each new car frame (25 Hz) with its
# counter + 1: pressed for PRESS car frames, then released for the rest of the period.
# + uses a longer period to limit overshoot above the target.
ICBM_SYNC_PRESS_CAR_FRAMES = 2
ICBM_SYNC_DECEL_PERIOD_CAR_FRAMES = 4
ICBM_SYNC_ACCEL_PERIOD_CAR_FRAMES = 5


def icbm_counter_sync_step(car_counter: int, last_car_counter: int, phase: int, decreasing: bool):
  """One control frame of counter-synced ICBM presses.

  Returns (counter to send or None, updated last_car_counter, updated phase).
  """
  if car_counter < 0 or car_counter == last_car_counter:
    return None, last_car_counter, phase
  period = ICBM_SYNC_DECEL_PERIOD_CAR_FRAMES if decreasing else ICBM_SYNC_ACCEL_PERIOD_CAR_FRAMES
  phase %= period
  counter = (car_counter + 1) % 4 if phase < ICBM_SYNC_PRESS_CAR_FRAMES else None
  return counter, car_counter, (phase + 1) % period


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    self.packer = CANPacker(dbc_names[Bus.pt])
    self.params = CarControllerParams(CP)
    self.CAN = hondacan.CanBus(CP)
    self.bosch_longitudinal = BoschLongitudinal(CP, self.params) if bosch_long_qualified(CP) else None
    self.bosch_learning_params = None
    # Insight only, log only (coast entry/exit); never read back into any command
    self.insight_coast_log = (InsightCoastLog(self.params.BOSCH_GAS_LOOKUP_BP[0])
                              if CP.carFingerprint == CAR.HONDA_INSIGHT and self.bosch_longitudinal is not None else None)
    self.nidec_interceptor = NidecInterceptor(CP) if interceptor_qualified(CP) else None
    self.interceptor_learning_params = None
    self.accord_mvl_stock = AccordMvlStock() if mvl_stock_qualified(CP) else None
    # B-CAN turn signals (body harness with B-CAN gateway): the BCM holds the lamp for the
    # lane change and cancels it after. The toggle is attached from openpilot (bcan_blinker_settings)
    self.bcan_blinker = BcanBlinker() if CP.flags & HondaFlags.HAS_BSM else None
    self.bcan_blinker_settings = None
    # Nidec with openpilot longitudinal: clear the radar's fault fields in our ACC_HUD (hondacan.create_acc_hud). The toggle
    # is attached from openpilot (dash_fault_settings); without it the fields are copied as before
    self.dash_fault_settings = None
    self.last_button_frame = 0
    self.icbm_last_car_counter = -1
    self.icbm_sync_phase = 0
    self.tja_control = bool(CP.flags & HondaFlags.BOSCH_TJA_CONTROL)
    # angle mode (protocol v3, meps/protocol.py): rack-linear, with the sender's limits from panda's row for the car
    # (angle_profiles.py)
    self.angle_sender = AngleModeSender(angle_profile(CP)) if angle_mode(CP) else None
    self.apply_angle_raw = 0
    self.modified_eps_settings = None   # openpilot attaches the angle-mode settings (Min Steer Speed, rate limit)
    # Clarity with an interceptor: the PCM stays in ACC while openpilot is engaged (honda/pcm_acc.py)
    self.keep_pcm_acc = pcm_acc.qualified(CP)
    self.standstill_hold = pcm_acc.StandstillHold()

    self.braking = False
    self.brake_steady = 0.
    self.brake_last = 0.
    self.apply_brake_last = 0
    self.last_pump_ts = 0.
    self.stopping_counter = 0

    self.accel = 0.0
    self.speed = 0.0
    self.gas = 0.0
    self.brake = 0.0
    self.last_torque = 0.0
    # Steering auto-learner (lateral_model.py, mvl-boston): None unless openpilot attaches one (controller_extensions,
    # only where honda/steer_learner.supported(CP) and the HondaSteerLearner toggle hold). lat_model_store persists it.
    self.lat_model = None
    self.lat_model_store = None
    self.steer_limit = 1.0
    self.steer_torque = 0.0
    # frames the driver has been turning the wheel (+) or let go (-), for the cluster lanes
    self.override_frames = 0

    # Accord angle-loop EPS (interface.py sets steerControlType = angle)
    # (the Clarity / angle-profile angle mode also steers by angle, through its own sender self.angle_sender; this path is
    # keyed on the Accord firmware flag so the two never mix)
    self.angle_mode = CP.steerControlType == SteerControlType.angle and bool(CP.flags & HondaFlags.EPS_ANGLE_LOOP_FW)
    # The limiter's vehicle model must be panda's (honda.h HONDA_ACCORD_ANGLE_PARAMS: the CarSpecs ratio 16.33), not
    # CP.steerRatio: that one is 16.84 here, the on-centre ratio of the rack map (steer_ratio.py) the controller steers by.
    # A different ratio would let this limiter pass a frame the panda then drops.
    self.VM = None
    if self.angle_mode:
      self.VM = VehicleModel(CP)
      self.VM.update_params(1.0, ACCORD_ANGLE_LIMIT_STEER_RATIO)
    self.apply_angle_last = None  # None until the first frame seeds the limiter from the wheel
    self.angle_steer_req = False  # STEER_TORQUE_REQUEST of the last angle frame

  def _angle_hold_allowed(self, CC, CS) -> bool:
    # The panda blocks a nonzero 0xE4 field unless lateral_controls_allowed().  Without an AOL policy that is
    # controls_allowed (needs ACC main on and engagement); with one it is a session-acknowledged axis permission the
    # carcontroller cannot see, so the hold is sent only in the subset every policy allows: enabled with main on.
    return bool(CS.out.cruiseState.available) and bool(CC.enabled)

  def _update_angle(self, CC, CS) -> tuple[float, int]:
    """Angle setpoint (deg) and the 0xE4 STEER_TORQUE field."""
    p = self.params
    steering_angle = float(CS.out.steeringAngleDeg)
    angle_last = steering_angle if self.apply_angle_last is None else self.apply_angle_last
    desired = float(CC.actuators.steeringAngleDeg)
    if CC.latActive:
      # error clip first: it shapes the request, bounding the P torque the setpoint asks of the EPS
      error_max = float(np.interp(CS.out.vEgoRaw, p.ANGLE_ERROR_MAX_BP, p.ANGLE_ERROR_MAX_V))
      desired = float(np.clip(desired, steering_angle - error_max, steering_angle + error_max))
    # The lateral accel and jerk limits (3.589) are the last adjustment: applied to exactly what is sent and seeded
    # from the last value sent.  The panda runs the same check on the frame (honda.h) and blocks one that exceeds it,
    # so nothing may change the setpoint after this line.
    apply_angle = apply_steer_angle_limits_vm(desired, angle_last, CS.out.vEgoRaw, steering_angle, CC.latActive, p, self.VM)
    self.angle_steer_req = bool(CC.latActive)
    if CC.latActive:
      v = max(float(CS.out.vEgoRaw), 1.0)
      max_delta = min(get_max_angle_delta_vm(v, self.VM, p), p.ANGLE_LIMITS.MAX_ANGLE_RATE)
      if abs(apply_angle - angle_last) > max_delta + 1e-6:
        # The accel limit is further from the last value sent than the jerk limit lets one frame move: the wheel is
        # past the limit as the request starts.  No setpoint satisfies both, and the panda would drop the frame, so
        # the request waits at the wheel until the wheel is back inside.
        apply_angle = steering_angle
        self.angle_steer_req = False
    self.apply_angle_last = apply_angle

    # raw = round(-10 * deg), half-up; left-positive degrees are negative raw
    if CC.latActive:
      raw = math.floor(-10.0 * apply_angle + 0.5)
    elif self._angle_hold_allowed(CC, CS):
      # idle hold: keep the setpoint at the wheel so engagement starts without a step
      raw = math.floor(-10.0 * steering_angle + 0.5)
    else:
      raw = 0  # the panda blocks a nonzero field here
    return apply_angle, int(np.clip(raw, -p.ANGLE_RAW_MAX, p.ANGLE_RAW_MAX))

  def update(self, CC, CS, now_nanos):
    _projection = self.learning_projection_observer
    if _projection is not None:
      _projection.begin(CC.actuators.torque, self.frame)
    actuators = CC.actuators
    hud_control = CC.hudControl

    # for premature standstill workaround
    CS.long_active = bool(CC.longActive)
    CS.plan_accel = float(actuators.accel)

    hud_v_cruise = hud_control.setSpeed / CS.v_cruise_factor if hud_control.speedVisible else 255
    if hud_control.speedVisible and not CS.dynamic_v_cruise_units and not CS.is_metric:
      # Imperial cluster reads whole kph on Honda's 1.6 kph-per-mph grid. Exact 50 mph
      # (80.47 kph) rounded to 81 and showed 51 (route 0000008f--1effd6e0ad, 2026-11-05).
      hud_v_cruise = round(hud_control.setSpeed * CV.MS_TO_MPH) * 1.6
    pcm_cancel_cmd = CC.cruiseControl.cancel
    if self.keep_pcm_acc:
      # carstate hides the PCM's ACC from openpilot in this mode, so the cancel on disengage is sent from here
      pcm_cancel_cmd = CS.pcm_acc_active and not CC.enabled
    if self.bosch_longitudinal is not None:
      self.bosch_longitudinal.observe_orientation(CC.orientationNED)

    if CC.longActive:
      accel = actuators.accel
      gas, brake = compute_gas_brake(actuators.accel, CS.out.vEgo, self.CP)
      if self.keep_pcm_acc:
        brake = self.standstill_hold.update(brake, CS.out.standstill, actuators.longControlState == LongCtrlState.stopping,
                                            CS.out.vEgo)
    else:
      accel = 0.0
      gas, brake = 0.0, 0.0
      self.standstill_hold.latched = False
      self.standstill_hold.floor = 0.0

    # *** rate limit steer ***
    if _projection is not None:
      _projection.capture_honda(None, CS)
    torque_cmd = actuators.torque
    # angle mode: the EPS runs MODE 1 (0x6A4) and, on a linear-angle EPS, its 0x6A2 is fresh (panda's measured angle)
    angle_ready = (self.angle_sender is not None and CS.eps_cal_status.angle_ready and CS.linear_angle.steer_ok)
    if self.angle_mode:
      # Accord angle-loop EPS: the angle setpoint takes the place of the torque command in the 0xE4 STEER_TORQUE field
      # (the request bit is _update_angle's: it drops while the setpoint waits at the wheel, see there)
      apply_angle, apply_torque = self._update_angle(CC, CS)
      limited_torque, lkas_active = 0.0, self.angle_steer_req
    elif self.angle_sender is not None:
      # Build 0x15 owns the whole override law (authority law and backstop inside the EPS): a driver press changes nothing
      # here, the frames stay DRIVE with the plan as the target and the EPS lets go of the wheel by itself. Angle Mode off or
      # no angle build announced has no angle sender: that is the stock torque path below.
      limited_torque = 0.0
      mset = current_settings(self.modified_eps_settings)
      lkas_active = bool(CC.latActive and not below_min_steer_speed(CS.out.vEgo, mset.min_steer_speed_mph))
    elif self.lat_model is not None:
      # learned feedforward on top of the torque controller's request, then ISO jerk/accel bounds and the wire bound
      # (lateral_model.update / limit); torque-tune Hondas only (steer_learner.supported)
      eps_ok = not (CS.out.steerFaultTemporary or CS.out.steerFaultPermanent)   # no STEER_CONTROL_ACTIVE signal in these DBCs
      self.steer_torque = self.lat_model.update(torque_cmd, self.last_torque, CC.latActive, eps_ok, CS.out.steeringPressed,
                                                CS.out.vEgo, actuators.curvature, CC.currentCurvature,
                                                CS.out.steeringAngleDeg, CS.out.steeringRateDeg)
      self.steer_limit = float(self.lat_model.wire_limit)
      limited_torque = float(np.clip(self.lat_model.limit(self.steer_torque, self.last_torque, CS.out.vEgo),
                                     -self.steer_limit, self.steer_limit))
      if not eps_ok:
        limited_torque = 0.0
      lkas_active = CC.latActive
    else:
      limited_torque = rate_limit(torque_cmd, self.last_torque, -self.params.STEER_DELTA_DOWN * DT_CTRL,
                                  self.params.STEER_DELTA_UP * DT_CTRL)
      lkas_active = CC.latActive
    _projection_previous = self.last_torque if _projection is not None else 0.
    self.last_torque = limited_torque

    # *** apply brake hysteresis ***
    pre_limit_brake, self.braking, self.brake_steady = actuator_hysteresis(brake, self.braking, self.brake_steady)

    # *** rate limit after the enable check ***
    self.brake_last = rate_limit(pre_limit_brake, self.brake_last, -2., DT_CTRL)

    # vehicle hud display, wait for one update from 10Hz 0x304 msg
    alert_fcw, alert_steer_required = process_hud_alert(hud_control.visualAlert)

    # **** process the car messages ****

    # steer torque is converted back to CAN reference (positive when steering right)
    # Preserve integer CAN rounding while steering limits are owned by the platform.
    if not self.angle_mode:
      apply_torque = int(np.interp(-limited_torque * self.params.STEER_MAX,
                                   self.params.STEER_LOOKUP, self.params.STEER_LOOKUP_V))
    if _projection is not None:
      _projection.input(apply_torque, self.params.STEER_MAX, _projection_previous, CS.out.steeringTorque, self.params,
                        limiter='normalized_rate', mapping='honda_lookup', codec_input=torque_cmd,
                        lookup_x=self.params.STEER_LOOKUP, lookup_y=self.params.STEER_LOOKUP_V, limited_input=limited_torque)

    # Send CAN commands
    can_sends = []

    # tester present - w/ no response (keeps radar disabled)
    if self.CP.flags & HondaFlags.BOSCH and not (self.CP.flags & HondaFlags.BOSCH_RADARLESS) and self.CP.openpilotLongitudinalControl:
      if self.frame % 10 == 0:
        can_sends.append(make_tester_present_msg(0x18DAB0F1, 1, suppress_response=True))

    # Send steering command.
    v3_byte2 = None
    if self.angle_sender is not None:
      # protocol v3 (meps/protocol.py, build 0x15): angle frames carry the marker in byte 2 (0x4C DRIVE: bits 3:2 = 3, request
      # 0, bit 6); byte 3 stays 0; STANDBY (0x0D, target 0) while not steering. Never a YIELD frame: the EPS owns the override
      # law. Targets go out only while 0x6A4 reports the v3 build ready (angle_ready); any other firmware ignores these frames
      # (request 0) and eps_cal_status faults it, so nothing steers.
      settings = current_settings(self.modified_eps_settings)
      self.apply_angle_raw, sent = self.angle_sender.update(
        lkas_active, actuators.steeringAngleDeg, CS.out.steeringAngleDeg, CS.out.vEgo, angle_ready,
        CS.out.steeringRateDeg, ENGAGE_FADE_S, rate_limit_deg_s=settings.angle_rate_limit_deg_s)
      v3_byte2 = meps_protocol.V3_DRIVE if sent else meps_protocol.V3_STANDBY
      apply_torque = self.apply_angle_raw if sent else 0
      lkas_active = sent
      CS.eps_cal_status.note_angle_request(sent, self.apply_angle_raw / RAW_PER_DEG)
    can_sends.append(hondacan.create_steering_control(self.packer, self.CAN, apply_torque, lkas_active, self.tja_control,
                                                      angle_arm=self.params.ANGLE_ARM if self.angle_mode else None,
                                                      v3_byte2=v3_byte2))
    if _projection is not None:
      _projection.emit('honda.STEERING_CONTROL', apply_torque, lkas_active, can_sends[-1])

    # wind brake from air resistance decel at high speed
    wind_brake = interp(CS.out.vEgo, [0.0, 2.3, 35.0], [0.001, 0.002, 0.15])
    # all of this is only relevant for HONDA NIDEC
    max_accel = interp(CS.out.vEgo, self.params.NIDEC_MAX_ACCEL_BP, self.params.NIDEC_MAX_ACCEL_V)
    # TODO this 1.44 is just to maintain previous behavior
    pcm_speed_BP = [-wind_brake,
                    -wind_brake * (3 / 4),
                    0.0,
                    0.5]
    # The Honda ODYSSEY seems to have different PCM_ACCEL
    # msgs, is it other cars too?
    if self.nidec_interceptor is not None or not CC.longActive:
      pcm_speed = 0.0
      pcm_accel = int(0.0)
      if self.keep_pcm_acc and CC.longActive:
        pcm_accel = pcm_acc.hud_gas(CS.out.vEgo)
    elif self.CP.flags & HondaFlags.NIDEC_ALT_PCM_ACCEL:
      pcm_speed_V = [0.0,
                     clip(CS.out.vEgo - 3.0, 0.0, 100.0),
                     clip(CS.out.vEgo + 0.0, 0.0, 100.0),
                     clip(CS.out.vEgo + 5.0, 0.0, 100.0)]
      pcm_speed = float(interp(gas - brake, pcm_speed_BP, pcm_speed_V))
      pcm_accel = int(1.0 * self.params.NIDEC_GAS_MAX)
    else:
      pcm_speed_V = [0.0,
                     clip(CS.out.vEgo - 2.0, 0.0, 100.0),
                     clip(CS.out.vEgo + 2.0, 0.0, 100.0),
                     clip(CS.out.vEgo + 5.0, 0.0, 100.0)]
      pcm_speed = float(interp(gas - brake, pcm_speed_BP, pcm_speed_V))
      pcm_accel = int(clip((accel / 1.44) / max_accel, 0.0, 1.0) * self.params.NIDEC_GAS_MAX)

    if not self.CP.openpilotLongitudinalControl:
      if self.frame % 2 == 0 and not (self.CP.flags & (HondaFlags.BOSCH_RADARLESS | HondaFlags.BOSCH_CANFD)):
        can_sends.append(hondacan.create_bosch_supplemental_1(self.packer, self.CAN))
      # If using stock ACC, spam cancel command to kill gas when OP disengages.
      if pcm_cancel_cmd:
        can_sends.append(hondacan.spam_buttons_command(self.packer, self.CAN, CruiseButtons.CANCEL, self.CP))
      elif CC.cruiseControl.resume:
        can_sends.append(hondacan.spam_buttons_command(self.packer, self.CAN, CruiseButtons.RES_ACCEL, self.CP))
      else:
        # ICBM: stock ACC keeps the radar and does the following; openpilot only walks its set speed with
        # button presses. icbm_caller decides the direction; 0 means hold. Never in a cancel/resume frame.
        icbm_button = {1: CruiseButtons.RES_ACCEL, 2: CruiseButtons.DECEL_SET}.get(getattr(CS, "icbm_send_button", 0))
        if icbm_button is None:
          # Idle: the first press of the next run goes out on the next car frame.
          self.icbm_sync_phase = 0
        elif getattr(CS, "icbm_counter_sync", False):
          counter, self.icbm_last_car_counter, self.icbm_sync_phase = icbm_counter_sync_step(
            int(getattr(CS, "scm_buttons_counter", -1)), self.icbm_last_car_counter, self.icbm_sync_phase,
            icbm_button == CruiseButtons.DECEL_SET)
          if counter is not None:
            can_sends.append(hondacan.spam_buttons_command(self.packer, self.CAN, icbm_button, self.CP, counter=counter))
            self.last_button_frame = self.frame
        elif (self.frame - self.last_button_frame) * DT_CTRL > 0.05:
          can_sends.append(hondacan.spam_buttons_command(self.packer, self.CAN, icbm_button, self.CP))
          self.last_button_frame = self.frame

    else:
      # Send gas and brake commands.
      if self.frame % 2 == 0:
        ts = self.frame * DT_CTRL

        if self.CP.flags & HondaFlags.BOSCH:
          gas_force = braking = None
          if self.bosch_longitudinal is not None:
            self.accel, self.gas, gas_force, braking = self.bosch_longitudinal.update(CC, CS, accel)
            if self.insight_coast_log is not None:
              bl = self.bosch_longitudinal
              coast_msg = self.insight_coast_log.update(
                self.frame, CC.longActive, braking, gas_force, self.accel, self.gas,
                get_honda_bosch_wind_brake_mps2(CS.out.vEgo) * bl.bosch_wind_factor, math.sin(bl.pitch) * ACCELERATION_DUE_TO_GRAVITY,
                CS.out.vEgo, CS.out.aEgo, bl.pitch, hud_control.setSpeed)
              if coast_msg is not None:
                carlog.info(coast_msg)
          else:
            self.accel = float(clip(accel, self.params.BOSCH_ACCEL_MIN, ACCEL_MAX_TAKEOFF))
            self.gas = float(interp(accel, self.params.BOSCH_GAS_LOOKUP_BP, self.params.BOSCH_GAS_LOOKUP_V))

          stopping = actuators.longControlState == LongCtrlState.stopping
          if self.bosch_longitudinal is not None:
            stopping = self.bosch_longitudinal.stopping_flag(actuators.longControlState)  # MVL 770d31735: accel <= 0
          self.stopping_counter = self.stopping_counter + 1 if stopping else 0
          can_sends.extend(hondacan.create_acc_commands(self.packer, self.CAN, CC.enabled, CC.longActive, self.accel, self.gas,
                                                        self.stopping_counter, self.CP, gas_force=gas_force, braking=braking,
                                                        coast_hold=bool(self.bosch_longitudinal is not None and self.bosch_longitudinal.coast_withhold),
                                                        gas_bridge=bool(self.bosch_longitudinal is not None and self.bosch_longitudinal.gas_bridge_active)))
        else:
          brake_fraction = np.clip(self.brake_last - wind_brake, 0.0, 1.0)
          if self.CP.flags & HondaFlags.HYBRID:
            apply_brake = hybrid_brake_command(brake_fraction, CS.out.vEgo)
          else:
            apply_brake = int(np.clip(brake_fraction * self.params.NIDEC_BRAKE_MAX, 0, self.params.NIDEC_BRAKE_MAX - 1))
          pump_on, self.last_pump_ts = brake_pump_hysteresis(apply_brake, self.apply_brake_last, self.last_pump_ts, ts)

          pcm_override = True
          can_sends.append(hondacan.create_brake_command(self.packer, self.CAN, apply_brake, pump_on,
                                                         pcm_override, pcm_cancel_cmd, alert_fcw, CS.stock_brake,
                                                         hybrid=bool(self.CP.flags & HondaFlags.HYBRID)))
          self.apply_brake_last = apply_brake
          self.brake = float(brake_fraction) if self.CP.flags & HondaFlags.HYBRID else apply_brake / self.params.NIDEC_BRAKE_MAX
          if self.nidec_interceptor is not None:
            command = self.nidec_interceptor.update(CC, CS, gas, brake, wind_brake)
            can_sends.append(create_command(self.packer, command, (self.frame // 2) % 16))

    if CS.out.steeringPressed:
      self.override_frames = max(self.override_frames, 0) + 1
    elif self.override_frames >= 50:
      self.override_frames = -1
    elif -100 < self.override_frames < 0:
      self.override_frames -= 1
    else:
      self.override_frames = 0

    # Send dashboard UI commands.
    if self.frame % 10 == 0:
      if self.CP.openpilotLongitudinalControl:
        # On Nidec, this also controls longitudinal positive acceleration
        can_sends.append(hondacan.create_acc_hud(self.packer, self.CAN.pt, self.CP, CC.enabled, pcm_speed, pcm_accel,
                                                 hud_control, hud_v_cruise, CS.is_metric, CS.acc_hud,
                                                 clear_dash_faults=(self.dash_fault_settings is not None and
                                                                    self.dash_fault_settings.current())))

      steering_available = CS.out.cruiseState.available and CS.out.vEgo > max(self.params.STEER_GLOBAL_MIN_SPEED, self.CP.minSteerSpeed)
      # the cluster shows outline lanes once the driver has turned the wheel for 0.5 s and fills them 1 s after letting
      # go, so a nudge mid-lane does not blink them
      overridden = self.override_frames >= 50 or (-100 < self.override_frames < 0)
      # outline lanes while openpilot is engaged, at any speed; fill them only while it steers above the minimum
      # steer speed. The car cannot see an AOL pause, so a paused AOL with openpilot off shows no lanes.
      engaged = CS.out.cruiseState.available and (CC.enabled or CC.latActive)
      can_sends.extend(hondacan.create_lkas_hud(self.packer, self.CAN.lkas, self.CP, hud_control, CC.latActive,
                                                steering_available, alert_steer_required, CS.lkas_hud,
                                                lanes_active=CC.latActive and not overridden and steering_available,
                                                lanes_outline=engaged))

      if self.CP.openpilotLongitudinalControl:
        # TODO: combining with create_acc_hud block above will change message order and will need replay logs regenerated
        if self.CP.flags & HondaFlags.BOSCH and not (self.CP.flags & HondaFlags.BOSCH_RADARLESS):
          can_sends.append(hondacan.create_radar_hud(self.packer, self.CAN.pt))
        if self.CP.carFingerprint == CAR.HONDA_CIVIC_BOSCH:
          can_sends.append(hondacan.create_legacy_brake_command(self.packer, self.CAN.pt))
        if not (self.CP.flags & HondaFlags.BOSCH):
          self.speed = pcm_speed
          self.gas = (self.nidec_interceptor.command if self.nidec_interceptor is not None else
                      pcm_accel / self.params.NIDEC_GAS_MAX)

    # B-CAN turn signals: the body BCM holds the real lamp for the whole lane change
    if self.bcan_blinker is not None:
      enabled = CS.body_valid and (self.bcan_blinker_settings.current() if self.bcan_blinker_settings is not None else False)
      can_sends.extend(self.bcan_blinker.update(CC, CS, enabled, now_nanos * 1e-9))
      # carstate reads this next frame to keep a quick stalk tap's intent alive while the lamp is held
      CS.bcan_holding_side = self.bcan_blinker.holding_side if enabled else None

    if self.accord_mvl_stock is not None:
      can_sends.extend(self.accord_mvl_stock.update(self.packer, self.CAN, self.CP, CC, CS, self.frame))

    if self.interceptor_learning_params is not None:
      self.interceptor_learning_params.persist(self.frame)
    if self.bosch_learning_params is not None:
      self.bosch_learning_params.persist(self.frame)

    new_actuators = actuators.as_builder()
    new_actuators.speed = self.speed
    new_actuators.accel = self.accel
    new_actuators.gas = self.gas
    new_actuators.brake = self.brake
    new_actuators.torque = self.last_torque
    new_actuators.torqueOutputCan = apply_torque
    if self.angle_sender is not None:
      new_actuators.torque = 0.
      new_actuators.torqueOutputCan = 0.
      new_actuators.steeringAngleDeg = self.angle_sender.out_angle
    elif self.angle_mode:
      new_actuators.steeringAngleDeg = apply_angle  # torqueOutputCan above is the 0xE4 field as sent (-10 x deg)
    elif self.lat_model is not None:
      # effective torque (request plus only the limiting that happened), not the raw wire: controlsd freezes the
      # integrator when this differs from the request, and torqued fits latAccelFactor to it (lateral_model, "Reporting")
      new_actuators.torque = self.lat_model.reported_torque(actuators.torque, self.steer_torque, self.last_torque, self.steer_limit)

    if self.lat_model is not None and self.lat_model_store is not None and self.frame % 6000 == 3000:
      self.lat_model_store.put(self.lat_model.learned_values())

    self.frame += 1
    if _projection is not None:
      _projection.finish(new_actuators.torque)
    return new_actuators, can_sends
