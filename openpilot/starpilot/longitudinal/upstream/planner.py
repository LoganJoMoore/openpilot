#!/usr/bin/env python3
import math
import numpy as np

import openpilot.cereal.messaging as messaging
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.starpilot.longitudinal.upstream.mpc import LongitudinalMpc, LongitudinalPlanSource, get_T_FOLLOW
from openpilot.starpilot.longitudinal.upstream.mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan, should_stop
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.starpilot.longitudinal.set_speed_assist.controller import SetSpeedAssistController
from openpilot.starpilot.longitudinal.set_speed_assist.hook import e2e_candidate as set_speed_assist_candidate
from openpilot.starpilot.longitudinal.cruise_ceiling import select_cruise_ceiling
from openpilot.starpilot.longitudinal.downhill_coast import DownhillCoast, RollDown, must_slow
from openpilot.starpilot.longitudinal.dash_speed import DashSpeedRatio
from openpilot.starpilot.longitudinal.highway_follow import HighwayFollow, follow_time
from openpilot.starpilot.longitudinal.cruise_trim import CruiseTrim
from openpilot.starpilot.longitudinal.lead_comfort import CameraCheck, FarLead, NewFarLead, near_lead_cap
from openpilot.starpilot.longitudinal.curve_brake import CurveBrake, plan_lat
from openpilot.starpilot.longitudinal.lead_response import LeadResponse
from openpilot.starpilot.longitudinal.smooth_stop import SmoothStop
from openpilot.starpilot.longitudinal.lead_reaction import (CHANGING, LEAVE_JERK, CloseUp, LaneChangeBrake, LeavingLead, TurnedOff)

A_CRUISE_MAX_VALS = [1.6, 1.2, 0.8, 0.6]
A_CRUISE_MAX_BP = [0., 10.0, 25., 40.]
J_CRUISE_VALS = [1.6, 1.2, 0.8, 0.6]
A_CRUISE_MIN = -1.2
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]
ALLOW_THROTTLE_THRESHOLD = 0.4
MIN_ALLOW_THROTTLE_SPEED = 2.5

# Lookup table for turns
_A_TOTAL_MAX_V = [1.7, 3.2]
_A_TOTAL_MAX_BP = [20., 40.]

def get_max_accel(v_ego):
  return np.interp(v_ego, A_CRUISE_MAX_BP, A_CRUISE_MAX_VALS)

def get_coast_accel(pitch):
  return np.sin(pitch) * -5.65 - 0.3  # fitted from data using xx/projects/allow_throttle/compute_coast_accel.py

def get_cruise_accel(e2e, v_cruise, v_ego, a_cruise_prev, angle_steers, CP, dt, accel_coast, allow_throttle, *,
                     predicted_speed: float | None = None, downhill_accel: float | None = None, roll_accel: float | None = None,
                     jerk_limit=True):  # BOSCH-A: jerk_limit=False only for the engage init (hook 3/3)
  max_accel = ACCEL_MAX if e2e else get_max_accel(v_ego)

  if not e2e:
    a_total_max = np.interp(v_ego, _A_TOTAL_MAX_BP, _A_TOTAL_MAX_V)
    a_y = v_ego ** 2 * angle_steers * CV.DEG_TO_RAD / (CP.steerRatio * CP.wheelbase)
    a_x_allowed = math.sqrt(max(a_total_max ** 2 - a_y ** 2, 0.))
    max_accel = min(max_accel, a_x_allowed)
    if not allow_throttle:
      clipped_accel_coast = max(accel_coast, ACCEL_MIN)
      coast_limit = np.interp(v_ego, [MIN_ALLOW_THROTTLE_SPEED, MIN_ALLOW_THROTTLE_SPEED*2], [max_accel, clipped_accel_coast])
      max_accel = min(max_accel, coast_limit)

  target_accel = np.clip(v_cruise - (v_ego if predicted_speed is None else predicted_speed), A_CRUISE_MIN, max_accel)
  if downhill_accel is not None:  # Coast Downhills: brake no harder than this above the set speed
    target_accel = max(target_accel, min(downhill_accel, max_accel))
  if roll_accel is not None:  # Coast to Lower Speeds: slow to a lower target no harder than the car's coast
    target_accel = max(target_accel, min(roll_accel, max_accel))
  if not jerk_limit:
    return float(target_accel)
  j_cruise = np.interp(v_ego, A_CRUISE_MAX_BP, J_CRUISE_VALS)
  target_accel = float(np.clip(target_accel, a_cruise_prev - j_cruise * dt, a_cruise_prev + j_cruise * dt))

  return target_accel


class LongitudinalPlanner:
  def __init__(self, CP, init_v=0.0, init_a=0.0, dt=DT_MDL, *, developer_tuning=None, bosch_a=None):
    self.CP = CP
    tuning = developer_tuning or {}
    self.action_delay_override = tuning.get("delay")
    self.stop_speed = tuning.get("stop_speed", .3)
    self.accel_ceiling = min(ACCEL_MAX, tuning.get("max_accel", ACCEL_MAX))
    self.mpc = LongitudinalMpc(dt=dt)
    # ---- BOSCH-A HOOK 1/3 (owner toggles; not in upstream 521db4c8) ----
    # Same two features, same car gates and same order relative to the MPC and the final clip as StarPilot's
    # selfdrive/controls/lib/longitudinal_planner.py. There are no toggles (owner 2026-11-13): on a verified Bosch-A Honda
    # with openpilot longitudinal HumanFollowing, HumanAcceleration and Stock Brake Feel (with the brake onset ramp inside
    # it) are always on (Stock Brake Feel only with the radar on; HumanFollowing/HumanAcceleration,
    # the release smoothing and the Accel Boost lead gate also vision-only); any other car gets upstream's planner. `bosch_a` is ignored (kept for
    # replay harnesses).
    self.bosch_a_model_leads = None  # HumanFollowing + HumanAcceleration
    self.bosch_a_long = None         # Stock Brake Feel
    import time
    from openpilot.starpilot.longitudinal import human_acceleration, human_following
    if human_following.enabled_for(CP):
      from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import ModelLeadHistory, qualified_model_leads
      self.bosch_a_model_leads = ModelLeadHistory()
      self.bosch_a_human = (human_following, human_acceleration, qualified_model_leads, time.monotonic_ns)
    from openpilot.starpilot.longitudinal.honda_bosch_a_long import HondaBoschALongEnhancement
    enhancement = HondaBoschALongEnhancement(CP, dt)
    self.bosch_a_long = enhancement if enhancement.stock_feel else None
    self.new_far_lead = NewFarLead(dt) if self.bosch_a_long is not None else None  # lead_comfort.py
    self.camera_check = CameraCheck(dt) if self.bosch_a_long is not None else None
    # Bosch-A brake release smoothing + short plan read-ahead (always on for Bosch-A Hondas; bosch_a_release.py).
    from openpilot.starpilot.longitudinal.bosch_a_release import BoschARelease
    self.bosch_a_release = BoschARelease(CP, dt)
    # Less gas / brake back-and-forth (always on for Bosch-A Hondas, radar on or vision-only; pedal_smoothing.py).
    from openpilot.starpilot.longitudinal.pedal_smoothing import PedalSmoothing
    self.pedal_smoothing = PedalSmoothing(CP, dt)
    self.far_lead = FarLead(dt)
    self.lane_change_brake = LaneChangeBrake(dt)
    self.turned_off = TurnedOff(dt)
    self.leaving_lead = LeavingLead(dt)
    self.curve_brake = CurveBrake(self.pedal_smoothing.enabled, dt)  # slower into curves, no boost toward them (curve_brake.py)
    # Bosch-A stop hold + no gas inside the stop gap (always on for Bosch-A Hondas with the radar; bosch_a_stop_gap.py).
    from openpilot.starpilot.longitudinal.bosch_a_stop_gap import BoschAStopGap
    self.bosch_a_stop_gap = BoschAStopGap(CP, dt)
    from openpilot.starpilot.longitudinal.bosch_a_toggles import vehicle_supported
    # lead gate on Bosch-A Hondas, radar on or vision-only (owner 2026-11-13); same as the StarPilot planner (commaai/openpilot#39015)
    self.accel_boost = AccelBoost()  # upstream per-personality boost (commaai 7e5662a4db, 8ca7fef60d)
    self.boost_lead_gate = vehicle_supported(CP)  # gates only the Set Speed Assist lift
    self.accel_boost_added = 0.0  # what the boost added to the e2e target this frame; published as accelBoost
    self.set_speed_assist = SetSpeedAssistController(dt=dt)
    self.set_speed_assist_active = False  # SetSpeedAssist owns the e2e candidate this frame; Accel Boost is off
    # ---- end BOSCH-A HOOK ----
    self.fcw = False
    self.dt = dt
    self.curve_speed = CurveSpeed(dt)
    self.downhill_coast = DownhillCoast()  # plannerd refreshes its settings; off by default
    self.roll_down = RollDown()  # Coast to Lower Speeds; plannerd refreshes it; off by default
    self.dash_speed = DashSpeedRatio(dt)  # Match Dashboard Speed; plannerd refreshes it
    self.highway_follow = HighwayFollow()  # Closer Highway Following; plannerd refreshes it; no change until then
    self.lead_response = LeadResponse()  # Faster Lead Reaction; plannerd refreshes it; off by default
    self.smooth_stop = SmoothStop(dt)  # Smoother Stops; plannerd refreshes it; off by default
    self.close_up = CloseUp(dt)  # the model does not hold the car back from that gap (lead_reaction.py)
    self.cruise_trim = CruiseTrim(dt)
    self.cruise_in_charge = False
    self.allow_throttle = True
    self.cruise_ceiling_mps = math.inf

    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.a_cruise = init_a
    self.output_a_target = init_a
    self.a_command = init_a  # output_a_target after the command filter: what the car gets, never fed back into the plan
    self.output_should_stop = False

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)

  def update(self, sm, *, cruise_ceiling=None):
    if len(sm['carControl'].orientationNED) == 3:
      accel_coast = get_coast_accel(sm['carControl'].orientationNED[1])
    else:
      accel_coast = ACCEL_MAX

    v_ego = sm['carState'].vEgo
    v_cruise_kph = min(sm['carState'].vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS
    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off
    ceiling = select_cruise_ceiling(
      cruise_ceiling, driver_v_cruise_kph=sm['carState'].vCruise, driver_cruise_mps=v_cruise,
      system_long_available=self.CP.openpilotLongitudinalControl, long_control_active=not long_control_off,
      selfdrive_enabled=sm['selfdriveState'].enabled, force_decel=sm['controlsState'].forceDecel,
    )
    self.cruise_ceiling_mps = cruise_ceiling.speed_mps if ceiling.status == 'above_driver' else math.inf
    if ceiling.effective_mps is not None:
      v_cruise = ceiling.effective_mps
    # Match Dashboard Speed: targets are in dashboard terms; vEgo reads off by the learned dashboard/vEgo ratio
    self.dash_speed.update(float(sm['carState'].vEgo), float(sm['carState'].vEgoCluster), float(sm['carState'].aEgo))
    v_cruise = self.dash_speed.to_planner(v_cruise)
    self.cruise_ceiling_mps = self.dash_speed.to_planner(self.cruise_ceiling_mps)
    if sm['controlsState'].forceDecel:
      v_cruise = 0.0

    # Reset current state when not engaged, or user is controlling the speed
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['selfdriveState'].enabled
    # PCM cruise speed may be updated a few cycles later, check if initialized
    v_cruise_initialized = sm['carState'].vCruise != V_CRUISE_UNSET
    reset_state = reset_state or not v_cruise_initialized

    throttle_probs = sm['modelV2'].meta.disengagePredictions.gasPressProbs
    throttle_prob = throttle_probs[1] if len(throttle_probs) > 1 else 1.0
    self.allow_throttle = throttle_prob > ALLOW_THROTTLE_THRESHOLD or v_ego <= MIN_ALLOW_THROTTLE_SPEED

    steer_angle_without_offset = sm['carState'].steeringAngleDeg - sm['vehicleParameters'].angleOffsetDeg

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.output_a_target = np.clip(sm['carState'].aEgo, ACCEL_MIN, ACCEL_MAX)
      self.a_cruise = self.output_a_target
      self.curve_speed.reset()
      self.accel_boost.reset()

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    # a radar speed that drops faster than any car can brake, with the camera's lead steady, is a glitch (ImplausibleDropBound)
    radar_state = sm['radarState'] if self.bosch_a_long is None else self.bosch_a_long.without_glitches(sm['radarState'], sm['modelV2'])
    # a far lead the radar has only just found reads as braking hard while the camera sees it hold its speed (lead_comfort.py)
    if self.new_far_lead is not None:
      radar_state = self.new_far_lead.bound(radar_state, sm['modelV2'].leadsV3, v_ego)
    leads = (radar_state.leadOne, radar_state.leadTwo)
    t_follow = follow_time(get_T_FOLLOW(sm['selfdriveState'].personality), v_ego, self.highway_follow.reduction)
    model_leads, model_v = sm['modelV2'].leadsV3, sm['modelV2'].velocity.x
    camera_v = (v_ego + float(model_leads[0].v[0]) - float(model_v[0])
                if len(model_leads) and model_leads[0].prob > .5 and len(model_leads[0].v) and len(model_v) else None)
    self.mpc.set_weights(prev_accel_constraint, personality=sm['selfdriveState'].personality)
    self.mpc.set_cur_state(self.v_desired_filter.x, self.output_a_target)
    # ---- BOSCH-A HOOK 2/3: HumanFollowing lead paths and the HumanAcceleration MPC cap (StarPilot planner: the
    # mpc.update call). Empty (stock call) unless the car passes human_following.enabled_for. ----
    bosch_a_mpc = {}
    if self.bosch_a_model_leads is not None:
      human_following, human_acceleration, qualified_model_leads, clock_ns = self.bosch_a_human
      human_accel_base = ACCEL_MAX if sm['selfdriveState'].experimentalMode else get_max_accel(v_ego)
      model = qualified_model_leads(sm, clock_ns(), self.bosch_a_model_leads)
      bosch_a_mpc = {'lead_paths': human_following.upstream_lead_paths(model, radar_state, self.mpc.x0[1])}
      if human_acceleration.applies(sm['selfdriveState'].personality):
        bosch_a_mpc['acceleration_max'] = human_acceleration.cap(human_accel_base, v_cruise, v_ego)
    # ---- end BOSCH-A HOOK ----
    self.mpc.update(radar_state, personality=sm['selfdriveState'].personality, **bosch_a_mpc, **self.highway_follow.mpc_args())

    self.v_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC[:-1], self.mpc.j_solution)

    # TODO counter is only needed because radar is glitchy, remove once radar is gone
    self.fcw = self.mpc.crash_cnt > 2 and not sm['carState'].standstill
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Save starting point for next iteration
    a_prev = self.output_a_target

    action_delay = self.CP.longitudinalActuatorDelay if self.action_delay_override is None else self.action_delay_override
    action_t = self.bosch_a_release.action_t(action_delay)
    output_a_target_mpc = get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX,
                                              action_t=action_t)
    output_should_stop_mpc = should_stop(v_ego, output_a_target_mpc, self.stop_speed)
    output_a_target_mpc = self.lead_response.update(
      leads, float(output_a_target_mpc), v_ego, t_follow, get_T_FOLLOW(sm['selfdriveState'].personality),
      allowed=not (reset_state or sm['carState'].standstill), gas=not (self.fcw or output_should_stop_mpc))
    curve_offset = self.curve_speed.update(sm['modelV2'], sm['vehicleParameters'].roll)
    output_a_target_e2e = sm['modelV2'].action.desiredAcceleration + curve_offset
    output_should_stop_e2e = sm['modelV2'].action.shouldStop

    downhill_accel = self.downhill_accel(sm, v_cruise, ceiling, action_t, blocked=bool(
      reset_state or self.fcw or output_should_stop_mpc or output_should_stop_e2e or curve_offset < 0.0))

    roll_accel = self.roll_accel(sm, v_cruise, ceiling, action_t, blocked=bool(
      reset_state or self.fcw or output_should_stop_mpc or output_should_stop_e2e))

    trim = self.cruise_trim.update(v_cruise, v_ego, float(sm['carState'].aEgo), cruising=self.cruise_in_charge, allowed=bool(
      not reset_state and ceiling.effective_mps is None and not sm['controlsState'].forceDecel and
      not (sm['carState'].gasPressed or sm['carState'].brakePressed)))

    a_cruise_prev = self.a_cruise  # Set Speed Assist's floor takes last frame's cruise candidate
    self.a_cruise = get_cruise_accel(sm['selfdriveState'].experimentalMode, v_cruise + trim, v_ego,
                                     self.a_cruise, steer_angle_without_offset, self.CP, self.dt,
                                     accel_coast, self.allow_throttle,
                                     predicted_speed=(self.roll_down.cruise_speed(self.v_desired_filter.x, v_ego, v_cruise)
                                                      if ceiling.effective_mps is None and not sm['controlsState'].forceDecel else None),
                                     downhill_accel=downhill_accel, roll_accel=roll_accel)
    cruise_should_stop = should_stop(v_ego, self.a_cruise, self.stop_speed)

    # Accel Boost (commaai per-personality boost): adds a bias and a gain on the model's accel to the e2e target while the plan
    # ahead is clear; no gas override involved. curve_offset is the Curve Speed offset already inside the e2e target.
    # With the SetSpeedAssist param on (default off) Set Speed Assist replaces Accel Boost, which then does not run. Off, and
    # with no lift left to ease out, this is exactly the Accel Boost call. is_e2e: the e2e candidate is taken below only in
    # experimentalMode; a_mpc: the MPC candidate above at the planner's action time; v_target: v_cruise after the ceiling.
    unboosted_e2e = output_a_target_e2e
    output_a_target_e2e, self.set_speed_assist_active = set_speed_assist_candidate(
      self.set_speed_assist, self.accel_boost, sm, a_model=output_a_target_e2e, a_mpc=output_a_target_mpc,
      a_cruise_prev=a_cruise_prev, a_cruise=self.a_cruise, v_target=v_cruise,
      is_e2e=bool(sm['selfdriveState'].experimentalMode), reset_state=bool(reset_state),
      lead_gate=self.boost_lead_gate, curve_offset=curve_offset)
    if not self.set_speed_assist_active:  # Bosch-A Hondas: no boost while the model brakes at low speed (pedal_smoothing.boost_share)
      output_a_target_e2e = self.pedal_smoothing.boost(float(unboosted_e2e), float(output_a_target_e2e), v_ego)
      output_a_target_e2e = unboosted_e2e + (output_a_target_e2e - unboosted_e2e) * self.curve_brake.boost_share(
        sm['modelV2'], float(unboosted_e2e), v_ego, v_cruise, sm['vehicleParameters'].roll)
    self.accel_boost_added = 0.0 if self.set_speed_assist_active else float(output_a_target_e2e - unboosted_e2e)
    # Coast instead of braking (CoastToLowerSpeed): the model slows no harder than the car coasts unless it has to
    e2e_floor = self.model_coast_floor(sm, curve_offset, blocked=bool(
      reset_state or self.fcw or output_should_stop_mpc or output_should_stop_e2e))
    if e2e_floor is not None:
      output_a_target_e2e = max(output_a_target_e2e, e2e_floor)
    output_a_target_e2e = self.curve_brake.limit(float(output_a_target_e2e), sm['modelV2'], v_ego, sm['vehicleParameters'].roll, bool(reset_state))

    path, speeds, cs = sm['modelV2'].position.x, sm['modelV2'].velocity.x, sm['carState']
    output_a_target_e2e = self.smooth_stop.limit(  # Smoother Stops: even braking for a stop the model already expects
      float(output_a_target_e2e), path_end=float(path[-1]) if len(path) else math.nan, end_speed=float(speeds[-1]) if len(speeds) else math.nan,
      path_lat=plan_lat(speeds, sm['modelV2'].orientationRate.z, sm['vehicleParameters'].roll), v_ego=v_ego,
      lead=bool(leads[0].present or leads[1].present),
      allowed=bool(sm['selfdriveState'].experimentalMode and not (reset_state or cs.standstill or cs.gasPressed or cs.brakePressed)))

    # Stock Brake Feel depth cap on the lead MPC candidate only (no need floor here; the build rate is in step()); d2 t1297.6 red-light let-off, 2026-11-15
    lead_a = output_a_target_mpc
    if self.bosch_a_long is not None:
      lead_a = self.bosch_a_long.lead(
        lead_one=radar_state.leadOne, lead_two=radar_state.leadTwo, target=float(output_a_target_mpc),
        v_ego=v_ego, stopping=bool(output_should_stop_mpc), standstill=bool(sm['carState'].standstill),
        reset_state=bool(reset_state), fcw=bool(self.fcw), floor=False)
      calm = self.bosch_a_long.stock_feel and not (reset_state or self.fcw or output_should_stop_mpc or self.bosch_a_long.emergency)
      lead_a = self.far_lead.update(leads, float(lead_a), v_ego, t_follow, camera_v, active=bool(calm))
      if calm:
        lead_a = self.lane_change_brake.update(leads, float(lead_a), v_ego, str(sm['modelV2'].meta.laneChangeState) in CHANGING, camera_v,
                                               None if camera_v is None or not len(model_leads[0].x) else float(model_leads[0].x[0]) - RADAR_TO_CAMERA)
    if self.pedal_smoothing.enabled:
      seen = len(model_leads) > 0 and len(model_leads[0].x) > 0
      lead_a = self.turned_off.update(leads, float(lead_a), float(unboosted_e2e), v_ego, float(model_leads[0].prob) if seen else None,
                                      float(model_leads[0].x[0]) - RADAR_TO_CAMERA if seen else None,
                                      reset=bool(reset_state or self.fcw or output_should_stop_mpc or sm['carState'].standstill or
                                                 not sm['selfdriveState'].experimentalMode))
      path = sm['modelV2'].position
      lead_a = self.leaving_lead.update(
        leads, float(lead_a), float(unboosted_e2e), v_ego,
        float(np.interp(float(leads[0].dRel) + RADAR_TO_CAMERA, path.x, path.y)) if len(path.x) and len(path.x) == len(path.y) else None,
        float(model_leads[0].prob) if seen else None, float(model_leads[0].x[0]) - RADAR_TO_CAMERA if seen else None, camera_v,
        reset=bool(reset_state or self.fcw or output_should_stop_mpc or sm['carState'].standstill or
                   not sm['selfdriveState'].experimentalMode))
    if self.camera_check is not None:  # the radar's lead slows, the camera's does not (lead_comfort.py)
      sees = len(model_leads) > 0 and len(model_leads[0].x) > 0 and len(model_leads[0].a) > 0 and camera_v is not None
      lead_a = self.camera_check.update(
        leads, float(lead_a), float(unboosted_e2e), v_ego,
        (float(model_leads[0].prob), float(model_leads[0].x[0]) - RADAR_TO_CAMERA, camera_v, float(model_leads[0].a[0])) if sees else None,
        reset=bool(reset_state or self.fcw or output_should_stop_mpc or sm['carState'].standstill or
                   not sm['selfdriveState'].experimentalMode))
    if self.pedal_smoothing.enabled:  # Closer Highway Following: the model does not hold the gas back behind a steady lead
      cs = sm['carState']
      output_a_target_e2e = self.close_up.update(
        float(output_a_target_e2e), float(lead_a), float(unboosted_e2e), radar_state.leadOne, sm['modelV2'], v_ego, t_follow,
        plan_lat(sm['modelV2'].velocity.x, sm['modelV2'].orientationRate.z, sm['vehicleParameters'].roll),
        allowed=bool(self.highway_follow.reduction > 0.0 and sm['selfdriveState'].experimentalMode and
                     not (reset_state or self.fcw or output_should_stop_mpc or output_should_stop_e2e or cs.standstill or
                          cs.leftBlinker or cs.rightBlinker or cs.gasPressed or cs.brakePressed or sm['controlsState'].forceDecel) and
                     str(sm['modelV2'].meta.laneChangeState) not in CHANGING and curve_offset >= 0.0 and self.curve_brake.brake <= 0.0))
    candidates = [(lead_a, self.mpc.source, output_should_stop_mpc),
                  (self.a_cruise, LongitudinalPlanSource.cruise, cruise_should_stop)]
    if sm['selfdriveState'].experimentalMode:
      candidates.append((output_a_target_e2e, LongitudinalPlanSource.e2e, output_should_stop_e2e))

    output_a_target, self.mpc.source, _ = min(candidates, key=lambda c: c[0])
    self.cruise_in_charge = self.mpc.source == LongitudinalPlanSource.cruise
    self.output_should_stop = any(should_stop for _, _, should_stop in candidates)
    # ---- BOSCH-A HOOK 3/3: last shapers before the final clip, in StarPilot's order (HumanAcceleration cap, then
    # the Stock Brake Feel step). Inert on any car that is not a verified Bosch-A Honda. ----
    if 'acceleration_max' in bosch_a_mpc:  # unset when HumanAcceleration skips this personality
      output_a_target = min(output_a_target, bosch_a_mpc['acceleration_max'])  # >= 0: braking passes through
    if self.bosch_a_long is not None and self.bosch_a_long.stock_feel and reset_state:
      # Engage init (Stock Brake Feel only): while long is off, a_cruise starts the first engaged frame at
      # min(aEgo, cruise target) instead of aEgo (jerk-limited around aEgo), so it does not ramp down from a positive
      # aEgo at j_cruise while already at/above the set speed. When target >= aEgo this is the stock value. Bounded:
      # lowers only, never below the cruise floor (A_CRUISE_MIN); output_a_target and the MPC state are unchanged;
      # after engage get_cruise_accel jerk-limits from here and step() still limits brake onset.
      self.a_cruise = min(self.a_cruise, get_cruise_accel(sm['selfdriveState'].experimentalMode, v_cruise, v_ego,
                                                          self.a_cruise, steer_angle_without_offset, self.CP,
                                                          self.dt, accel_coast, self.allow_throttle, jerk_limit=False))
    if self.bosch_a_long is not None and self.bosch_a_long.stock_feel and not reset_state:
      sure = len(model_leads) > 0 and len(model_leads[0].x) > 0 and model_leads[0].prob > 0.9
      output_a_target = near_lead_cap((radar_state.leadOne, radar_state.leadTwo), float(output_a_target), v_ego,
                                      float(model_leads[0].x[0]) - RADAR_TO_CAMERA if sure else None)
    if self.bosch_a_long is not None:
      output_a_target = self.bosch_a_long.step(
        lead_one=radar_state.leadOne, lead_two=radar_state.leadTwo, prev=float(a_prev),
        target=float(output_a_target), v_ego=v_ego, stopping=bool(self.output_should_stop),
        standstill=bool(sm['carState'].standstill), reset_state=bool(reset_state), fcw=bool(self.fcw))
    output_a_target = self.bosch_a_release.smooth(float(a_prev), float(output_a_target),
                                                 reset=bool(reset_state or sm['carState'].standstill),
                                                 fast_jerk=LEAVE_JERK if self.leaving_lead.active else None)
    output_a_target = self.pedal_smoothing.limit_rise(float(a_prev), float(output_a_target), v_ego,
                                                      bool(sm['carState'].leftBlinker or sm['carState'].rightBlinker),
                                                      reset=bool(reset_state), standstill=bool(sm['carState'].standstill),
                                                      turned_off=self.turned_off.quick_gas or self.leaving_lead.quick_gas)
    output_a_target, self.output_should_stop = self.bosch_a_stop_gap.step(
      lead_one=sm['radarState'].leadOne, lead_two=sm['radarState'].leadTwo, target=float(output_a_target),
      should_stop=bool(self.output_should_stop), v_ego=v_ego, standstill=bool(sm['carState'].standstill),
      reset_state=bool(reset_state))
    # ---- end BOSCH-A HOOK ----
    self.output_a_target = np.clip(output_a_target, ACCEL_MIN, self.accel_ceiling)
    self.a_command = self.pedal_smoothing.output(
      float(self.output_a_target), v_ego, (sm['radarState'].leadOne, sm['radarState'].leadTwo),
      reset=bool(reset_state or self.fcw or self.output_should_stop or sm['carState'].standstill))

    self.v_desired_filter.x = self.v_desired_filter.x + self.dt * (self.output_a_target + a_prev) / 2.0

  def downhill_accel(self, sm, v_cruise, ceiling, action_t, *, blocked):
    """Coast Downhills: the floor for the cruise candidate, or None. Lead and model candidates are never changed."""
    if self.downhill_coast.surplus_mps <= 0.0:
      self.downhill_coast.active = False
      return None
    cs, orientation = sm['carState'], sm['carControl'].orientationNED
    # A speed limit that is not lowering the set speed still caps the allowance.
    limit = V_CRUISE_MAX * CV.KPH_TO_MS
    if ceiling.status == 'above_driver':
      limit = min(limit, self.cruise_ceiling_mps)
    allowed = (not blocked and ceiling.status in ('absent', 'above_driver') and len(orientation) == 3 and
               not (sm['controlsState'].forceDecel or cs.standstill or cs.gasPressed or cs.brakePressed) and
               not (sm['radarState'].leadOne.present or sm['radarState'].leadTwo.present) and
               sm.all_checks(['carState', 'carControl', 'controlsState', 'radarState', 'modelV2']))
    return self.downhill_coast.update(allowed=bool(allowed), set_speed=v_cruise, speed=cs.vEgo, accel=cs.aEgo,
                                      pitch=orientation[1] if len(orientation) == 3 else math.nan, limit=limit, delay=action_t)

  def roll_accel(self, sm, v_cruise, ceiling, action_t, *, blocked):
    """Coast to Lower Speeds: the floor for the cruise candidate while above a lower target, or None."""
    if not self.roll_down.enabled:
      self.roll_down.active = False
      return None
    cs, orientation = sm['carState'], sm['carControl'].orientationNED
    allowed = (not blocked and ceiling.status in ('absent', 'above_driver', 'applied') and len(orientation) == 3 and
               not (sm['controlsState'].forceDecel or cs.standstill or cs.gasPressed or cs.brakePressed) and
               sm.all_checks(['carState', 'carControl', 'controlsState', 'radarState', 'modelV2']))
    return self.roll_down.update(allowed=bool(allowed), target=v_cruise, speed=cs.vEgo, accel=cs.aEgo, delay=action_t,
                                 pitch=orientation[1] if len(orientation) == 3 else math.nan, surplus=self.downhill_coast.surplus_mps)

  def model_coast_floor(self, sm, curve_offset, *, blocked):
    """Coast instead of braking: the floor for the e2e candidate when slowing is not needed (no stop, lead or curve), or None."""
    if not self.roll_down.enabled:
      return None
    cs, orientation, model, lead = sm['carState'], sm['carControl'].orientationNED, sm['modelV2'], sm['radarState'].leadOne
    allowed = (not blocked and len(orientation) == 3 and
               not (sm['controlsState'].forceDecel or cs.standstill or cs.gasPressed or cs.brakePressed) and
               sm.all_checks(['carState', 'carControl', 'controlsState', 'radarState', 'modelV2']))
    if not allowed:
      return None
    need = must_slow(v_ego=cs.vEgo, plan_t=model.velocity.t, plan_v=model.velocity.x, plan_yaw_rate=model.orientationRate.z,
                     lead_present=bool(lead.present), lead_d=float(lead.dRel), lead_v=float(lead.vLead), curve_offset=float(curve_offset))
    return self.roll_down.model_floor(allowed=True, speed=cs.vEgo, pitch=orientation[1], need=need)

  def publish(self, sm, pm):
    plan_send = messaging.new_message('longitudinalPlan')

    plan_send.valid = sm.all_checks()

    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.modelMonoTime = sm.logMonoTime['modelV2']
    longitudinalPlan.processingDelay = (plan_send.logMonoTime / 1e9) - sm.logMonoTime['modelV2']
    longitudinalPlan.solverExecutionTime = self.mpc.solve_time

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    longitudinalPlan.hasLead = sm['radarState'].leadOne.present
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    longitudinalPlan.aTarget = float(self.a_command)
    longitudinalPlan.shouldStop = bool(self.output_should_stop)
    longitudinalPlan.allowBrake = True
    longitudinalPlan.allowThrottle = bool(self.allow_throttle)
    longitudinalPlan.accelBoost = 0.0 if self.set_speed_assist_active else float(self.accel_boost_added)

    pm.send('longitudinalPlan', plan_send)
