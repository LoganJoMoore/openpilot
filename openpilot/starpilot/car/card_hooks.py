"""This fork's additions to card (selfdrive/car/card.py), kept here so card stays StarPilot's file plus one call per site.

ICBM (Honda Bosch radar on stock ACC), the engage speed / Set Speed Assist reads, the stock-planner latch, the seatbelt
check, the Honda modified-EPS fault text and angle mode, the Honda override shield, the LKAS-only AOL arm, the Honda
linear-angle companion and the Bosch-A radar point statuses. Each function runs at the same point card ran it before.
"""
from openpilot.cereal import messaging


def init_early(card, subscribed_services) -> list[str]:
  """Seatbelt check and the ICBM request, before the SubMaster exists. Returns the SubMaster's ignore list."""
  from openpilot.starpilot.car.seatbelt_check import SeatbeltCheck
  from openpilot.starpilot.car.honda import icbm_caller
  card.seatbelt_check = SeatbeltCheck(card.params)
  card.icbm_requested = icbm_caller.requested(card.params)
  ignored = ['autoSteeringLearning']
  if card.icbm_requested:
    subscribed_services.extend(s for s in icbm_caller.SERVICES if s not in subscribed_services)
    ignored.append('starpilotLongitudinalPlan')  # ICBM's optional cap: no existing alive/valid/freq check may see it
  return ignored


def lkas_arm_only(params, policy) -> bool:
  """A vehicle that arms from LKAS with the master setting off needs the AOL runtime too."""
  from openpilot.starpilot.aol.intent import read_settings, vehicle_settings
  return bool(vehicle_settings(read_settings(params), policy).lkas_arm_only)


def prepare_cp(cp, params):
  """Honda modified-EPS angle mode, before the interface exists (it sets steerControlType)."""
  from openpilot.starpilot.car.honda.honda_meps_angle_mode import prepare
  return prepare(cp, params)


def aol_settings(card, policy, replay):
  from openpilot.starpilot.aol.intent import read_settings, vehicle_settings
  card.aol_vehicle_policy = policy
  return vehicle_settings(read_settings(card.params), policy) if replay else None


def refresh_aol_settings(card):
  from openpilot.starpilot.aol.intent import read_settings, vehicle_settings
  return vehicle_settings(read_settings(card.params), getattr(card, 'aol_vehicle_policy', None))


def init_late(card):
  """Once the interface exists, before VCruiseHelper. ICBM is read once, here: on only for Honda Bosch with radar on
  stock ACC."""
  from opendbc.car.honda.eps_fault_text import FaultTextPublisher
  from opendbc.car.honda.modified_eps import modified_eps
  from openpilot.selfdrive.car.cruise import read_engage_at_set_speed, read_engage_speed_mph, read_set_speed_assist
  from openpilot.starpilot.car.honda import icbm_caller
  from openpilot.starpilot.longitudinal.planner_selection import read_selection
  card.honda_eps_fault_text = FaultTextPublisher() if modified_eps(card.CP) else None  # names the EPS interlock fault
  card.icbm_on = card.icbm_requested and icbm_caller.eligible(card.CP)
  card.engage_at_set_speed = read_engage_at_set_speed(card.params)
  card.set_speed_assist = read_set_speed_assist(card.params)
  card.engage_speed_mph = read_engage_speed_mph(card.params)
  card.stock_planner = not read_selection(card.params).starpilot  # latched for the drive, as plannerd reads it
  card.match_dash_speed = read_match_dash(card)


def read_match_dash(card) -> bool:
  """SET takes the dashboard speed only where the planner also holds it: upstream planner, openpilot-owned set speed."""
  from openpilot.starpilot.longitudinal.dash_speed import read_enabled
  return bool(getattr(card, 'stock_planner', False) and card.CP.openpilotLongitudinalControl and not card.CP.pcmCruise and
              read_enabled(card.params))


def refresh(card):
  from openpilot.selfdrive.car.cruise import read_engage_at_set_speed, read_engage_speed_mph, read_set_speed_assist
  card.engage_at_set_speed = read_engage_at_set_speed(card.params)
  card.set_speed_assist = read_set_speed_assist(card.params)
  card.engage_speed_mph = read_engage_speed_mph(card.params)
  card.match_dash_speed = read_match_dash(card)


def slc_cp(card):
  """Under ICBM, SLC admission sees the same op-long CP copy plannerd uses (never written back)."""
  if not card.icbm_on:
    return card.CP
  from openpilot.starpilot.car.honda.icbm_planner import planner_cp
  return planner_cp(card.CP)


def car_state(card, CS):
  """After CI.update: the EPS fault text and the seatbelt check."""
  eps_fault_text = getattr(card, 'honda_eps_fault_text', None)
  if eps_fault_text is not None:
    eps_fault_text.update(card.CI.CS.eps_cal_status, getattr(card.CI.CS, 'linear_angle', None))
  seatbelt_check = getattr(card, 'seatbelt_check', None)
  if seatbelt_check is not None:
    seatbelt_check.apply(CS)


def cc_long_active(card, CS) -> bool:
  # controlsd's real CP has olc False under ICBM, so its longActive is False; mirror IcbmSubMaster's definition.
  if card.icbm_on:
    return bool(CS.cruiseState.enabled and not CS.brakePressed)
  return bool(card.sm['carControl'].longActive)


def long_state(card, CS, host_enabled):
  """card's host_control_enabled, host_long_active, slc_long_active; ICBM counts as openpilot longitudinal."""
  cc_long = cc_long_active(card, CS)
  olc = card.CP.openpilotLongitudinalControl
  host_control_enabled = bool(((olc and not card.CP.pcmCruise) or card.icbm_on) and host_enabled)
  host_long_active = bool((olc or card.icbm_on) and host_enabled and cc_long)
  slc_long_active = bool(getattr(card, 'slc_control_enabled', card.slc_replay) and (olc or card.icbm_on) and
                         host_enabled and (cc_long or CS.gasPressed))
  return host_control_enabled, host_long_active, slc_long_active


def slc_match_on_engage(card, rule) -> bool:
  """Speed Limit Controller matches the limit on engage: their Tesla rule, or SLC on an op-long car or under ICBM."""
  return bool((rule or getattr(card, 'slc_match_on_engage', False) and (not card.CP.pcmCruise or card.icbm_on)) and
              getattr(card, 'slc_control_enabled', False) and (card.CP.openpilotLongitudinalControl or card.icbm_on))


def engage_speed(card) -> dict:
  from openpilot.selfdrive.car.cruise import engage_initial_speed, engage_keeps_speed
  stock_planner, assist = getattr(card, 'stock_planner', False), getattr(card, 'set_speed_assist', False)
  return {
    'initial_speed': engage_initial_speed(card.initial_cruise_speed, card.experimental_mode, stock_planner,
                                          getattr(card, 'engage_at_set_speed', False), assist,
                                          engage_mph=getattr(card, 'engage_speed_mph', 66)),
    'keep_speed': engage_keeps_speed(card.experimental_mode, stock_planner, assist, getattr(card, 'engage_at_set_speed', False)),
  }


def honda_shield(card, CS, cancel_source_ns, brake_source_ns, now_ns, current_native) -> bool:
  """A Honda override's temporary EPS fault feeds neither the transport tracker nor native loss. A denial that reaches
  card before that fault gets a short grace (honda_override.py) on the transport / lost-grant paths only (native
  rejection stays immediate, test_stock_aol), unless a cancel / brake source is pending."""
  from opendbc.car.honda.stock_aol import qualified as qualified_honda_stock_aol
  from openpilot.starpilot.aol.honda_override import honda_denial_grace, honda_override_shield
  shield = honda_override_shield(card, card.CP, CS, card.aol_card_intent.allowed_latch)
  grace = False
  if card.CP.brand == 'honda' and qualified_honda_stock_aol(card.CP, marked_only=True) and not cancel_source_ns and not brake_source_ns:
    early = current_native(card.sm, card.CP, now_ns=now_ns, axis_session_id=card.aol_axis_session())
    grace = honda_denial_grace(card, card.CP, CS, native_denied=bool(early is not None and early.requestedLateral and not early.lateralAllowed),
                               latched=card.aol_card_intent.allowed_latch, now_ns=now_ns)
  return bool(shield or grace)


def linear_angle_companion(card, cs_send, companion):
  """Honda linear-angle EPS (opendbc honda/meps/linear_angle.py): tells controls carState's angle is rack-linear."""
  linear_angle = getattr(card.CI.CS, 'linear_angle', None)
  if card.CP.brand == 'honda' and linear_angle is not None and linear_angle.enabled:
    companion = messaging.new_message('starpilotCarState', valid=bool(cs_send.valid), logMonoTime=int(cs_send.logMonoTime))
    companion.starpilotCarState.sourceCarStateMonoTime = int(cs_send.logMonoTime)
    companion.starpilotCarState.steeringAngleLinear = bool(linear_angle.latched)
  return companion


def radar_status_companion(card, companion):
  """radard reads the latest starpilotCarState: every one card sends carries the latest radar point statuses."""
  if companion is not None and getattr(card, 'radar_point_status', None) is not None:
    from openpilot.starpilot.car.honda import radar_point_status
    radar_point_status.write(companion.starpilotCarState, *card.radar_point_status)


def radar_status_publish(card, tracks_msg):
  statuses = getattr(getattr(card, 'RI', None), 'point_statuses', None)
  if statuses is not None:
    from openpilot.starpilot.car.honda import radar_point_status
    card.radar_point_status = (int(tracks_msg.logMonoTime), dict(statuses))
    status_msg = messaging.new_message('starpilotCarState', valid=bool(tracks_msg.valid))
    radar_point_status.write(status_msg.starpilotCarState, *card.radar_point_status)
    card.pm.send('starpilotCarState', status_msg)


def update_icbm(card, CS, CC, now_nanos):
  if card.icbm_on:
    from openpilot.starpilot.car.honda.icbm_caller import update
    update(card, CS, CC, now_nanos)
