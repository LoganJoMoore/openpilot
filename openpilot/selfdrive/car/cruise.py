import math
from time import monotonic_ns
from dataclasses import dataclass
import numpy as np

from opendbc.car.structs import car
from openpilot.common.constants import CV
from openpilot.starpilot.longitudinal.cruise_intervals import CruiseIntervals


# WARNING: this value was determined based on the model's training distribution,
#          model predictions above this speed can be unpredictable
# V_CRUISE's are in kph
V_CRUISE_MIN = 8
V_CRUISE_MAX = 145
V_CRUISE_UNSET = 255
ICBM_SETTLE_FRAMES = 100  # 1.0 s at DT_CTRL
# ICBM (old pr10 branch): on stock ACC, a gas release above the set speed adopts vEgo as the ceiling.
GAS_RELEASE_SET_MARGIN_KPH = 1.0 * CV.MPH_TO_KPH
V_CRUISE_INITIAL = 40
LOW_SPEED_CRUISE_ON_SET = "LowSpeedCruiseOnSet"
IMPERIAL_INCREMENT = round(CV.MPH_TO_KPH, 1)  # round here to avoid rounding errors incrementing set speed

ButtonEvent = car.CarState.ButtonEvent
ButtonType = car.CarState.ButtonEvent.Type
CRUISE_LONG_PRESS = 50
CRUISE_NEAREST_FUNC = {
  ButtonType.accelCruise: math.ceil,
  ButtonType.decelCruise: math.floor,
}
CRUISE_INTERVAL_SIGN = {
  ButtonType.accelCruise: +1,
  ButtonType.decelCruise: -1,
}


@dataclass(frozen=True)
class SlcPendingConfirmation:
  session_id: str
  decision_id: int
  presentation_id: int


@dataclass(frozen=True)
class SlcConsumedButton:
  pending: SlcPendingConfirmation
  button: str


SlcWheelContext = tuple[str, int]


def validated_initial_cruise_speed(value: object) -> int:
  if type(value) is int and V_CRUISE_INITIAL <= value <= V_CRUISE_MAX:
    return value
  return V_CRUISE_INITIAL


# Owner's call (2026-12-11): with the stock planner in Experimental Mode a fresh engage keeps the current speed, as in
# Chill. ENGAGE_AT_SET_SPEED_KEY (off by default) makes it set the engage speed slider instead (30-66 mph, Peter's #225),
# or the current speed if faster. It replaces the old always-66 mph toggle (ExperimentalEngage66Mph, retired).
E2E_ENGAGE_SPEED_KPH = int(round(66 * CV.MPH_TO_KPH))
ENGAGE_AT_SET_SPEED_KEY = "ExperimentalEngageAtSetSpeed"


def read_engage_at_set_speed(params) -> bool:
  """The setting, off when unset, unreadable or unknown to the params library."""
  try:
    return params.get(ENGAGE_AT_SET_SPEED_KEY, return_default=True) is True
  except Exception:
    return False


# Set Speed Assist (default off) makes the set speed a target the car pulls toward in Experimental Mode. With it on, an
# engage keeps the current speed (SET) unless Engage at set speed is on, which takes priority (owner, 2026-12-13).
# The string matches set_speed_assist.controller.PARAM; importing that module here would pull modeld into card.
SET_SPEED_ASSIST_KEY = "SetSpeedAssist"


def read_set_speed_assist(params) -> bool:
  """The setting, off when unset, unreadable or unknown to the params library."""
  try:
    return params.get(SET_SPEED_ASSIST_KEY, return_default=True) is True
  except Exception:
    return False


ENGAGE_SPEED_KEY = "ExperimentalEngageSpeedMph"
ENGAGE_SPEED_MIN_MPH = 30
ENGAGE_SPEED_MAX_MPH = 66
ENGAGE_SPEED_DEFAULT_MPH = 66


def read_engage_speed_mph(params) -> int:
  """The saved engage speed, or 66 when unset, unreadable, out of range, not an int, or unknown to an older params library."""
  try:
    value = params.get(ENGAGE_SPEED_KEY, return_default=True)
  except Exception:
    return ENGAGE_SPEED_DEFAULT_MPH
  if type(value) is int and ENGAGE_SPEED_MIN_MPH <= value <= ENGAGE_SPEED_MAX_MPH:
    return value
  return ENGAGE_SPEED_DEFAULT_MPH


def engage_initial_speed(saved: object, experimental_mode: bool, stock_planner: bool, at_set_speed: bool = False,
                         set_speed_assist: bool = False, engage_mph: int = ENGAGE_SPEED_DEFAULT_MPH) -> object:
  if at_set_speed and experimental_mode and stock_planner:
    return int(round(engage_mph * CV.MPH_TO_KPH))
  return saved


# Peter's call (2026-10-22): with the stock planner in Chill, a fresh engage keeps the current speed even
# below the 25 mph initial speed, so lifting off after SET does not brake back up to 25 mph. Below
# V_CRUISE_MIN (about 5 mph) the saved initial speed still applies.
# Experimental follows the same rule unless Engage at set speed is on (also with Set Speed Assist on).
def engage_keeps_speed(experimental_mode: bool, stock_planner: bool, set_speed_assist: bool = False,
                       at_set_speed: bool = False) -> bool:
  return stock_planner and (not experimental_mode or not at_set_speed)


def min_set_speed_kph(icbm: bool, is_metric: bool) -> float:
  """Lowest ceiling: V_CRUISE_MIN, or under ICBM the Honda dash floor (25 mph on the 1.6 kph grid, 40 kph) that icbm.py targets."""
  if not icbm:
    return V_CRUISE_MIN
  from openpilot.selfdrive.car.icbm import HONDA_MINIMUM_SET_SPEED_KPH, HONDA_MINIMUM_SET_SPEED_MPH  # icbm.py imports this module
  return float(HONDA_MINIMUM_SET_SPEED_KPH if is_metric else HONDA_MINIMUM_SET_SPEED_MPH * IMPERIAL_INCREMENT)


def slc_target_kph(target_mps: float, is_metric: bool, floor_kph: float = V_CRUISE_MIN) -> float:
  target = round(target_mps * CV.MS_TO_KPH) if is_metric else round(target_mps * CV.MS_TO_MPH) * CV.MPH_TO_KPH
  return float(np.clip(round(target, 1), floor_kph, V_CRUISE_MAX))


class VCruiseHelper:
  def __init__(self, CP, icbm: bool = False):
    self.CP = CP
    self.icbm = bool(icbm)
    self.is_metric = False  # last unit seen, for floor_kph
    self.gas_pressed_prev = False
    from opendbc.car.hyundai.software_cruise import selected as hyundai_software_selected
    self.hyundai_software_cruise = hyundai_software_selected(CP)
    # Tesla Model 3/Y with Comma can set speed on Tesla dashboard on: the comma owns SET and the car's is scrolled to
    # match. Card keeps this current from the saved switch (speed_limits/tesla_set_speed_card.py).
    self.tesla_set_speed = False
    self.tesla_pedal_hold = False  # After an accelerator override: Hold the speed you reached, applied by card there
    self.slc_pcm = False  # live Speed Limit Controller writes SET on that Tesla
    self.intervals = CruiseIntervals()
    self.low_speed_on_set = False
    self.match_dash = False  # Match Dashboard Speed: SET takes the dashboard's number; card keeps it current
    self.v_cruise_kph = V_CRUISE_UNSET
    self.v_cruise_cluster_kph = V_CRUISE_UNSET
    self.v_cruise_kph_last = 0
    self.pending_resume_ns = 0
    self.icbm_settle_frames, self.icbm_settle_pre_kph, self.icbm_settle_adopt = 0, None, False
    self.button_timers = {ButtonType.decelCruise: 0, ButtonType.accelCruise: 0}
    self.button_change_states = {btn: {"standstill": False, "enabled": False} for btn in self.button_timers}
    self.pcm_slc_sample: tuple[float, int] | None = None
    self.pcm_slc_button = ButtonType.unknown
    self.slc_cruise_change: tuple[float, float, str, bool] | None = None
    self.slc_consumed_button: SlcConsumedButton | None = None
    self.slc_suppressed_buttons: set[ButtonType] = set()
    self.slc_released_suppressed = False
    self.slc_wheel_press: SlcWheelContext | None = None
    self.slc_wheel_tap: SlcWheelContext | None = None
    self.slc_stop_kph: float | None = None  # SLC's limit plus offset; a step never skips over it

  def current_speed_kph(self, CS, is_metric: bool) -> float:
    """The speed SET takes: vEgo, or with match_dash the whole number the dashboard shows when it is plausible."""
    if self.match_dash:
      dash, wheel = float(CS.vEgoCluster), float(CS.vEgo)
      if math.isfinite(dash) and math.isfinite(wheel) and wheel > 0. and 0.9 <= dash / wheel <= 1.1:
        return float(round(dash * CV.MS_TO_KPH)) if is_metric else round(round(dash * CV.MS_TO_MPH) * CV.MPH_TO_KPH, 1)
    return CS.vEgo * CV.MS_TO_KPH

  def _fresh_set_kph(self, CS, is_metric: bool, floor: float):
    speed = float(np.clip(self.current_speed_kph(CS, is_metric), floor, V_CRUISE_MAX))
    return round(speed, 1) if self.match_dash else int(round(speed))

  @property
  def floor_kph(self) -> float:
    return min_set_speed_kph(self.icbm, self.is_metric)

  @property
  def icbm_settling(self) -> bool:
    """True for the first frames after an ICBM-car engage: the dash may still show the pre-SET speed, so ICBM must not press."""
    return self.icbm_settle_frames > 0

  @property
  def v_cruise_initialized(self):
    return self.v_cruise_kph != V_CRUISE_UNSET

  def update_v_cruise(self, CS, enabled, is_metric, slc_pending: SlcPendingConfirmation | None = None, *,
                      slc_enabled: bool = False, wheel_context: SlcWheelContext | None = None):
    self.is_metric = is_metric
    from opendbc.car.subaru.software_cruise import selected as subaru_software_selected
    stock_software = subaru_software_selected(self.CP) or self.hyundai_software_cruise or self.tesla_set_speed
    software_cruise = not self.CP.pcmCruise or stock_software or self.icbm
    self.slc_pcm = bool(slc_enabled and (self.tesla_set_speed or (self.CP.pcmCruise and self.icbm)))
    self.slc_cruise_change = None
    self.slc_consumed_button = None
    self.slc_released_suppressed = False
    self.slc_wheel_tap = None
    self.v_cruise_kph_last = self.v_cruise_kph
    now_ns = monotonic_ns()
    if not CS.cruiseState.available or now_ns - self.pending_resume_ns > 500_000_000:
      self.pending_resume_ns = 0
    if not self.CP.pcmCruise or self.icbm:
      for button in CS.buttonEvents:
        self.pending_resume_ns = 0
        resume_edge = not button.pressed or self.CP.brand == 'gm' and CS.buttonEnable
        if (not enabled and CS.cruiseState.available and resume_edge and
            button.type in (ButtonType.accelCruise, ButtonType.resumeCruise) and self.v_cruise_initialized):
          self.pending_resume_ns = now_ns

    if software_cruise or slc_enabled and self.CP.openpilotLongitudinalControl or self.slc_suppressed_buttons:
      self._update_slc_button_latches(CS, enabled, slc_pending)

    if (not slc_enabled or not enabled or self.CP.pcmCruise or slc_pending is not None or
        not CS.cruiseState.available or ButtonType.accelCruise in self.slc_suppressed_buttons):
      wheel_context = None
    if wheel_context != self.slc_wheel_press:
      self.slc_wheel_press = None
    if wheel_context is not None and self.button_timers[ButtonType.accelCruise] == 0:
      pressed = {b.type.raw for b in CS.buttonEvents if b.pressed}
      if ButtonType.accelCruise in pressed and ButtonType.resumeCruise not in pressed:
        self.slc_wheel_press = wheel_context

    if CS.cruiseState.available:
      if software_cruise:
        if ((stock_software or self.icbm) and (not enabled or not self.v_cruise_initialized) and
            not (self.icbm and not enabled and self.v_cruise_initialized)):
          stock_kph = CS.cruiseState.speed * CV.MS_TO_KPH
          self.v_cruise_kph = stock_kph if 0 < stock_kph < V_CRUISE_UNSET else V_CRUISE_UNSET
        self._update_v_cruise_non_pcm(CS, enabled, is_metric)
        if self.icbm:
          self._icbm_settle(CS, enabled)
          self._update_v_cruise_gas_release(CS, enabled, is_metric)
        self.v_cruise_cluster_kph = self.v_cruise_kph
        self.update_button_timers(CS, enabled)
      else:
        self.v_cruise_kph = CS.cruiseState.speed * CV.MS_TO_KPH
        self.v_cruise_cluster_kph = CS.cruiseState.speedCluster * CV.MS_TO_KPH
        self._update_toyota_pcm_slc_change(CS, enabled, now_ns)
        if CS.cruiseState.speed == 0:
          self.v_cruise_kph = V_CRUISE_UNSET
          self.v_cruise_cluster_kph = V_CRUISE_UNSET
        elif CS.cruiseState.speed == -1:
          self.v_cruise_kph = -1
          self.v_cruise_cluster_kph = -1
    else:
      self.v_cruise_kph = V_CRUISE_UNSET
      self.v_cruise_cluster_kph = V_CRUISE_UNSET
      self.pcm_slc_sample = None
      self.pcm_slc_button = ButtonType.unknown
      if software_cruise:
        self.update_button_timers(CS, enabled)
    if self.button_timers[ButtonType.accelCruise] == 0:
      self.slc_wheel_press = None
    self.gas_pressed_prev = bool(CS.gasPressed)

  def _update_toyota_pcm_slc_change(self, CS, enabled: bool, now_ns: int) -> None:
    """Observe a physical PCM speed change without writing stock selected speed."""
    previous = self.pcm_slc_sample
    button = self.pcm_slc_button
    self.pcm_slc_sample = None
    self.pcm_slc_button = ButtonType.unknown
    if (self.CP.brand != 'toyota' or not self.CP.openpilotLongitudinalControl or
        not enabled or not CS.canValid or CS.canTimeout or not CS.cruiseState.enabled or
        CS.standstill or CS.cruiseState.standstill or
        not math.isfinite(self.v_cruise_kph) or not V_CRUISE_MIN <= self.v_cruise_kph <= V_CRUISE_MAX):
      return
    continuous = previous is not None and 0 < now_ns - previous[1] <= 150_000_000
    if not continuous:
      button = ButtonType.unknown
    # A held stalk can generate multiple PCM steps. On release, the previous
    # held direction remains eligible for this frame only; no guessed time window.
    held = button
    for edge in CS.buttonEvents:
      if edge.type in (ButtonType.accelCruise, ButtonType.decelCruise):
        if edge.pressed:
          button = held = edge.type
        elif edge.type == held:
          held = ButtonType.unknown
    if continuous:
      delta = self.v_cruise_kph - previous[0]
      if (not self.slc_suppressed_buttons and not self.slc_released_suppressed and
          ((button == ButtonType.accelCruise and delta > 0.) or
           (button == ButtonType.decelCruise and delta < 0.))):
        self.slc_cruise_change = (previous[0] / 3.6, self.v_cruise_kph / 3.6,
                                  'accel' if delta > 0. else 'decel', False)
    self.pcm_slc_button = held
    self.pcm_slc_sample = (float(self.v_cruise_kph), now_ns)

  def _update_slc_button_latches(self, CS, enabled, slc_pending: SlcPendingConfirmation | None) -> None:
    for b in CS.buttonEvents:
      button = b.type.raw
      if button not in self.button_timers:
        continue
      if not b.pressed and button in self.slc_suppressed_buttons:
        self.slc_suppressed_buttons.remove(button)
        self.slc_released_suppressed = True
        self.button_timers[button] = 0
      elif (b.pressed and enabled and CS.cruiseState.available and slc_pending is not None and
            not (self.CP.pcmCruise and button == ButtonType.accelCruise and
                 (CS.standstill or CS.cruiseState.standstill or not CS.cruiseState.enabled)) and
            button not in self.slc_suppressed_buttons):
        self.slc_suppressed_buttons.add(button)
        self.slc_consumed_button = SlcConsumedButton(slc_pending, 'accel' if button == ButtonType.accelCruise else 'decel')

  def _update_v_cruise_gas_release(self, CS, enabled, is_metric):
    if not (self.gas_pressed_prev and not CS.gasPressed and enabled and self.v_cruise_initialized):
      return
    v_ego_kph = CS.vEgo * CV.MS_TO_KPH
    if v_ego_kph <= self.v_cruise_kph + GAS_RELEASE_SET_MARGIN_KPH:
      return
    if is_metric:
      v_cruise_kph = float(round(v_ego_kph))
    else:
      v_cruise_kph = round(round(v_ego_kph * CV.KPH_TO_MPH) * CV.MPH_TO_KPH, 1)  # exact mph, as SLC stores it
    self.v_cruise_kph = float(np.clip(v_cruise_kph, self.floor_kph, V_CRUISE_MAX))

  def _update_v_cruise_non_pcm(self, CS, enabled, is_metric):
    # handle button presses. TODO: this should be in state_control, but a decelCruise press
    # would have the effect of both enabling and changing speed is checked after the state transition
    if not enabled:
      return
    if self.slc_released_suppressed:
      return

    long_press = False
    button_type = None

    for b in CS.buttonEvents:
      if b.type.raw in self.button_timers and not b.pressed:
        if self.button_timers[b.type.raw] > CRUISE_LONG_PRESS:
          return  # end long press
        button_type = b.type.raw
        break
    else:
      for k, timer in self.button_timers.items():
        if timer and timer % CRUISE_LONG_PRESS == 0:
          button_type = k
          long_press = True
          break

    if button_type is None:
      return

    if button_type in self.slc_suppressed_buttons:
      return

    # Don't adjust speed when pressing resume to exit standstill
    cruise_standstill = self.button_change_states[button_type]["standstill"] or CS.cruiseState.standstill
    if button_type == ButtonType.accelCruise and cruise_standstill:
      return

    # Don't adjust speed if we've enabled since the button was depressed (some ports enable on rising edge)
    if not self.button_change_states[button_type]["enabled"]:
      return

    changed = self.adjust_v_cruise(button_type, CS, is_metric, long_press=long_press)
    if changed and button_type == ButtonType.accelCruise and not long_press and self.button_timers[button_type] > 0:
      self.slc_wheel_tap = self.slc_wheel_press

  def adjust_v_cruise(self, button_type, CS, is_metric: bool, *, long_press: bool = False) -> bool:
    """Apply the normal software cruise step without synthesizing button events."""
    self.is_metric = is_metric
    from opendbc.car.subaru.software_cruise import selected as subaru_software_selected
    stock_software = subaru_software_selected(self.CP) or self.hyundai_software_cruise or self.tesla_set_speed
    if ((self.CP.pcmCruise and not stock_software and not self.icbm) or button_type not in (ButtonType.accelCruise, ButtonType.decelCruise) or
        not 0 < self.v_cruise_kph < V_CRUISE_UNSET or
        (button_type == ButtonType.accelCruise and CS.cruiseState.standstill)):
      return False
    v_cruise_delta = 1. if is_metric else IMPERIAL_INCREMENT
    previous_kph = self.v_cruise_kph
    if self.icbm and not is_metric:
      # Old pr10 cruise.py:197-201: an exact mph value (gas-release adoption, SLC) first snaps onto the 1.6 kph grid so a step is a full unit.
      speed_mph = round(self.v_cruise_kph * CV.KPH_TO_MPH)
      if abs(self.v_cruise_kph - speed_mph * CV.MPH_TO_KPH) <= 0.06:
        self.v_cruise_kph = round(speed_mph * v_cruise_delta, 1)
    interval = self.intervals.held if long_press else self.intervals.short
    v_cruise_delta = v_cruise_delta * interval
    display_speed = round(self.v_cruise_kph if is_metric else self.v_cruise_kph * CV.KPH_TO_MPH)
    if interval % 5 == 0 and display_speed % interval != 0:
      # partial interval
      self.v_cruise_kph = CRUISE_NEAREST_FUNC[button_type](display_speed / interval) * interval * (1. if is_metric else CV.MPH_TO_KPH)
    else:
      self.v_cruise_kph += v_cruise_delta * CRUISE_INTERVAL_SIGN[button_type]
    stop = self.slc_stop_kph
    if stop is not None and min(previous_kph, self.v_cruise_kph) < stop < max(previous_kph, self.v_cruise_kph):
      self.v_cruise_kph = stop

    # If set is pressed while overriding, clip cruise speed to minimum of vEgo
    if CS.gasPressed and button_type in (ButtonType.decelCruise, ButtonType.setCruise):
      self.v_cruise_kph = max(self.v_cruise_kph, self.current_speed_kph(CS, is_metric))

    self.v_cruise_kph = np.clip(round(self.v_cruise_kph, 1), self.floor_kph, V_CRUISE_MAX)
    self.v_cruise_cluster_kph = self.v_cruise_kph
    if 0 < previous_kph < V_CRUISE_UNSET and self.v_cruise_kph != previous_kph:
      button = "accel" if button_type == ButtonType.accelCruise else "decel"
      self.slc_cruise_change = (float(previous_kph / 3.6), float(self.v_cruise_kph / 3.6), button, long_press)

    self.v_cruise_cluster_kph = self.v_cruise_kph
    return self.v_cruise_kph != previous_kph

  def update_button_timers(self, CS, enabled):
    # increment timer for buttons still pressed
    for k in self.button_timers:
      if self.button_timers[k] > 0:
        self.button_timers[k] += 1

    for b in CS.buttonEvents:
      if b.type.raw in self.button_timers:
        # Start/end timer and store current state on change of button pressed
        self.button_timers[b.type.raw] = 1 if b.pressed else 0
        self.button_change_states[b.type.raw] = {"standstill": CS.cruiseState.standstill, "enabled": enabled}

  def _icbm_engage(self, CS, resume) -> None:
    """Old pr10 cruise.py:245-256: RES restores the remembered driver ceiling, SET/- adopts the dash set speed.
    The ceiling is held while disengaged, so ICBM's walk-down of the dash never lowers it."""
    age = monotonic_ns() - self.pending_resume_ns
    resume = bool(resume) or (0 < self.pending_resume_ns and 0 <= age <= 500_000_000) or any(
      b.type in (ButtonType.accelCruise, ButtonType.resumeCruise) for b in CS.buttonEvents)
    self.pending_resume_ns = 0
    restored = bool(resume and self.v_cruise_initialized and self.v_cruise_kph_last > 0)
    if restored:
      self.v_cruise_kph = max(self.v_cruise_kph_last, self.floor_kph)
    elif (stock_kph := self._icbm_dash_kph(CS)) is not None:
      self.v_cruise_kph = max(stock_kph, self.floor_kph)
    self.v_cruise_cluster_kph = self.v_cruise_kph
    # Honda reports cruiseState.enabled before speedCluster shows the new SET value: keep re-reading the dash for a short window.
    self.icbm_settle_frames = ICBM_SETTLE_FRAMES
    self.icbm_settle_adopt = not restored
    self.icbm_settle_pre_kph = self._icbm_dash_kph(CS)

  @staticmethod
  def _icbm_dash_kph(CS):
    kph = (CS.cruiseState.speedCluster or CS.cruiseState.speed) * CV.MS_TO_KPH
    return kph if 0 < kph < V_CRUISE_UNSET else None

  def _icbm_settle(self, CS, enabled) -> None:
    """Until the dash differs from its pre-engage value (or ICBM_SETTLE_FRAMES pass), a SET engage keeps adopting the dash."""
    if not self.icbm_settle_frames:
      return
    self.icbm_settle_frames -= 1
    if not enabled:
      self.icbm_settle_frames = 0
      return
    dash = self._icbm_dash_kph(CS)
    if dash is None:
      return
    if self.icbm_settle_adopt:
      self.v_cruise_kph = self.v_cruise_cluster_kph = max(dash, self.floor_kph)
    if self.icbm_settle_pre_kph is None or abs(dash - self.icbm_settle_pre_kph) > 0.5:
      self.icbm_settle_frames = 0

  def apply_slc_target(self, target_mps: float, is_metric: bool) -> None:
    """Set the software cruise ceiling for engagement or a qualified driver request."""
    # Match ordinary button precision so stepping away and back restores this target.
    self.v_cruise_kph = slc_target_kph(target_mps, is_metric, self.floor_kph)
    self.v_cruise_cluster_kph = self.v_cruise_kph

  def initialize_v_cruise(self, CS, experimental_mode: bool, *, resume: bool | None = None,
                          initial_speed: object = V_CRUISE_INITIAL, keep_speed: bool = False,
                          slc_target_mps: float | None = None, is_metric: bool = False) -> bool:
    """Return whether engagement used the supplied SLC target."""
    if (not (self.CP.openpilotLongitudinalControl or self.icbm) or slc_target_mps is None or type(slc_target_mps) not in (int, float) or
        not math.isfinite(slc_target_mps) or not V_CRUISE_MIN / 3.6 - 1e-5 <= slc_target_mps <= V_CRUISE_MAX / 3.6 + 1e-5):
      slc_target_mps = None
    # Native cruise owns PCM SET, including when SLC supplies a planner cap. On a Tesla where SLC writes SET (slc_pcm),
    # engaging starts SET at the current limit.
    if self.CP.pcmCruise and (not self.slc_pcm or slc_target_mps is None):
      if self.icbm:
        self._icbm_engage(CS, resume)
      return False
    # A car-owned acknowledgment can outlive the physical button event.
    if resume is None:
      age = monotonic_ns() - self.pending_resume_ns
      resume = (0 < self.pending_resume_ns and 0 <= age <= 500_000_000) or any(
        b.type in (ButtonType.accelCruise, ButtonType.resumeCruise) for b in CS.buttonEvents)
    self.pending_resume_ns = 0
    if resume and self.v_cruise_initialized and not (self.slc_pcm and slc_target_mps is not None):
      self.v_cruise_kph = self.v_cruise_kph_last
      self.v_cruise_cluster_kph = self.v_cruise_kph
      return False
    elif slc_target_mps is not None:
      self.apply_slc_target(slc_target_mps, is_metric)
      return True
    elif keep_speed and CS.vEgo * CV.MS_TO_KPH >= V_CRUISE_MIN:
      self.v_cruise_kph = self._fresh_set_kph(CS, is_metric, V_CRUISE_MIN)
    else:
      floor = validated_initial_cruise_speed(initial_speed)
      if self.low_speed_on_set and math.isfinite(self.CP.minEnableSpeed):
        floor = max(V_CRUISE_MIN, math.ceil(self.CP.minEnableSpeed * CV.MS_TO_KPH))
      self.v_cruise_kph = self._fresh_set_kph(CS, is_metric, floor)

    self.v_cruise_cluster_kph = self.v_cruise_kph
    return False
