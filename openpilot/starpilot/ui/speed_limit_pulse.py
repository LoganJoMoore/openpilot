"""Speed-limit highlights shared by both native layouts: purple for a new limit, blue for a sign that repeats it."""

import math

from openpilot.starpilot.audio.sign_chime import FRESH_NS, SERVICE as SIGN_SERVICE, another_sign
from openpilot.starpilot.ui.raylib import rl

from openpilot.starpilot.ui.onroad_state import ObservationKind, OnroadState, slc_accept_available
from openpilot.starpilot.ui.unified_speed_presentation import displayed_limit_mps
from openpilot.starpilot.speed_limits.acceptance import CONFIRMATION_NS


CONFIRMATION_PULSES = ((0.0, .7), (.9, .7))
CONFIRMATION_CYCLE_SECONDS = 3.2
NEW_LIMIT = (188, 132, 255)
REPEATED = (64, 176, 255)  # the outline of a limit in use is green already
HIGHLIGHT_SECONDS = 3.0  # one pulse a second


def last_sign_read(sm, after_frame: int) -> tuple[int, float]:
  """(when, speed in m/s) of the last speed limit sign the camera read in this drive, or (0, 0.)."""
  try:
    if not sm.seen[SIGN_SERVICE] or int(sm.recv_frame[SIGN_SERVICE]) <= after_frame:
      return 0, 0.
    event = sm[SIGN_SERVICE].vision
    if str(event.status) != 'valid' or not math.isfinite(event.speedMps):
      return 0, 0.
    return int(event.observedMonoTime), float(event.speedMps)
  except (AttributeError, KeyError, TypeError, ValueError):
    return 0, 0.


def school_limit(sm, after_frame: int) -> float:
  """The speed in m/s of the school limit the camera knows, or 0."""
  speed = last_sign_read(sm, after_frame)[1]
  try:
    return speed if sm[SIGN_SERVICE].vision.schoolZone is True else 0.
  except (AttributeError, KeyError, TypeError):
    return 0.


class SpeedLimitPulse:
  def __init__(self):
    self.last_limit = 0.0
    self.start_time = -math.inf
    self.manual_pending = False
    self.display_pulsing = False
    self._started_frame: int | None = None
    self.repeat_time = -math.inf
    self._read = (0, 0.0)       # the last look at a sign
    self._waiting = (0, 0.0)    # a sign not shown yet

  def update(self, state: OnroadState, now: float, *, visible: bool = True) -> None:
    before = self.start_time, self.last_limit
    self._update_limit(state, now, visible=visible)
    self._update_repeat(state, now, visible=visible, changed=(self.start_time, self.last_limit) != before)

  def _update_repeat(self, state: OnroadState, now: float, *, visible: bool, changed: bool) -> None:
    """Blue once for each sign that repeats the limit on the screen, by the chime's own rule for what is one sign."""
    read_ns, speed = state.sign_read_ns, state.sign_read_mps
    if read_ns > self._read[0]:
      if another_sign(read_ns, speed, *self._read):
        self._waiting = (read_ns, speed)
      self._read = (read_ns, speed)
    limit = displayed_limit_mps(state.speed_limit)
    if changed or not visible or limit is None or self.manual_pending:
      self.repeat_time = -math.inf
    if self.manual_pending or 0 <= now - self.start_time < HIGHLIGHT_SECONDS or not 0 <= now * 1e9 - self._waiting[0] <= FRESH_NS:
      self._waiting = (0, 0.0)  # the new limit's own highlight says it, or the sign is behind the car
    if visible and limit is not None and self._waiting[0] and abs(self._waiting[1] - limit) < .1:
      self.repeat_time, self._waiting = now, (0, 0.0)

  def _update_limit(self, state: OnroadState, now: float, *, visible: bool) -> None:
    if state.drive_frame != self._started_frame:
      self.last_limit = 0.0
      self.display_pulsing = False
      self.start_time = -math.inf
      self._started_frame = state.drive_frame
    observation = state.speed_limit
    limit = displayed_limit_mps(observation)
    pending = (observation.pending_speed_limit_mps is not None and
               observation.pending_speed_limit_mps > 0)
    if not visible or limit is None:
      self.start_time = -math.inf
      self.manual_pending = self.display_pulsing = False
      if limit is not None:
        self.last_limit = limit
      return
    if not pending:
      live = observation.kind == ObservationKind.VALID and observation.status != 'display_hold'
      # A limit in use without a question is adopted at once, never pending. Answering a question is no new limit.
      if live and limit != self.last_limit and not (observation.action_enabled and self.manual_pending):
        self.start_time = now
        self.display_pulsing = True
      # Finish the highlight while the same sign remains displayed, including
      # retained stale/absent observations. Freshness does not time this animation.
      elif limit != self.last_limit or not self.display_pulsing:
        self.start_time = -math.inf
        self.display_pulsing = False
      self.manual_pending = False
      self.last_limit = limit
      return
    manual = not observation.automatic_adoption_pending and slc_accept_available(state)
    if not manual:
      # Start the three visible cycles when the UI first sees the new sign.
      # The controller timestamp still governs acceptance, but may predate its
      # first rendered frame or change while this same sign remains on screen.
      if limit != self.last_limit or not self.display_pulsing or not math.isfinite(self.start_time):
        self.start_time = now
    elif observation.pending_since_ns > 0:
      self.start_time = observation.pending_since_ns / 1e9
    elif limit != self.last_limit or manual != self.manual_pending or not math.isfinite(self.start_time):
      self.start_time = now
    self.display_pulsing = not manual
    self.manual_pending = manual
    self.last_limit = limit

  def confirmation_strength(self, now: float) -> float:
    elapsed = now - self.start_time
    if not self.manual_pending or not 0 <= elapsed < CONFIRMATION_NS / 1e9:
      return 0.0
    phase = elapsed % CONFIRMATION_CYCLE_SECONDS
    for start, duration in CONFIRMATION_PULSES:
      if start <= phase < start + duration:
        return math.sin(math.pi * (phase - start) / duration) ** 2
    return 0.0

  def color(self, base: rl.Color, now: float) -> rl.Color:
    if isinstance(base, (tuple, list)):
      base = rl.Color(*base)
    elapsed = now - self.start_time
    highlight = NEW_LIMIT
    if not 0 <= elapsed < HIGHLIGHT_SECONDS:
      elapsed, highlight = now - self.repeat_time, REPEATED
      if not 0 <= elapsed < HIGHLIGHT_SECONDS:
        return base
    if self.manual_pending:
      return base
    fraction = (1 - math.cos(2 * math.pi * elapsed)) / 2
    return rl.Color(*(round(value + (target - value) * fraction)
                      for value, target in zip((base.r, base.g, base.b), highlight, strict=True)), base.a)
