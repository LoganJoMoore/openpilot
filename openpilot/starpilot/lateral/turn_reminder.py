"""Turn reminder: a signalled turn is asked for again as the car pulls away from a rolling stop.

The model gets a turn desire as one pulse, at the moment it is selected, and only remembers a few seconds of pulses (6.4 s for the large
models). Coming to a full standstill already drops the desire and pulses it again on pulling away; a rolling stop does not. Route 2a
13:42: signal on before a stop sign, slowed to 0.8 mph, and the model forgot the turn 6.6 s later while pulling away and planned straight.

While the same turn desire stays selected, this drops it for one frame once the car speeds up again after rolling below ROLL_SPEED, so
every model runner sees a new rising edge. Never once the wheel has turned BEGUN_ANGLE_DEG toward the turn, so a turn is not asked for
twice, and not on a timer: a signal left on in slow traffic (route 29 7:06) must not keep asking for a turn. It never selects a turn."""
import math

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL

ROLL_SPEED = 2.0           # m/s; slower than this is a rolling stop
SPEED_UP = 0.5             # m/s below the speed at the last pulse, then above the slowest: slowed down and pulling away
MIN_GAP_S = 2.0            # since the last pulse
BEGUN_ANGLE_DEG = 45.0     # steering wheel, toward the turn


class TurnReminder:
  def __init__(self, dt: float = DT_MDL):
    self.gap_n = round(MIN_GAP_S / dt)
    self.desire = log.Desire.none
    self._restart()

  def _restart(self) -> None:
    self.n = 0
    self.start: float | None = None  # speed at the last pulse
    self.slowest = math.inf
    self.begun = False

  def update(self, desire, steering_angle_deg: float, v_ego: float):
    """The desire to give the model this frame. steering_angle_deg: positive is left."""
    if desire not in (log.Desire.turnLeft, log.Desire.turnRight) or desire != self.desire:
      self.desire = desire
      self._restart()
      return desire
    toward = steering_angle_deg if desire == log.Desire.turnLeft else -steering_angle_deg
    self.begun = self.begun or not math.isfinite(toward) or toward > BEGUN_ANGLE_DEG
    self.n += 1
    if self.begun or not math.isfinite(v_ego):
      return desire
    if self.start is None:
      self.start = v_ego
    self.slowest = min(self.slowest, v_ego)
    slowed = self.slowest <= ROLL_SPEED and self.start >= self.slowest + SPEED_UP
    if not slowed or v_ego < self.slowest + SPEED_UP or self.n < self.gap_n:
      return desire
    self._restart()
    return log.Desire.none
