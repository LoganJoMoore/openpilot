"""One chime for each speed limit sign the camera reads, also when the limit stays the same."""

from openpilot.starpilot.saved_source import read_saved

KEY = 'SpeedSignChime'
TOGGLE = (KEY, 'Speed Limit Sign Chime', 'Chimes once for each speed limit sign the camera reads, also when the limit stays the same.')
SERVICE = 'slcVisionObservation'
SPEED_SIGN = 100  # internal sound key, not an AudibleAlert
SAME_SIGN_NS = 4_000_000_000  # one sign is confirmed by several looks in a row
FRESH_NS = 3_000_000_000  # a sign read longer ago is behind the car
WAIT_NS = 2_000_000_000  # for another sound to finish


def enabled(params) -> bool:
  """On unless switched off."""
  raw, readable = read_saved(params, KEY, 8)
  return not (readable and raw == b'0')


def another_sign(read_ns: int, speed: float, last_ns: int, last_speed: float) -> bool:
  """Whether this read is a new sign, not one more look at the last one."""
  return read_ns - last_ns > SAME_SIGN_NS or abs(speed - last_speed) > .1


class SignChime:
  def __init__(self):
    self.enabled = True
    self.read_ns = 0
    self.speed = 0.
    self.due_ns = 0

  def update(self, event, now_ns: int) -> None:
    """A valid event repeats the last sign for as long as it is the known limit; observedMonoTime is when it was read."""
    if str(event.status) != 'valid':
      return
    read_ns, speed = int(event.observedMonoTime), float(event.speedMps)
    if read_ns <= self.read_ns or not 0 <= now_ns - read_ns <= FRESH_NS:
      return
    if self.enabled and another_sign(read_ns, speed, self.read_ns, self.speed):
      self.due_ns = now_ns
    self.read_ns, self.speed = read_ns, speed

  def take(self, now_ns: int, *, quiet: bool) -> bool:
    """True once for each sign, as soon as nothing else is playing."""
    if not self.due_ns or not self.enabled:
      self.due_ns = 0
      return False
    if now_ns - self.due_ns > WAIT_NS:
      self.due_ns = 0
      return False
    if quiet:
      self.due_ns = 0
    return quiet
