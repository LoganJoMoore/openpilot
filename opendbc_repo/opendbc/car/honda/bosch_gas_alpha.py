"""Learned zero-gas offset for the Bosch gas lookup, persisted to a JSON file (not Params).

Ported from MVL's `gasalpha` (mvl-boston opendbc 0112-op-honda, carcontroller.py; squash 741ecc6bf).

Mapping from MVL's semantics to ours:
  MVL moved CarControllerParams.BOSCH_GAS_LOOKUP_BP[0] to 0 and added `gasalpha` in 0..0.4 to the pedal force, so
  alpha = 0.2 reproduces our BP[0] = -0.2 and the rest of the range is the learned regen. We keep our BP unchanged
  and express the offset relative to it: gas_alpha = 0.0 is today's behaviour exactly, range [-0.2, +0.2]
  (MVL's 0..0.4 shifted by our 0.2 regen allowance). It is added to the force before the gas lookup only.
  MVL's learn window `-0.5 < force - gasalpha < 0.1` is on the force without alpha, around MVL's gas-on threshold
  of 0; here it is shifted by our threshold (BP[0]): `BP[0]-0.5 < force < BP[0]+0.1`. For ACCORD_11G (BP[0] = 0)
  that is MVL's window unchanged.
"""
import json
import math
import os
import tempfile
import threading
import time

ALPHA_MIN = -0.2
ALPHA_MAX = 0.2
SAVE_MIN_INTERVAL_S = 1.0  # MVL 0a12a896c / 9c8eb21ed: at most one write per second, unchanged values skipped, no fsync
DEFAULT_PATH = "/data/honda_bosch_gas_alpha.json"
PATH_ENV = "HONDA_GAS_ALPHA_PATH"


def valid_alpha(v) -> bool:
  return (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and ALPHA_MIN <= v <= ALPHA_MAX)


class GasAlphaStore:
  """Loads at init (never raises, bad data gives 0.0); saves atomically on a background thread."""

  def __init__(self, path=None, clock=time.monotonic):
    self.path = path or os.environ.get(PATH_ENV) or DEFAULT_PATH
    self.clock = clock
    self.last_saved = self.load()
    self.last_save_t = -math.inf
    self.thread = None

  def load(self) -> float:
    try:
      with open(self.path) as f:
        v = json.load(f)["gas_alpha"]
      return float(v) if valid_alpha(v) else 0.0
    except Exception:
      return 0.0

  def _write(self, value: float):
    try:
      directory = os.path.dirname(self.path) or "."
      if not os.path.isdir(directory):
        return
      fd, tmp = tempfile.mkstemp(dir=directory, prefix=".gas_alpha_")
      try:
        with os.fdopen(fd, "w") as f:
          json.dump({"gas_alpha": value}, f)
        os.replace(tmp, self.path)
      except BaseException:
        try:
          os.unlink(tmp)
        except OSError:
          pass
        raise
    except Exception:
      pass

  def maybe_save(self, value: float) -> bool:
    """Start a background write if >= 1 s since the last one and the value differs from the last saved value."""
    if not valid_alpha(value):
      return False
    now = self.clock()
    if now - self.last_save_t < SAVE_MIN_INTERVAL_S or value == self.last_saved:
      return False
    if self.thread is not None and self.thread.is_alive():
      return False
    self.last_save_t = now
    self.last_saved = float(value)
    self.thread = threading.Thread(target=self._write, args=(float(value),), daemon=True)
    self.thread.start()
    return True
