"""What the screen says about the sign models on the graphics chip: being built, or waiting for the test in Park.

The sign processes write a small file in memory, the screen reads it (openpilot/starpilot/ui/sign_check.py).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

PATH = Path('/dev/shm/starpilot-sign-check')
BUILD_S = 16 * 60.  # about this long on the comma
PHASES = {  # how long the screen may show it without hearing more
  'building': 40 * 60.,
  'needed': 1e9,    # built, the test in Park is still to come
  'waiting': 5.,    # in Park, the Jetson is not driving yet
  'testing': 5.,
  'passed': 8.,
  'failed': 8.,
}


def say(phase: str, left_s: float = 0., path: Path | None = None) -> None:
  """An empty phase clears the screen. Never in the way of reading signs."""
  path = path or PATH
  try:
    if not phase:
      path.unlink(missing_ok=True)
      return
    now = time.monotonic()
    temporary = path.with_suffix(f'.{os.getpid()}')
    temporary.write_text(json.dumps({'phase': phase, 'done_at': now + left_s, 'hide_at': now + PHASES[phase]}))
    os.replace(temporary, path)
  except OSError:
    pass


def heard(path: Path | None = None) -> tuple[str, float]:
  """The phase and the seconds left, or ('', 0)."""
  try:
    said = json.loads((path or PATH).read_text())
    phase, done_at, hide_at = said['phase'], float(said['done_at']), float(said['hide_at'])
  except (OSError, ValueError, KeyError, TypeError):
    return '', 0.
  now = time.monotonic()
  if phase not in PHASES or not math.isfinite(done_at) or not now < hide_at:
    return '', 0.
  return phase, max(0., done_at - now)
