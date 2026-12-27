"""When the sign models may use the comma's graphics chip.

The chip is only free while the Jetson runs the driving model, and even then it prepares every camera frame for the Jetson
and runs driver monitoring at the start of the frame. So a piece of sign work starts only in the quiet part of a frame,
and everything goes back to the processor the moment the Jetson is not driving.

Before it is ever used on the road, ParkedTest compares the driving models' timing with and without sign work, in Park.
"""
from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
import time

FRAME_S = .05
FRESH_S = .12           # two frames without a word from the driving model: assume the worst
BUSY_AFTER_START_S = .021  # frame preparation (~3 ms) and driver monitoring (~15 ms)
MARGIN_S = .005         # a piece may take this long before the next frame needs the chip; on the comma 95% take under 4 ms
MAX_LOOK_WAIT_S = .7    # a look takes about .45 s in the quiet parts; after this the processor does the rest
WATCH_FRAMES = 200
MAX_SLOWER_S = .003     # the driving model
MAX_MONITOR_S = .035    # driver monitoring, slowest 1%: it only has to be done well before the next frame
MAX_DROP_PERC = 1.
MAX_WAITING_S = 180.    # the screen stops asking to stay in Park when the Jetson does not come


class DriveTiming:
  """What the messages say about the driving models."""

  def __init__(self):
    self.big = False
    self.stamp_s = 0.
    self.model_s = 0.
    self.drop = 0.
    self.new_model = False
    self.monitor_s: float | None = None
    self.monitor_stamp = 0

  def update(self, sm) -> None:
    self.new_model, self.monitor_s = False, None
    stamp = sm.logMonoTime['drivingModelData'] / 1e9
    if sm.seen['drivingModelData'] and sm.valid['drivingModelData'] and stamp > self.stamp_s:
      data = sm['drivingModelData']
      self.big, self.stamp_s = bool(data.big), stamp
      self.model_s, self.drop = float(data.modelExecutionTime), float(data.frameDropPerc)
      self.new_model = True
    monitor_stamp = sm.logMonoTime['driverStateV2']
    if sm.seen['driverStateV2'] and monitor_stamp != self.monitor_stamp:
      self.monitor_stamp = monitor_stamp
      self.monitor_s = float(sm['driverStateV2'].modelExecutionTime)

  def jetson_drives(self, now: float) -> bool:
    return self.big and 0 <= now - self.stamp_s < FRESH_S and 0 < self.model_s < FRAME_S

  def quiet_in(self, now: float) -> float:
    """Seconds until a piece may start; 0 when it may start now. The answer was sent model_s after the frame's start."""
    since_start = (now - self.stamp_s + self.model_s) % FRAME_S
    if since_start < BUSY_AFTER_START_S:
      return BUSY_AFTER_START_S - since_start
    if since_start > FRAME_S - MARGIN_S:
      return FRAME_S - since_start + BUSY_AFTER_START_S
    return 0.


def _slowest(values, share: float) -> float:
  """Only this share of the values is higher."""
  ordered = sorted(values)
  return ordered[min(len(ordered) - 1, int((1 - share) * len(ordered)))]


class ParkedTest:
  """Four 20 s turns in Park: without, with, without, with sign work on the chip. add() returns the result once."""
  TURN_S = 20.
  SETTLE_S = 2.

  def __init__(self):
    self.restart()

  def restart(self) -> None:
    self.turn, self.began = -1, 0.
    self.model, self.monitor, self.drops = ([], []), ([], []), [0., 0.]
    self.looks = 0

  @property
  def working(self) -> bool:
    return self.turn in (1, 3)

  def left_s(self, now: float) -> float:
    return 4 * self.TURN_S if self.turn < 0 else (4 - self.turn) * self.TURN_S - (now - self.began)

  def add(self, timing: DriveTiming, now: float) -> dict | None:
    if self.turn < 0:
      self.turn, self.began = 0, now
    side = int(self.working)
    if now - self.began >= self.SETTLE_S:
      if timing.new_model:
        self.model[side].append(timing.model_s)
        self.drops[side] = max(self.drops[side], timing.drop)
      if timing.monitor_s is not None:
        self.monitor[side].append(timing.monitor_s)
    if now - self.began < self.TURN_S:
      return None
    self.turn, self.began = self.turn + 1, now
    if self.turn < 4:
      return None
    enough = all(len(v) >= 200 for v in (*self.model, *self.monitor)) and self.looks >= 20
    result = {'enough': enough, 'looks': self.looks, 'drop_perc': [round(d, 2) for d in self.drops]}
    ok = enough and self.drops[1] <= max(MAX_DROP_PERC, self.drops[0])
    for name, (without, using) in (('driving', self.model), ('monitoring', self.monitor)):
      if not (without and using):
        continue
      rows = [[round(1e3 * f(v), 2) for v in (without, using)] for f in
              (lambda v: sorted(v)[len(v) // 2], lambda v: _slowest(v, .05), lambda v: _slowest(v, .01))]
      result[name + '_ms'] = {'middle': rows[0], 'slowest_5pct': rows[1], 'slowest_1pct': rows[2]}
      ok &= rows[0][1] - rows[0][0] <= 1e3 * MAX_SLOWER_S
      if name == 'driving':
        ok &= rows[1][1] - rows[1][0] <= 1e3 * MAX_SLOWER_S
      else:
        # A few answers come later when a piece of sign work is in the way; none may come near the next frame.
        ok &= rows[2][1] <= 1e3 * MAX_MONITOR_S
    result['ok'] = bool(ok)
    if ok:
      result['usual_model_s'] = sorted(self.model[0])[len(self.model[0]) // 2]
    return result


def passed_test(path: Path, key: str) -> dict | None:
  try:
    state = json.loads(path.read_text())
    if state['key'] == key and state['ok'] is True and math.isfinite(state['usual_model_s']):
      return state
  except (OSError, ValueError, KeyError, TypeError):
    pass
  return None


class Gate:
  """Decides for each look, and for each piece of it. `state` is what earlier parked tests on this comma said."""

  def __init__(self, sm, state_path: Path, key: str, event=lambda *a, **k: None, clock=time.monotonic, sleep=time.sleep,
               say=lambda *a: None):
    self.sm, self.path, self.key, self.event, self.clock, self.sleep = sm, state_path, key, event, clock, sleep
    self.timing = DriveTiming()
    self.test = ParkedTest()
    self.recent: deque[float] = deque(maxlen=WATCH_FRAMES)
    self.off_reason = ''
    self.tried_this_drive = False
    self.look_began = 0.
    self.passed = passed_test(state_path, key)
    self.say = say  # to the screen
    self.said = ('', 0.)
    self.waiting_since: float | None = None

  def _save(self, state: dict) -> None:
    temporary = self.path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state | {'key': self.key}))
    os.replace(temporary, self.path)

  def _tell(self, phase: str, now: float, left_s: float = 0.) -> None:
    if phase != self.said[0] or (phase in ('waiting', 'testing') and now - self.said[1] >= 1.):
      self.said = (phase, now)
      self.say(phase, left_s)

  def stop(self, reason: str) -> None:
    """Off for the rest of the drive, and a new parked test before it is used again."""
    if self.off_reason:
      return
    if self.test.turn >= 0 and self.passed is None and not self.tried_this_drive:
      self._tell('failed', self.clock())
    self.off_reason, self.passed = reason, None
    self.event('vision.gpu_off', reason=reason)
    try:
      self._save({'ok': False, 'reason': reason})
    except OSError:
      pass

  def _parked(self) -> bool:
    if not self.sm.seen['carState'] or not self.sm.valid['carState']:
      return False
    car = self.sm['carState']
    return str(car.gearShifter) == 'park' and abs(car.vEgo) < .1

  def update(self) -> None:
    """Every camera frame, and before every piece. Reads whatever messages have come in."""
    self.sm.update(0)
    now = self.clock()
    self.timing.update(self.sm)
    if self.off_reason:
      return
    if self.passed is not None:
      if self.timing.new_model:
        # only the Jetson's frames say anything here; the comma's own model takes longer anyway
        self.recent.append(self.timing.model_s) if self.timing.big else self.recent.clear()
        if len(self.recent) == WATCH_FRAMES and sorted(self.recent)[WATCH_FRAMES // 2] > self.passed['usual_model_s'] + 2 * MAX_SLOWER_S:
          self.stop('driving model slower than in the parked test')
      return
    if self.tried_this_drive:
      return
    parked = self._parked()
    if not parked or not self.timing.jetson_drives(now):
      self.test.restart()
      if not parked:
        self.waiting_since = None
      elif self.waiting_since is None:
        self.waiting_since = now
      waiting = self.waiting_since is not None and now - self.waiting_since < MAX_WAITING_S
      self._tell('waiting' if waiting else '', now)
      return
    self.waiting_since = None
    result = self.test.add(self.timing, now)
    if result is not None:
      self.tried_this_drive = True
      self.event('vision.gpu_parked_test', **result)
      self._save(result)
      if result['ok']:
        self.passed = result
      self._tell('passed' if result['ok'] else 'failed', now)
    else:
      self._tell('testing', now, self.test.left_s(now))

  def open(self) -> bool:
    return not self.off_reason and (self.passed is not None or self.test.working) and self.timing.jetson_drives(self.clock())

  def begin_look(self) -> None:
    self.look_began = self.clock()

  def wait_turn(self) -> None:
    from openpilot.starpilot.speed_limits.vision.gpu_models import GpuStopped
    while True:
      self.update()
      now = self.clock()
      if not self.open() or now - self.look_began > MAX_LOOK_WAIT_S:
        raise GpuStopped
      wait = self.timing.quiet_in(now)
      if wait <= 0:
        return
      self.sleep(wait + .0002)  # past the edge, so rounding cannot ask for it again
