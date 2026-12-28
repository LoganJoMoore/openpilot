"""Keeps the car off the inside line of a curve.

The driving model cuts curves: on the CR-V its path put the inside tire on the line in 33 of 44 sharp curves, and the
middle of the car over it on ramps. When that path comes closer to the inside line than the gap below, this turns the
wheel in a little less, never past straight. If that would carry the car too close to the outside line, it steers back in,
up to 8 s after its last push. It does nothing on a straight road, at low speed, without a clear inside line, or while the
driver steers, signals or changes lanes.

On loops the camera's certainty about a line jumps up and down around any limit. A line is therefore trusted little by
little, the push follows that trust, and it is let go slowly while the line stays clear. Switching at a limit shook the
wheel (route 3a 12:41: 14 swings in one loop).
"""
import math

import numpy as np

from openpilot.cereal import log

SUPPORTED_CARS = ("HONDA_CRV_5G",)

LINE_GAP_M = 1.3          # camera to the middle of the inside line; half the car is 0.93 m
LINE_GAP_ALONE_M = 1.1    # the same while the line on the other side is not clear
CENTER_SPARE_M = 0.1      # in a narrow lane the gap stays this far short of the lane center
LOOKAHEAD_S = (1.0, 1.5, 2.0, 2.5)
LOOKAHEAD_MIN_M = 12.0
V_MIN = 9.0
LAT_ACCEL = (0.4, 0.8)    # sideways accel asked for: no guard .. full guard
LINE_LAT_ACCEL = 0.3      # the line itself has to bend this much at this speed, a swerve on a straight road is left alone
PROB = (0.4, 0.8)         # how sure the camera is that the line is there: not used .. fully used
STD = (0.35, 0.2)         # and of where it is
TRUST_TAU = (1.0, 0.6)    # trust in a line grows, fades
HOLD_TRUST = 0.7          # the push is only let go slowly while the inside line is trusted this much
LANE_WIDTH = (2.6, 4.8)
LINE_JUMP_M = 0.5         # more than this between two model frames is another line
OVER_LINE_M = -0.6        # further over the line than this it is no longer this lane
MAX_ACCEL = 1.2           # most sideways accel taken away
MAX_JERK = 1.5
MAX_RETURN_ACCEL = 0.8    # most sideways accel added to stay off the outside line
RETURN_S = 8.0            # only this long after taking curvature away
APPLY_TAU = 0.4           # also for letting go once the line is no longer clear, and for steering back
RELEASE_TAU = 1.5
DRIVER_TAU = 0.25         # the driver steers or signals
DT_MODEL = 0.05


def ramp(x: float, ends: tuple[float, float]) -> float:
  return min(1.0, max(0.0, (x - ends[0]) / (ends[1] - ends[0])))


class CurveLineGuard:
  def __init__(self):
    self.reset()

  def reset(self) -> None:
    self.accel = 0.0      # sideways accel added, + = to the right
    self.target = 0.0
    self.side = 0         # inside of the last guarded curve, 1 = right
    self.since = math.inf # seconds since curvature was last taken away
    self.sample = None
    self.forget_lines()

  def forget_lines(self) -> None:
    self.lines = {}       # y next to the car of the lines of the last model frame
    self.trust = {1: 0.0, 2: 0.0}
    self.inner_push = {1: 0.0, 2: 0.0}  # last push away from each line, used while the line drops out for a moment
    self.back_push = 0.0

  def update(self, model, sample: int, curvature: float, v_ego: float, dt: float, *, active: bool, paused: bool = False,
             centering: float = 0.0) -> float:
    """The curvature to ask for. paused: the driver steers or signals, what is applied fades out.
    centering: curvature Lane Centering added last time, so the two do not add up."""
    if not active or not math.isfinite(curvature) or not math.isfinite(v_ego) or v_ego < 5.0:
      self.reset()
      return curvature
    self.since += dt
    if paused:
      self.target, self.sample, self.since = 0.0, None, math.inf
      self.forget_lines()
    elif sample != self.sample:
      self.sample = sample
      try:
        self.target = self._target(model, curvature, v_ego)
      except (AttributeError, IndexError, TypeError, ValueError):
        self.target = 0.0
        self.forget_lines()
    target = self.target
    if target:
      sign = math.copysign(1.0, target)
      target = sign * max(0.0, abs(target) - max(0.0, sign * centering * v_ego ** 2))
    letting_go = target * self.accel >= 0.0 and abs(target) <= abs(self.accel)
    if paused:
      tau = DRIVER_TAU
    elif letting_go and self.trust[2 if self.side > 0 else 1] >= HOLD_TRUST:
      tau = RELEASE_TAU
    else:
      tau = APPLY_TAU
    step = (target - self.accel) * (1.0 - math.exp(-dt / tau))
    self.accel += min(max(step, -MAX_JERK * dt), MAX_JERK * dt)
    if abs(self.accel) < 1e-4 and not target:
      self.accel = 0.0
    out = curvature + self.accel / v_ego ** 2
    if self.accel * self.side < 0.0 and out * self.side < 0.0:   # taking away never steers to the outside
      return min(curvature * self.side, 0.0) * self.side
    return out

  def _target(self, model, curvature: float, v_ego: float) -> float:
    previous, self.lines = self.lines, {}
    if v_ego < V_MIN or model.meta.laneChangeState != log.LaneChangeState.off:
      self.since = math.inf
      self.forget_lines()
      return 0.0

    def path(line):
      x, y = np.asarray(line.x, dtype=float), np.asarray(line.y, dtype=float)
      if len(x) < 2 or len(x) != len(y) or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError
      return x, y

    lines = {}
    for i in (1, 2):
      trust = ramp(model.laneLineProbs[i], PROB) * ramp(model.laneLineStds[i], STD) if model.laneLineStds[i] >= 0.0 else 0.0
      if trust > 0.0:
        lines[i] = path(model.laneLines[i])
        self.lines[i] = float(lines[i][1][0])
        if i not in previous or abs(previous[i] - self.lines[i]) > LINE_JUMP_M:
          del lines[i]
          trust = 0.0
      self.trust[i] += (trust - self.trust[i]) * DT_MODEL / TRUST_TAU[trust < self.trust[i]]
    path_x, path_y = path(model.position)
    points = [x for x in (max(LOOKAHEAD_MIN_M, t * v_ego) for t in LOOKAHEAD_S) if x <= path_x[-1]]

    def push(line, other, side, limit):
      """Sideways accel that keeps the car LINE_GAP_M away from a line on this side of it."""
      need = 0.0
      for x in points:
        if x > line[0][-1]:
          break
        at, wanted = np.interp(x, *line), LINE_GAP_ALONE_M
        if other is not None:
          width = side * (at - np.interp(x, *other))
          if LANE_WIDTH[0] <= width <= LANE_WIDTH[1]:
            wanted = min(LINE_GAP_M, width / 2 - CENTER_SPARE_M)
        need = max(need, 2.0 * (wanted - side * (at - np.interp(x, path_x, path_y))) / x ** 2 * v_ego ** 2)
      return min(need, limit)

    out = 0.0
    accel = abs(curvature) * v_ego ** 2
    side = 1 if curvature > 0.0 else -1
    inside, outside = (2, 1) if side > 0 else (1, 2)
    inner = lines.get(inside)
    if accel > LAT_ACCEL[0] and inner is None:
      out = self.inner_push[inside]
    elif accel > LAT_ACCEL[0] and inner is not None and side * inner[1][0] > OVER_LINE_M:
      far = max(LOOKAHEAD_MIN_M, LOOKAHEAD_S[-1] * v_ego)
      near_y, mid_y, far_y = np.interp((0.0, far / 2, far), *inner)
      if side * 4.0 * (far_y - 2.0 * mid_y + near_y) / far ** 2 * v_ego ** 2 >= LINE_LAT_ACCEL:
        share = min(1.0, (accel - LAT_ACCEL[0]) / (LAT_ACCEL[1] - LAT_ACCEL[0]))
        out = push(inner, lines.get(outside), side, MAX_ACCEL) * share
    self.inner_push = {inside: out, outside: 0.0}
    out *= self.trust[inside]
    if out > 0.05:
      self.side, self.since = side, 0.0
    if self.since < RETURN_S:
      inside, outside = (2, 1) if self.side > 0 else (1, 2)
      if outside in lines:
        self.back_push = push(lines[outside], lines.get(inside), -self.side, MAX_RETURN_ACCEL)
      return self.side * (self.back_push * self.trust[outside] - (out if side == self.side else 0.0))
    self.back_push = 0.0
    return 0.0
