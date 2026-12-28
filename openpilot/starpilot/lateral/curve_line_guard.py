"""Keeps the car off the inside line of a curve.

The driving model cuts curves: on the CR-V its path put the inside tire on the line in 33 of 44 sharp curves, and the
middle of the car over it on ramps. When that path comes closer to the inside line than the gap below, this turns the
wheel in a little less, never past straight. If that would carry the car too close to the outside line, it steers back in,
up to 8 s after its last push. It does nothing on a straight road, at low speed, without a clear inside line, or while the
driver steers, signals or changes lanes.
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
PROB_MIN = 0.5
STD_MAX = 0.3
LANE_WIDTH = (2.6, 4.8)
LINE_JUMP_M = 0.5         # more than this between two model frames is another line
OVER_LINE_M = -0.6        # further over the line than this it is no longer this lane
MAX_ACCEL = 1.2           # most sideways accel taken away
MAX_JERK = 1.5
MAX_RETURN_ACCEL = 0.8    # most sideways accel added to stay off the outside line
RETURN_S = 8.0            # only this long after taking curvature away
APPLY_TAU = 0.25
RELEASE_TAU = 0.25


class CurveLineGuard:
  def __init__(self):
    self.reset()

  def reset(self) -> None:
    self.accel = 0.0      # sideways accel added, + = to the right
    self.target = 0.0
    self.side = 0         # inside of the last guarded curve, 1 = right
    self.since = math.inf # seconds since curvature was last taken away
    self.sample = None
    self.lines = {}       # y next to the car of the lines of the last model frame

  def update(self, model, sample: int, curvature: float, v_ego: float, dt: float, *, active: bool, paused: bool = False,
             centering: float = 0.0) -> float:
    """The curvature to ask for. paused: the driver steers or signals, what is applied fades out.
    centering: curvature Lane Centering added last time, so the two do not add up."""
    if not active or not math.isfinite(curvature) or not math.isfinite(v_ego) or v_ego < 5.0:
      self.reset()
      return curvature
    self.since += dt
    if paused:
      self.target, self.lines, self.sample, self.since = 0.0, {}, None, math.inf
    elif sample != self.sample:
      self.sample = sample
      try:
        self.target = self._target(model, curvature, v_ego)
      except (AttributeError, IndexError, TypeError, ValueError):
        self.target, self.lines = 0.0, {}
    target = self.target
    if target:
      sign = math.copysign(1.0, target)
      target = sign * max(0.0, abs(target) - max(0.0, sign * centering * v_ego ** 2))
    tau = APPLY_TAU if abs(target) > abs(self.accel) else RELEASE_TAU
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
      return 0.0

    def path(line):
      x, y = np.asarray(line.x, dtype=float), np.asarray(line.y, dtype=float)
      if len(x) < 2 or len(x) != len(y) or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError
      return x, y

    lines = {}
    for i in (1, 2):
      if model.laneLineProbs[i] >= PROB_MIN and 0.0 <= model.laneLineStds[i] <= STD_MAX:
        lines[i] = path(model.laneLines[i])
        self.lines[i] = float(lines[i][1][0])
        if i not in previous or abs(previous[i] - self.lines[i]) > LINE_JUMP_M:
          del lines[i]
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
    inner = lines.get(2 if side > 0 else 1)
    if accel > LAT_ACCEL[0] and inner is not None and side * inner[1][0] > OVER_LINE_M:
      far = max(LOOKAHEAD_MIN_M, LOOKAHEAD_S[-1] * v_ego)
      near_y, mid_y, far_y = np.interp((0.0, far / 2, far), *inner)
      if side * 4.0 * (far_y - 2.0 * mid_y + near_y) / far ** 2 * v_ego ** 2 >= LINE_LAT_ACCEL:
        share = min(1.0, (accel - LAT_ACCEL[0]) / (LAT_ACCEL[1] - LAT_ACCEL[0]))
        out = push(inner, lines.get(1 if side > 0 else 2), side, MAX_ACCEL) * share
        if out > 0.05:
          self.side, self.since = side, 0.0
    if self.since < RETURN_S:
      outer, inner = lines.get(1 if self.side > 0 else 2), lines.get(2 if self.side > 0 else 1)
      back = push(outer, inner, -self.side, MAX_RETURN_ACCEL) if outer is not None else 0.0
      return self.side * (back - (out if side == self.side else 0.0))
    return 0.0
