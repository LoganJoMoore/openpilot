"""Is a speed limit sign for another road: the highway beside a frontage road, a side road, a closed ramp?

While the car drives past a sign, the direction to it changes, and that gives the place where it stands. The driving
model says where the edges of the car's own road are. A sign far outside them can still be the car's: on wide highways
the model takes the edge of the lanes for the edge of the road. So a sign is only doubted when it stands far outside
AND its number is far from the car's speed. Even then it is not thrown away, only held back: on a ramp the highway's
sign comes first and the speed follows, and then the limit is taken after all. Losing a good sign is worse than taking
a wrong one, so whenever anything is missing or stays unclear the sign counts as the car's own.

Signs at exits and side roads can stand close to the car's own road. So a number far below the car's speed is held back
wherever its sign stands, and taken once the car slows down: in 600 recorded limit changes of the own road the limit was
never more than 19 mph below the car's speed.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from openpilot.common.constants import CV

FAR_HIGHER = 7.5     # m outside the road: a limit above the car's speed
FAR_LOWER = 10.      # below it. Signs of the own road: up to 10.2 m, 13 mph off
OFF = 14.            # mph between the number and the car's speed
FAR_BELOW = .6       # of the car's speed: a lower limit is held wherever its sign stands
FAR_BELOW_FROM = 50. # mph
SLOWEST = 20.        # mph; slower the car may be turning into the sign's road
HOLD_S = 20.
WAIT_S = .7          # for another look when the place is not known yet; then the sign counts
TAKE_HIGHER = 13.    # mph: a held limit this close to the car's speed is taken after all
TAKE_LOWER = 10.
SURELY = 1.5         # times the uncertainty of the place
MIN_LOOKS = 3
SEEN = .35           # certainty of the number in a look that counts
DIRECTION_ERROR = .003, .004  # rad: assumed, and where a look starts to count less
NEAREST, FARTHEST = 3., 90.   # m ahead where the road edges are compared
KEPT_S = 5.
EDGES_APART_S = .3
MAX_GAP_S = .5       # without motion the place is unknown
NOT_OUTSIDE, UNKNOWN = (0., 0.), (0., np.inf)
FOCAL_LENGTHS = {(1344, 760): 1141.5, (1928, 1208): 2648.}  # the road camera, see common/transformations/camera.py


@dataclass(frozen=True)
class Edges:
  """Of the road in one picture, as the driving model sees them: m ahead, m to the right."""
  time: float
  left: tuple[np.ndarray, np.ndarray]
  right: tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Held:
  speed: int
  confidence: float
  looks: int
  time: float


def place(x, y, heading, direction) -> tuple[np.ndarray, float]:
  """Where the car was, which way it pointed and the direction to the sign in each look -> the sign's place, how unsure sideways."""
  def errors(at):
    e = np.arctan2(at[..., 1:] - y, at[..., :1] - x) - heading - direction
    return (e + np.pi) % (2 * np.pi) - np.pi
  ahead, side = np.meshgrid(x[-1] + np.r_[2:60:3., 60:160:10.], np.arange(-45., 46., 1.5))
  grid = np.c_[ahead.ravel(), side.ravel()]
  at = grid[np.minimum(np.abs(errors(grid)), .05).sum(1).argmin()]
  assumed, much = DIRECTION_ERROR
  normal = np.eye(2)
  for _ in range(25):
    e = errors(at)
    dx, dy = at[0] - x, at[1] - y
    squared = np.maximum(dx * dx + dy * dy, 1.)
    slope = np.c_[-dy / squared, dx / squared]
    weighted = slope / (1 + (e / much) ** 2)[:, None]
    normal = weighted.T @ slope
    step = np.linalg.solve(normal + np.diag(1e-3 * np.diag(normal) + 1e-9), weighted.T @ e)
    at = at - step * min(1., 5. / max(float(np.linalg.norm(step)), 1e-9))
  return at, float(np.sqrt(np.linalg.inv(normal + 1e-12 * np.eye(2))[1, 1])) * assumed


class OtherRoad:
  def __init__(self) -> None:
    self.motion: deque[tuple[float, float, float]] = deque()  # time, m/s, rad/s to the right
    self.edges: deque[Edges] = deque()
    self.camera_yaw: float | None = None  # rad the camera points to the right of where the car goes
    self.held: Held | None = None     # of another road, as far as known
    self.waiting: Held | None = None  # not known yet

  def clear(self) -> None:
    self.motion.clear()
    self.edges.clear()
    self.held = self.waiting = None

  def add_motion(self, time: float, speed: float, turning: float) -> None:
    if self.motion and time <= self.motion[-1][0]:
      return
    self.motion.append((time, speed, turning))
    while time - self.motion[0][0] > KEPT_S:
      self.motion.popleft()

  def add_edges(self, edges: Edges) -> None:
    if self.edges and edges.time <= self.edges[-1].time:
      return
    self.edges.append(edges)
    while edges.time - self.edges[0].time > KEPT_S:
      self.edges.popleft()

  def doubted(self, speed: int, looks, frame_width: int, frame_height: int, v_ego: float | None) -> bool | None:
    """looks: all of the last seconds. None: another look will tell. Every sign with this number has to be another road's, there is often one on each side."""
    if v_ego is None:
      return False
    own = v_ego * CV.MS_TO_MPH
    if own >= FAR_BELOW_FROM and speed < FAR_BELOW * own:
      return True
    if self.camera_yaw is None:
      return False
    focal = FOCAL_LENGTHS.get((frame_width, frame_height))
    if own < SLOWEST or focal is None:
      return False
    held = self.held is not None and self.held.speed == speed
    if self._like(speed, v_ego) if held else abs(speed - own) < OFF:
      return False
    # a look that read another number still tells where the sign is
    signs = [sign for sign in self._signs(looks) if any(look.what.get(('limit', speed), 0.) >= SEEN for look in sign)]
    far = FAR_HIGHER if speed > own else FAR_LOWER
    places = [self._outside(sign, frame_width, focal) for sign in signs]
    if not places or any(at + SURELY * unsure <= far for at, unsure in places):
      return False
    return True if all(at - SURELY * unsure > far for at, unsure in places) else None

  @staticmethod
  def _signs(looks) -> list[list]:
    """The looks at each sign: the same one is never smaller later, and moves outward."""
    signs: list[list] = []
    for look in sorted(looks, key=lambda look: look.time):
      def distance(sign, look=look):
        last = sign[-1]
        gap = look.time - last.time
        moved = np.hypot(look.center - last.center, (look.box[1] + look.box[3] - last.box[1] - last.box[3]) / 2)
        return moved if 0 < gap and look.width > .7 * last.width and moved < 60 + 220 * gap + 2 * last.width else np.inf
      best = min(signs, key=distance, default=None)
      if best is None or not np.isfinite(distance(best)):
        signs.append([look])
      else:
        best.append(look)
    return signs

  def _outside(self, looks, frame_width: int, focal: float) -> tuple[float, float]:
    """m from the edge of the road to the sign, and how unsure."""
    if not self.motion or not self.edges:
      return NOT_OUTSIDE
    if len(looks) < MIN_LOOKS:
      return UNKNOWN
    times = np.array([look.time for look in looks])
    t, speed, turning = np.array(self.motion).T
    if t[0] > times[0] or times[-1] - t[-1] > MAX_GAP_S or np.diff(t, append=max(times[-1], t[-1])).max() > MAX_GAP_S:
      return NOT_OUTSIDE
    steps = np.arange(times[0], times[-1] + .01, .01)
    heading = np.cumsum(np.interp(steps, t, turning)) * .01
    forward = np.interp(steps, t, speed) * .01
    x, y = np.cumsum(forward * np.cos(heading)), np.cumsum(forward * np.sin(heading))
    x, y, heading = (np.interp(times, steps, path) for path in (x, y, heading))
    assert self.camera_yaw is not None
    direction = np.arctan((np.array([look.center for look in looks]) - frame_width / 2) / focal) + self.camera_yaw
    at, unsure = place(x, y, heading, direction)
    outside = []
    for time, px, py, turned in zip(times, x, y, heading, strict=True):
      dx, dy = at[0] - px, at[1] - py
      ahead, side = dx * np.cos(turned) + dy * np.sin(turned), dy * np.cos(turned) - dx * np.sin(turned)
      edges = min(self.edges, key=lambda edges: abs(edges.time - time), default=None)
      if edges is not None and abs(edges.time - time) <= EDGES_APART_S and NEAREST < ahead < FARTHEST:
        outside.append(max(side - np.interp(ahead, *edges.right), np.interp(ahead, *edges.left) - side))
    if not outside or not np.isfinite(unsure):
      return UNKNOWN
    return float(np.median(outside)), unsure

  def hold(self, speed: int, confidence: float, looks: int, now: float) -> None:
    self.held, self.waiting = Held(speed, confidence, looks, now), None

  def wait(self, speed: int, confidence: float, looks: int, now: float) -> None:
    since = self.waiting.time if self.waiting is not None and self.waiting.speed == speed else now
    self.waiting = Held(speed, confidence, looks, since)

  def waited(self, now: float) -> Held | None:
    """The limit whose place is still unknown: it counts."""
    waiting = self.waiting
    if waiting is None or 0 <= now - waiting.time < WAIT_S:
      return None
    self.waiting = None
    return waiting

  @staticmethod
  def _like(speed: int, v_ego: float) -> bool:
    return -TAKE_LOWER <= speed - v_ego * CV.MS_TO_MPH <= TAKE_HIGHER

  def take_after_all(self, v_ego: float | None, now: float) -> Held | None:
    """The held limit, once the car drives like it."""
    held = self.held
    if held is None:
      return None
    if not 0 <= now - held.time <= HOLD_S:
      self.held = None
      return None
    if v_ego is None:
      return None
    if not self._like(held.speed, v_ego):
      return None
    self.held = None
    return held
