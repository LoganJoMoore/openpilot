"""Speed limit plates read by one number reader, day and night, with its certainty added up over looks.

The frozen core admits a plate only when part of it is bright, colorless white. This camera shows
shaded plates as dim blue-gray, so clear numbers were read and then thrown away. Here a reader trained on
this camera's own signs says how sure it is of each number, or that the plate is no speed limit. One look
is seldom proof: blur, glare and distance turn a 65 into a 60. So the certainty of every look of the last
few seconds is added up, near looks count more than far ones, and a number becomes the limit when it
clearly outweighs everything else that was read.
"""
from __future__ import annotations

import math
import time

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from openpilot.starpilot.speed_limits.vision import hexagon_signs, model, sign_reader
from openpilot.starpilot.speed_limits.vision.traffic_signs import TrafficSignModelCore, feedback_panel_region, left_panel_region

CROPS = ((0., 0., 0., 0.), (.10, .06, .10, .12), (0., 0., .18, .18), (.05, .05, .05, .05))
MIN_CONFIDENCE = .06
LEFT_REGION = (0., 0., .48, .82)  # a little over the usual region, so a sign on the border is whole in one of them
MAX_PLATES = 3
MIN_SIZE = (14, 18)
READ_WIDTH = 15              # smaller plates are not read yet, but worth looking again soon
STACK_ASPECT = .62           # width / height; at most this can be a limit and the MINIMUM plate below it in one box
STRADDLE = (-.30, .20)       # part of the box height: a number here belongs to a plate the box cuts through
STRADDLE_READ = .93          # the orange panel above a work zone limit reads as a 65 up to .85
NEIGHBOR_SHIFTS = (1.02, .92, 1.14)  # plate heights up or down to a stacked plate
VALUES = frozenset(range(15, 85, 5))
QUICK_CROPS = 2
QUICK_READ = .05             # the first crops show no number at all: the others will not either
CLEAR_READ = .90             # the first crops agree this surely: the others only cost time
CLEARLY_NO_LIMIT = .80       # so does the first look below a plate; above, a limit is easier to miss
MIN_READ = .25               # mean certainty of the crops for a look to count
STACK_READ = .50             # by day the upper half is read as a plate of its own from here
NEIGHBOR_READ = .60          # a number on the plate above or below
LIMIT_ABOVE_READ = .85       # the limit above a MINIMUM plate counts as read
MAX_GREEN = .25              # numbers on green boards
MIN_CONTRAST = 10
NIGHT_BRIGHTNESS = 45.       # median of the frame above the hood; daylight is 60 and up
DUSK_BRIGHTNESS = 115.
SAME_PLATE = .6
WINDOW_S = 3.
ENOUGH = 1.5                 # certainties of the looks added up
OUTWEIGH = 3.                # times everything that speaks against the number
NOT_A_LIMIT_WEIGHT = .5
BEST_READ_NIGHT = .50        # at least one look this sure
BEST_READ_DAY = .85          # leaves and markers reach .8 by day
SURE_READ = .93              # every crop, near by: one look is enough
SURE_WIDTH = 30
NEXT_SIGN_WIDTH = .7         # a plate only grows on approach: another number this much smaller is the next sign
MAX_CONFIRM_LOOKS = 3        # looks in a row without a rest to confirm a number
MAX_MINIMUM_PLATE = 60
MINIMUM_PLATE = 40           # "MINIMUM SPEED 40" below or beside a freeway limit
MINIMUM_PLATE_V = 25.5       # m/s; at this speed a 40 is not a new limit
MINIMUM_PLATE_LIMIT = 55
SCHOOL_VALUES = frozenset((15, 20, 25))
SCHOOL_ASPECT = .68          # SCHOOL / SPEED LIMIT 25 / WHEN FLASHING is twice as tall as wide
SCHOOL_READ = .93            # surer than this is a plain limit with "BEGIN" above it
SCHOOL_YELLOW = .12          # of the top quarter: a box that cuts through the yellow SCHOOL header
AHEAD_YELLOW = .8           # of both strips beside the plate: it is printed on a yellow or orange diamond, the limit comes later
AHEAD_ORANGE = .6           # or this much orange, which grass never is
ORANGE_HUES = 0, 17         # the camera sees an orange diamond almost as red (route 2f, 32:04)
AHEAD_BRIGHT = .9            # times the plate; dry grass and trees are darker
NIGHT_MODEL = 'speed_limit_us_night_numbers.onnx'  # reads by day too since it was trained on both
NIGHT_MODEL_SHA256 = '7a8c3355c2866a3f81ebeb4fe1c46f2b227b1ab9ffd96826d7170396703ce92c'
VIEW_CONFIDENCE = .12        # a possible plate: worth looking again soon
VIEW_MAX_S = 20.             # but not for as long as the car sits in front of it
VIEW_MAX_STOPPED_S = 6.
MOVING_V = 5.                # m/s


@dataclass(frozen=True)
class PlateRead:
  speed: int         # 0: this plate is no speed limit
  confidence: float  # mean of the crops
  worst: float       # of the crops
  not_a_limit: float
  box: tuple[int, int, int, int]

  @property
  def width(self) -> int:
    return self.box[2] - self.box[0]


def green_and_contrast(image, box) -> tuple[float, float]:
  """The green share in or around the plate, and the plate's own contrast."""
  cv2 = model.cv2
  assert cv2 is not None
  x1, y1, x2, y2 = box
  w, h = x2 - x1, y2 - y1
  left, top = max(0, int(x1 - .3 * w)), max(0, int(y1 - .25 * h))
  hsv = cv2.cvtColor(image[top:int(y2 + .25 * h), left:int(x2 + .3 * w)], cv2.COLOR_BGR2HSV)
  bx, by = x1 - left, y1 - top
  face = hsv[by + int(.2 * h):by + h - int(.12 * h), bx + int(.15 * w):bx + w - int(.15 * w)].reshape(-1, 3)
  if not len(face):
    return 1., 0.
  value = face[:, 2]
  lit = face[value >= np.percentile(value, 45)]
  inside = float(((lit[:, 0] >= 60) & (lit[:, 0] <= 97) & (lit[:, 1] >= 100)).mean())
  around = np.ones(hsv.shape[:2], bool)
  around[by:by + h, bx:bx + w] = False
  ring = hsv[around]
  green = float(((ring[:, 0] >= 60) & (ring[:, 0] <= 97) & (ring[:, 1] >= 100)).mean()) if len(ring) else 0.
  return max(green, inside), float(np.percentile(value, 92) - np.percentile(value, 8))


def lamp_lit(image, box) -> bool:
  """An amber lamp directly above or below the plate that outshines the plate."""
  cv2 = model.cv2
  assert cv2 is not None
  x1, y1, x2, y2 = box
  w = x2 - x1
  plate = image[max(0, y1):y2, max(0, x1):x2]
  if not plate.size:
    return False
  bright = min(235., float(np.percentile(plate.max(2), 75)) + 40)
  for top, bottom in ((y1 - w, y1), (y2, y2 + w)):
    area = image[max(0, int(top)):max(0, int(bottom)), max(0, int(x1 - .2 * w)):int(x2 + .2 * w)]
    if not area.size:
      continue
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    lit = (hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= max(190., bright))
    if np.count_nonzero(lit) >= max(6, .03 * w * w):
      return True
  return False


def yellow_header(image, box) -> bool:
  x1, y1, x2, y2 = box
  top = image[max(0, y1):y1 + (y2 - y1) // 4, max(0, x1):x2]
  if not top.size:
    return False
  return yellow_part(top) >= SCHOOL_YELLOW


def yellow_part(pixels, hues=(14, 40)) -> float:
  hsv = model.cv2.cvtColor(pixels, model.cv2.COLOR_BGR2HSV)
  return float(((hsv[..., 0] >= hues[0]) & (hsv[..., 0] <= hues[1]) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 40)).mean())


def on_diamond(image, box) -> bool:
  """SPEED LIMIT AHEAD: a small white plate drawn on a yellow diamond, or on an orange one before road work."""
  x1, y1, x2, y2 = box
  w, h = x2 - x1, y2 - y1
  plate = image[max(0, y1):y2, max(0, x1):x2]
  if not plate.size:
    return False
  bright = AHEAD_BRIGHT * float(np.percentile(plate.max(2), 75))
  for a, b in ((x1 - int(.22 * w), x1 - int(.05 * w)), (x2 + int(.05 * w), x2 + int(.22 * w))):
    side = image[max(0, y1 + h // 4):y1 + 3 * h // 4, max(0, a):max(0, b)]
    if (side.size < 12 or float(side.max(2).mean()) < bright or
        (yellow_part(side) < AHEAD_YELLOW and yellow_part(side, ORANGE_HUES) < AHEAD_ORANGE)):
      return False
  return True


def lit_neighbors(image, box) -> tuple[bool, bool]:
  """At night: is another headlit plate touching this one from above, from below?
  Above, a lit frame is enough: the digits of an electronic limit can be dark over its MINIMUM plate."""
  x1, y1, x2, y2 = box
  w, h = x2 - x1, y2 - y1
  value = image[..., 1]  # green: a red panel above a reduced limit is no plate
  plate = float(np.percentile(value[max(0, y1):y2, max(0, x1):x2], 70))
  result = []
  for center in (y1 - .5 * h, y2 + .5 * h):
    rows = value[max(0, int(center - .25 * h)):max(0, int(center + .25 * h))]
    middle, sides = rows[:, max(0, x1 + w // 5):x2 - w // 5], np.concatenate(
      (rows[:, max(0, x1 - w // 2):max(0, x1 - w // 8)].ravel(), rows[:, x2 + w // 8:x2 + w // 2].ravel()))
    level = float(np.percentile(middle, 70)) if middle.size else 0.
    if center < y1 and middle.size:
      edge = max(2, w // 6)
      level = max(level, min(float(np.percentile(rows[:, max(0, x):x + edge], 70)) for x in (max(0, x1), x2 - edge)))
    result.append(bool(sides.size) and level >= max(20., .45 * plate, 2. * float(np.median(sides))))
  return result[0], result[1]


def overlap(a, b):
  return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


class PlateVotes:
  """Adds up what the looks of the last seconds say, until one number clearly outweighs the rest."""

  def __init__(self):
    self.recent: deque[tuple[float, PlateRead]] = deque()
    self.waiting = False  # a new number was read, but it is not enough yet

  def clear(self):
    self.recent.clear()
    self.waiting = False

  def add(self, reads: list[PlateRead], now: float, published: int, v_ego: float | None, night: bool) -> tuple[int, float, int] | None:
    self.waiting = False
    while self.recent and now - self.recent[0][0] > WINDOW_S:
      self.recent.popleft()
    latest: dict[int, PlateRead] = {}
    for read in reads:
      if (read.speed == MINIMUM_PLATE and v_ego is not None and v_ego >= MINIMUM_PLATE_V and
          (not published or published >= MINIMUM_PLATE_LIMIT)):
        continue
      others = [r for _, r in self.recent if r.speed != read.speed]
      if read.speed and others and all(read.width < NEXT_SIGN_WIDTH * r.width for r in others):
        # the looks at the sign just passed say nothing about this one
        self.recent = deque(entry for entry in self.recent if entry[1].speed == read.speed)
      self.recent.append((now, read))
      if read.speed:
        latest[read.speed] = read
    if not latest:
      return None
    everything = [r for _, r in self.recent]
    total = Counter[int]()
    for r in everything:
      total[r.speed] += r.confidence
    doubt = NOT_A_LIMIT_WEIGHT * sum(r.not_a_limit for r in everything)
    for speed, _ in total.most_common():
      if speed not in latest:
        continue
      read, same = latest[speed], [r for r in everything if r.speed == speed]
      against = doubt + sum(r.confidence * min(1., r.width / read.width) ** 2 for r in everything if r.speed != speed)
      best = max(r.confidence for r in same)
      sure = read.worst >= SURE_READ and read.width >= SURE_WIDTH
      if (total[speed] >= OUTWEIGH * against and best >= (BEST_READ_NIGHT if night else BEST_READ_DAY) and
          (total[speed] >= ENOUGH or sure)):
        self.waiting = False
        return speed, min(best, .95), len(same)
      self.waiting |= speed != published
    return None


class PlateReaderCore(TrafficSignModelCore):
  """The shared detector with this camera's own number reader, and votes over looks instead of brightness gates."""

  night_net = None
  dark = False  # night or dusk at the last look: signs are readable for a second or two only
  night = False
  look_left = False  # also search the left part of the picture, when a look is quick enough
  dsp: hexagon_signs.SignDsp | None = None  # the new finder and reader on the DSP, where it is installed
  use_school = True
  _school_speed = 0  # the published limit came from a school sign
  _speed_before_school = 0

  def __init__(self, *, is_metric: bool, speed_enabled: bool = True):
    self.v_ego: float | None = None
    self.votes = PlateVotes()
    self._reads: list[PlateRead] = []
    self._in_view = False
    self._view_since = self._viewed_at = 0.
    self._confirm_looks = 0
    self.confirming = False  # a new number was read and waits for a second look
    self.sign_votes = sign_reader.Votes()
    super().__init__(is_metric=is_metric, speed_enabled=speed_enabled)
    self.night_net = self._load_night_net() if speed_enabled else None

  def reset(self) -> None:
    super().reset()
    self.votes.clear()
    self._reads = []
    self._in_view = False
    self._view_since = self._viewed_at = 0.
    self._confirm_looks = 0
    self.confirming = False
    self.sign_votes = sign_reader.Votes()
    self._school_speed = self._speed_before_school = 0

  def _load_night_net(self):
    return None if self.is_metric else self._load_net(NIGHT_MODEL, NIGHT_MODEL_SHA256)

  def set_speed_enabled(self, enabled):
    if enabled == self.speed_enabled:
      return
    night_net = self._load_night_net() if enabled else None
    super().set_speed_enabled(enabled)
    self.night_net = night_net

  def _night_scores(self, crop) -> np.ndarray:
    """The night reader's certainty of each speed, and last of "no speed limit"."""
    cv2 = model.cv2
    assert cv2 is not None and self.night_net is not None
    self.night_net.setInput(cv2.dnn.blobFromImage(self._square_resize(crop, size=self.CLASSIFIER_SIZE), 1 / 255., swapRB=True))
    began = time.monotonic()
    scores = np.asarray(self.night_net.forward(), dtype=np.float64).reshape(-1)
    self.last_classifier_forward_count += 1
    self.last_classifier_forward_duration_s += time.monotonic() - began
    if scores.size != len(model.US_CLASSIFIER_SPEED_VALUES) + 1 or not np.isfinite(scores).all():
      raise ValueError('Invalid night reader scores')
    scores = np.exp(scores - scores.max())
    return scores / scores.sum()

  def _crop_scores(self, crop) -> np.ndarray:
    return self._night_scores(crop) if min(crop.shape[:2]) >= 6 else np.zeros(len(model.US_CLASSIFIER_SPEED_VALUES) + 1)

  def _plate_scores(self, frame, box) -> np.ndarray | None:
    """One row per crop, fewer when the first crops settle it, or None when they already show no number."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    rows: list[np.ndarray] = []
    for left, top, right, bottom in CROPS:
      rows.append(self._crop_scores(frame[max(0, int(y1 - h * top)):min(height, int(y2 + h * bottom)),
                                          max(0, int(x1 - w * left)):min(width, int(x2 + w * right))]))
      if len(rows) == QUICK_CROPS:
        numbers = np.array(rows)[:, :-1]
        if numbers.mean(0).max() < QUICK_READ:
          return None
        if len(set(numbers.argmax(1))) == 1 and numbers.max(1).min() >= CLEAR_READ:
          break
    return np.array(rows)

  def _neighbor_scores(self, frame, box, direction: int) -> list[np.ndarray]:
    height = frame.shape[0]
    x1, y1, x2, y2 = box
    h = y2 - y1
    shifted = [(int(y1 + direction * shift * h), int(y2 + direction * shift * h)) for shift in NEIGHBOR_SHIFTS]
    rows: list[np.ndarray] = []
    for top, bottom in shifted:
      if top >= -.2 * h and bottom <= height:
        rows.append(self._crop_scores(frame[max(0, top):bottom, max(0, x1):x2]))
        if direction > 0 and len(rows) == 1 and rows[0][-1] >= CLEARLY_NO_LIMIT:
          break
    return rows

  def _read_plate(self, frame, box, night: bool) -> PlateRead | None:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    whole = upper = None
    # At night a tall box is two glowing plates; by day it can also be one tall plate.
    stacked = w / h <= STACK_ASPECT
    if not (night and stacked):
      whole = self._plate_scores(frame, box)
    if stacked:
      upper = self._plate_scores(frame, (x1, y1, x2, y1 + h // 2))

    def best(scores) -> tuple[int, float]:
      if scores is None:
        return 0, 0.
      mean = scores.mean(0)
      return max(((speed, float(mean[i])) for i, speed in enumerate(model.US_CLASSIFIER_SPEED_VALUES) if speed in VALUES), key=lambda r: r[1])
    use_upper = stacked and (night or best(upper)[1] > max(best(whole)[1], STACK_READ))
    scores = upper if use_upper else whole
    speed, certainty = best(scores)
    if scores is None or certainty < MIN_READ:
      return None
    if not use_upper and (night or MINIMUM_PLATE <= speed <= MAX_MINIMUM_PLATE):
      minimum, above, above_certainty = self._is_minimum_plate(frame, box, speed, night)
      if minimum:
        return PlateRead(above, above_certainty, 0., 0., (x1, y1 - h, x2, y1)) if above_certainty >= LIMIT_ABOVE_READ else None
    index = model.US_CLASSIFIER_SPEED_VALUES.index(speed)
    if not night and on_diamond(frame, box):
      return PlateRead(0, certainty, 0., 0., box)
    if (speed in SCHOOL_VALUES and not night and not use_upper and certainty < SCHOOL_READ and
        (w / h <= SCHOOL_ASPECT or yellow_header(frame, box)) and not lamp_lit(frame, box)):
      return PlateRead(0, certainty, 0., 0., box)  # a school limit that is not flashing now
    return PlateRead(speed, certainty, float(scores[:, index].min()), float(scores.mean(0)[-1]), box)

  def _is_minimum_plate(self, frame, box, speed: int, night: bool) -> tuple[bool, int, float]:
    """A limit is always higher than the MINIMUM plate hanging below it. Also the limit seen above, and its certainty."""
    def surest(rows, allowed) -> tuple[float, int]:
      return max(((float(row[i]), value) for row in rows for i, value in enumerate(model.US_CLASSIFIER_SPEED_VALUES)
                  if value in VALUES and allowed(value)), default=(0., 0))
    x1, y1, x2, y2 = box
    below = self._neighbor_scores(frame, box, 1) if night else []
    if surest(below, lambda value: value >= speed)[0] >= NEIGHBOR_READ:
      return True, 0, 0.
    if not MINIMUM_PLATE <= speed <= MAX_MINIMUM_PLATE:
      return False, 0, 0.
    certainty, above = surest(self._neighbor_scores(frame, box, -1), lambda value: value > speed)
    if certainty >= NEIGHBOR_READ:
      return True, above, certainty
    # A box around a MINIMUM plate and half of the limit above it finds nothing one box height up.
    top, bottom = (int(y1 + part * (y2 - y1)) for part in STRADDLE)
    straddle = [self._crop_scores(frame[max(0, top):bottom, max(0, x1):x2])]
    if surest(straddle, lambda value: value > speed)[0] >= STRADDLE_READ:
      return True, 0, 0.
    doubt = night and lit_neighbors(frame, box)[0] and surest(below, lambda value: value < speed)[0] < NEIGHBOR_READ
    return doubt, 0, 0.

  def _read_plates(self, frame, proposals) -> list[PlateRead]:
    brightness = float(np.median(frame[:int(.66 * frame.shape[0]):8, ::8]))
    self.night, self.dark = brightness < NIGHT_BRIGHTNESS, brightness < DUSK_BRIGHTNESS
    seen: list[tuple[int, int, int, int]] = []
    found = []
    for confidence, kind, box in proposals:
      x1, y1, x2, y2 = box = tuple(int(v) for v in box)
      w, h = x2 - x1, y2 - y1
      if (kind != 0 or confidence < MIN_CONFIDENCE or w < MIN_SIZE[0] or h < MIN_SIZE[1] or
          any(overlap(box, other) > SAME_PLATE * w * h for other in seen)):
        continue
      seen.append(box)
      if len(seen) > MAX_PLATES:
        break
      self._in_view |= confidence >= VIEW_CONFIDENCE
      if w < READ_WIDTH:
        continue
      green, contrast = green_and_contrast(frame, box)
      if green > MAX_GREEN or contrast < MIN_CONTRAST:
        continue
      read = self._read_plate(frame, box, self.night)
      if read is not None:
        self._in_view = True
        found.append(read)
    return found

  def _detect_sign_from_detector_classifier(self, frame_bgr, *, proposals=None):
    if self.is_metric:
      return super()._detect_sign_from_detector_classifier(frame_bgr, proposals=proposals)
    self._reads = self._read_plates(frame_bgr, self._collect_detector_classifier_proposals(frame_bgr)
                                    if proposals is None else proposals)
    if not self._reads and proposals is None and self.net is not None:
      feedback = feedback_panel_region(frame_bgr)
      region = feedback[0] if feedback is not None else None if self.look_left else left_panel_region(frame_bgr)
      if region is not None:
        assert self._speed_face_filter is not None
        self._speed_face_filter.begin_frame()
        x1, y1, x2, y2 = region
        extra = model.VisionModelCore._collect_detector_classifier_proposals_from_region(
          self, frame_bgr[y1:y2, x1:x2], x1, y1, frame_bgr.shape[1], frame_bgr.shape[0], model.US_DETECTOR_MIN_CONFIDENCE)
        if feedback is not None:
          # Only a real plate above the "YOUR SPEED" digits, never the digits.
          x, y, w, h = feedback[1]
          extra = [p for p in extra if p[2][3] <= y and p[2][1] >= y - 6 * max(w, h) and
                   abs((p[2][0] + p[2][2]) / 2 - (x + w / 2)) <= max(w, h)]
        self._reads = self._read_plates(frame_bgr, sorted(extra, reverse=True)[:model.MODEL_PROPOSAL_MAX_COUNT])
    if self.look_left and proposals is None and self.net is not None:
      self._reads += self._read_left(frame_bgr)
    read = max((r for r in self._reads if r.speed), key=lambda r: r.confidence, default=None)
    return None if read is None else model.Detection(read.speed, read.confidence, read.worst >= SURE_READ)

  def _read_left(self, frame) -> list[PlateRead]:
    """The detector's usual region starts at 45% of the width. Signs on the left shoulder and on medians are left of that."""
    height, width = frame.shape[:2]
    left, top, _, bottom = LEFT_REGION
    y1, x2 = int(height * top), int(width * LEFT_REGION[2])
    assert self._speed_face_filter is not None
    self._speed_face_filter.begin_frame()
    found = model.VisionModelCore._collect_detector_classifier_proposals_from_region(
      self, frame[y1:int(height * bottom), int(width * left):x2], int(width * left), y1, width, height, MIN_CONFIDENCE, min_x_ratio=0.)
    seen = [read.box for read in self._reads]
    return self._read_plates(frame, [p for p in sorted(found, reverse=True)[:model.MODEL_PROPOSAL_MAX_COUNT]
                                     if p[2][2] < x2 - 2 and  # cut off by the edge: the usual region has all of it
                                     not any(overlap(p[2], box) > 0 for box in seen)])

  def observe(self, frame_bgr: np.ndarray, *, now: float) -> tuple[int, float, int, int] | None:
    if self.is_metric:
      return super().observe(frame_bgr, now=now)
    if not math.isfinite(now) or now <= 0:
      raise ValueError("Invalid observation time")
    if self.on_dsp():
      try:
        return self._observe_on_dsp(frame_bgr, now)
      except Exception as error:
        # This look is lost, the next one is read the usual way.
        assert self.dsp is not None
        if not isinstance(error, hexagon_signs.DspStopped):
          self.dsp.helper.stop(f'{type(error).__name__}: {error}')
        self.sign_votes.clear()
        return self._published()
    self._reads, self._in_view = [], False
    self.infer(frame_bgr)
    if self._in_view:
      # The producer looks again sooner while this is recent.
      if now - self._viewed_at > WINDOW_S:
        self._view_since = now
      self._viewed_at = now
      moving = self.v_ego is not None and self.v_ego >= MOVING_V
      if now - self._view_since <= (VIEW_MAX_S if moving else VIEW_MAX_STOPPED_S):
        self.last_detection_at = now
    confirmed = self.votes.add(self._reads, now, self.published_speed_limit_mph, self.v_ego, self.night)
    self._confirm_looks = self._confirm_looks + 1 if self.votes.waiting else 0
    self.confirming = 0 < self._confirm_looks <= MAX_CONFIRM_LOOKS
    if confirmed is not None:
      if confirmed[0] != self.published_speed_limit_mph:
        self._school_speed = self._speed_before_school = 0
      self._publish(*confirmed, now)
    return self._published()

  @property
  def school_zone(self) -> bool:
    """The published limit is a school limit."""
    return bool(self._school_speed) and self._school_speed == self.published_speed_limit_mph

  def _publish(self, speed: int, confidence: float, support: int, now: float) -> None:
    if speed != self.published_speed_limit_mph:
      self.previous_published_speed_limit_mph = self.published_speed_limit_mph
      self.published_speed_limit_mph = speed
      self.last_publish_change_at = now
      self.episode += 1
    self.published_confidence = confidence
    self.published_support_count = support
    self.last_published_support_at = now

  def _published(self) -> tuple[int, float, int, int] | None:
    if self.published_speed_limit_mph:
      return self.published_speed_limit_mph, self.published_confidence, self.published_support_count, self.episode
    return None

  def on_dsp(self) -> bool:
    return self.dsp is not None and self.speed_enabled and not self.is_metric and self.dsp.ready()

  def _observe_on_dsp(self, frame: np.ndarray, now: float) -> tuple[int, float, int, int] | None:
    assert self.dsp is not None
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
      raise ValueError('Expected a nonempty BGR frame')
    assert self._stop_face_filter is not None
    self.stop_detections = ()
    self._stop_face_filter.begin_frame()
    boxes = sorted((box for _, box in sign_reader.distinct(self._find_on_dsp(frame))), key=lambda box: box[0] - box[2])
    boxes = [box for box in boxes[:sign_reader.READ_SIGNS] if box[2] - box[0] >= sign_reader.MIN_WIDTH]
    looks = []
    if boxes:
      kinds, numbers = self.dsp.read(np.concatenate([sign_reader.sign_views(frame, box) for box in boxes]))
      for box, kind, number in zip(boxes, kinds.reshape(len(boxes), 2, -1).mean(1), numbers.reshape(len(boxes), 2, -1).mean(1), strict=True):
        what, doubt = sign_reader.meaning(kind, number)
        if what:
          looks.append(sign_reader.Look(now, what, doubt, box, any(name == 'school' for name, _ in what) and lamp_lit(frame, box)))
    for sign in self.sign_votes.add(looks, now):
      self._sign_confirmed(sign, now)
    return self._published()

  def _find_on_dsp(self, frame: np.ndarray) -> list[tuple[float, tuple[int, int, int, int]]]:
    height, width = frame.shape[:2]
    # the usual region also gives the STOP signs, through the code that has always done it
    try:
      self._collect_detector_classifier_proposals(frame)
    finally:
      self._tiny_candidate = None
      self.net.rgb256 = None
      if self._speed_face_filter is not None:
        self._speed_face_filter.end_frame()
    if not self.on_dsp():
      raise hexagon_signs.DspStopped('stopped in this look')
    assert self.dsp is not None and self.net.speed is not None
    bounds = model.ROI_WINDOWS[-1]['bounds']
    assert isinstance(bounds, tuple)
    areas = [tuple(int(size * part) for size, part in zip((width, height, width, height), area, strict=True))
             for area in (bounds, *sign_reader.AREAS)]
    assert model.cv2 is not None
    rgba = model.cv2.cvtColor(frame, model.cv2.COLOR_BGR2RGBA)  # four channels shrink more than twice as fast as three
    pictures = np.empty((len(areas), hexagon_signs.FINDER_SIZE, hexagon_signs.FINDER_SIZE, 3), np.uint8)
    letterboxes = []
    for i, (left, top, right, bottom) in enumerate(areas):
      size = hexagon_signs.FINDER_SIZE
      if i:
        picture, *letterbox = self._letterbox(rgba[top:bottom, left:right], (size, size), (114, 114, 114, 255))
        model.cv2.cvtColor(picture, model.cv2.COLOR_RGBA2RGB, dst=pictures[i])
      else:  # seen already
        ratio = min(size / (bottom - top), size / (right - left))
        letterbox = [ratio, (size - round((right - left) * ratio)) / 2, (size - round((bottom - top) * ratio)) / 2]
      letterboxes.append(letterbox)
    answers = [self.net.speed, *self.dsp.find_speed(pictures[1:], sign_reader.FIND_CONFIDENCE)]
    return [sign for answer, area, letterbox in zip(answers, areas, letterboxes, strict=True)
            for sign in sign_reader.signs_in(answer, area, letterbox, frame.shape)]

  def _sign_confirmed(self, sign: sign_reader.Confirmed, now: float) -> None:
    published = self.published_speed_limit_mph
    if sign.kind == 'limit':
      if (sign.speed == MINIMUM_PLATE and self.v_ego is not None and self.v_ego >= MINIMUM_PLATE_V and
          (not published or published >= MINIMUM_PLATE_LIMIT)):
        return
      self._school_speed = self._speed_before_school = 0
      self._publish(sign.speed, sign.confidence, sign.looks, now)
    elif sign.kind == 'school' and sign.lamp and self.use_school:  # it only applies while its lamps flash
      if not self._school_speed:
        self._speed_before_school = published
      self._school_speed = sign.speed
      self._publish(sign.speed, sign.confidence, sign.looks, now)
    elif sign.kind == 'end' and self._school_speed:
      self._end_school(sign.confidence, sign.looks, now)

  def _end_school(self, confidence: float, support: int, now: float) -> None:
    speed, self._school_speed, self._speed_before_school = self._speed_before_school, 0, 0
    if speed:
      self._publish(speed, confidence, support, now)
    else:  # nothing is known about the road from here on
      self.published_speed_limit_mph = 0

  def set_use_school(self, use: bool) -> None:
    """Switched off inside a school zone, the limit from before it is back at once."""
    self.use_school = use
    if not use and self.school_zone:
      self._end_school(self.published_confidence, self.published_support_count, self.last_published_support_at)
