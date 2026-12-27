"""Speed limit plates read by agreement between crops, with color tests that hold in shade.

The frozen core admits a plate only when part of it is bright, colorless white. This camera
shows shaded plates as dim blue-gray, so clear numbers were read and then thrown away. Here the
number reader decides (most crops of one plate must agree) and the rest rules out look-alikes:
yellow exit speeds, highway markers on green boards, and MINIMUM plates under a speed limit.
At night headlights turn white plates tan and blur makes a 75 look like a 70, so color is judged
by its strength and the reads must be nearly certain.

Two number readers: after dark one trained on this camera's own night signs reads the plates. By day it
only has to agree with the first reader, which on its own takes a highway number for a limit.
"""
from __future__ import annotations

import math
import time

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from openpilot.starpilot.speed_limits.vision import model
from openpilot.starpilot.speed_limits.vision.traffic_signs import TrafficSignModelCore, feedback_panel_region, left_panel_region

CROPS = ((0., 0., 0., 0.), (.10, .06, .10, .12), (0., 0., .18, .18), (.05, .05, .05, .05))
MIN_CONFIDENCE = .06
MAX_PLATES = 3
MIN_SIZE = (14, 18)
ASPECT = (.40, 1.)           # width / height
STACK_ASPECT = (.28, .62)    # one box around a limit and the MINIMUM plate below it
STRADDLE = (-.30, .20)       # part of the box height: a number here belongs to a plate the box cuts through
NEIGHBOR_SHIFTS = (.92, 1.02, 1.14)  # plate heights up or down to a stacked plate
VALUES = frozenset(range(15, 85, 5))
CROP_READ = .60              # one crop's certainty to count as a vote
VOTES = 3                    # of the four crops
SMALL_WIDTH = 24             # far plates: a 75 can still look like a 70
SMALL_READ = .92
STRONG_WIDTH = 26
STRONG_READ = .90            # all four crops: one look is enough
MAX_YELLOW = .40
MAX_GREEN = .10
MIN_CONTRAST = 18
NIGHT_BRIGHTNESS = 45.       # median of the frame above the hood; daylight is 60 and up
DUSK_BRIGHTNESS = 115.       # headlights turn a white plate tan while the sky is still bright
DUSK_SATURATION = 150        # a real yellow sign is mostly above this
DUSK_READ = .85              # the night reader knows yellow signs; every read above this was a limit
NIGHT_YELLOW_SATURATION = 175  # a dim exit speed and a dim tan limit overlap above this: the night reader must be sure
NIGHT_WIDTH = 18
NIGHT_READ = .80            # two looks must agree; the night reader is never more than about .97 sure
NIGHT_FAINT_READ = .65       # washed out or shaken: three looks must agree and none may differ
NIGHT_SURE_READ = .95        # one look is enough
NIGHT_SURE_WIDTH = 20
NIGHT_SECOND_LOOK = frozenset((60, 70))  # a blurred 80 passes for a 60 and a glaring 75 for a 70
NIGHT_DOUBTFUL = 60          # a blurred 65 on red posts or a blurred 80 reads as this
NIGHT_CERTAIN_READ = .80    # every crop: light below the plate is then a post, a taillight or its MINIMUM plate
SAME_PLATE = .6
AGREE_S = 3.
FAINT_LOOKS = 3
NEXT_SIGN_WIDTH = .7         # a plate only grows on approach: another number this much smaller is the next sign
MAX_CONFIRM_LOOKS = 3        # looks in a row without a rest to confirm a number
MAX_MINIMUM_PLATE = 60
MINIMUM_PLATE = 40           # "MINIMUM SPEED 40" below or beside a freeway limit
MINIMUM_PLATE_V = 25.5       # m/s; at this speed a 40 is not a new limit
MINIMUM_PLATE_LIMIT = 55
SCHOOL_VALUES = frozenset((15, 20, 25))
SCHOOL_ASPECT = .68          # SCHOOL / SPEED LIMIT 25 / WHEN FLASHING is twice as tall as wide
NIGHT_MODEL = 'speed_limit_us_night_numbers.onnx'
NIGHT_MODEL_SHA256 = '5edf4cb342926051466c6af1c51ae1a9bfb9e63f322c89328cac216c32792e7f'
NIGHT_NOT_A_LIMIT = .85      # the night reader's own "this is no speed limit"
SECOND_OPINION = .90         # by day the night reader must see the same number this clearly in one crop
VIEW_CONFIDENCE = .12        # a possible plate: worth looking again soon
VIEW_MAX_S = 6.              # but not for as long as the car sits in front of it
VIEW_MAX_DARK_S = 20.        # moving after dark: in a work zone one sign follows the other
MOVING_V = 5.                # m/s


@dataclass(frozen=True)
class PlateRead:
  speed: int
  confidence: float
  strong: bool
  box: tuple[int, int, int, int]
  faint: bool = False  # at night, below NIGHT_READ


@dataclass(frozen=True)
class PlateColors:
  yellow: float      # share of the lit plate
  saturation: float  # of the lit plate
  hue: float
  green: float       # in or around the plate
  contrast: float

  def tan(self) -> bool:
    """Yellow by the daylight rule, but no more than headlights on a white plate at dusk."""
    return self.yellow > MAX_YELLOW and self.saturation < DUSK_SATURATION and self.green <= MAX_GREEN and self.contrast >= MIN_CONTRAST

  def amber(self) -> bool:
    """At night: too yellow to tell by color, but nothing else is wrong with it."""
    return self.look_alike(True) and self.green <= MAX_GREEN and self.contrast >= MIN_CONTRAST

  def look_alike(self, night: bool) -> bool:
    yellow = (self.saturation >= NIGHT_YELLOW_SATURATION and 5 <= self.hue <= 35) if night else self.yellow > MAX_YELLOW
    return yellow or self.green > MAX_GREEN or self.contrast < MIN_CONTRAST


def plate_colors(image, box) -> PlateColors:
  """Measured relative to the plate's own brightness, so shade does not matter."""
  cv2 = model.cv2
  assert cv2 is not None
  x1, y1, x2, y2 = box
  w, h = x2 - x1, y2 - y1
  left, top = max(0, int(x1 - .3 * w)), max(0, int(y1 - .25 * h))
  hsv = cv2.cvtColor(image[top:int(y2 + .25 * h), left:int(x2 + .3 * w)], cv2.COLOR_BGR2HSV)
  bx, by = x1 - left, y1 - top
  face = hsv[by + int(.2 * h):by + h - int(.12 * h), bx + int(.15 * w):bx + w - int(.15 * w)].reshape(-1, 3)
  if not len(face):
    return PlateColors(1., 255., 20., 1., 0.)
  value = face[:, 2]
  lit = face[value >= np.percentile(value, 45)]
  yellow = float(((lit[:, 0] >= 8) & (lit[:, 0] <= 42) & (lit[:, 1] >= 45)).mean())
  inside = float(((lit[:, 0] >= 60) & (lit[:, 0] <= 97) & (lit[:, 1] >= 100)).mean())
  around = np.ones(hsv.shape[:2], bool)
  around[by:by + h, bx:bx + w] = False
  ring = hsv[around]
  green = float(((ring[:, 0] >= 60) & (ring[:, 0] <= 97) & (ring[:, 1] >= 100)).mean()) if len(ring) else 0.
  return PlateColors(yellow, float(np.median(lit[:, 1])), float(np.median(lit[:, 0])), max(green, inside),
                     float(np.percentile(value, 92) - np.percentile(value, 8)))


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


def agreed_speed(reads) -> int:
  """The number most crops of one plate agree on, or 0."""
  votes = Counter(speed for speed, certainty in reads if certainty >= CROP_READ)
  speed, count = votes.most_common(1)[0] if votes else (0, 0)
  return speed if speed in VALUES and count >= VOTES else 0


def judge(reads, box, *, night=False, above=(), below=(), lit=(False, False)) -> PlateRead | None:
  """`reads` holds one (speed, certainty) per crop, `above` and `below` those of the neighbor positions,
  `lit` whether a headlit plate is there."""
  width = box[2] - box[0]
  if night and width < NIGHT_WIDTH:
    return None
  speed = agreed_speed(reads)
  if not speed:
    return None
  count = sum(s == speed and c >= CROP_READ for s, c in reads)
  certainty = float(np.mean([c for s, c in reads if s == speed]))
  # A limit is always higher than the MINIMUM plate hanging below it.
  if any(s >= speed and s in VALUES and c >= CROP_READ for s, c in below):
    return None
  worst = min(c for _, c in reads) if count == len(CROPS) else 0.
  certain = worst >= NIGHT_CERTAIN_READ and speed != NIGHT_DOUBTFUL
  if lit[1] and not certain and not any(s < speed and s in VALUES and c >= CROP_READ for s, c in below):
    return None
  upper = max(above, key=lambda r: r[1], default=(0, 0.))
  stacked = upper[0] in VALUES and upper[0] > speed and upper[1] >= CROP_READ
  if stacked:
    speed, certainty = upper
  elif lit[0]:
    return None
  if certainty < (NIGHT_FAINT_READ if night else SMALL_READ if width < SMALL_WIDTH else 0.) or (night and not stacked and count < len(CROPS)):
    return None
  strong = (not stacked and count == len(CROPS) and certainty >= (NIGHT_SURE_READ if night else STRONG_READ) and
            width >= (NIGHT_SURE_WIDTH if night else STRONG_WIDTH) and not (night and speed in NIGHT_SECOND_LOOK))
  return PlateRead(speed, min(certainty, .95), strong, box, night and certainty < NIGHT_READ)


def overlap(a, b):
  return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def best_read(reads: list[PlateRead]) -> PlateRead | None:
  """The upper of two stacked plates is the limit; otherwise the nearest plate."""
  kept = []
  for r in reads:
    cx, h = (r.box[0] + r.box[2]) / 2, r.box[3] - r.box[1]
    under = any(o is not r and o.speed > r.speed and o.box[0] <= cx <= o.box[2] and
                abs(r.box[1] - o.box[3]) <= .4 * h for o in reads)
    if not under:
      kept.append(r)
  return max(kept, key=lambda r: (r.box[2] - r.box[0]) * r.confidence, default=None)


class PlateVotes:
  """One clear look, two agreeing looks, or three faint ones that nothing speaks against make a limit."""

  def __init__(self):
    self.recent: deque[tuple[float, PlateRead]] = deque()

  def clear(self):
    self.recent.clear()

  def add(self, read: PlateRead, now: float, published: int, v_ego: float | None) -> tuple[int, float, int] | None:
    if (read.speed == MINIMUM_PLATE and v_ego is not None and v_ego >= MINIMUM_PLATE_V and
        (not published or published >= MINIMUM_PLATE_LIMIT)):
      return None
    while self.recent and now - self.recent[0][0] > AGREE_S:
      self.recent.popleft()
    if self.recent:
      last = self.recent[-1][1]
      if read.speed != last.speed and read.box[2] - read.box[0] < NEXT_SIGN_WIDTH * (last.box[2] - last.box[0]):
        self.recent.clear()  # the looks at the sign just passed say nothing about this one
    self.recent.append((now, read))
    everything = [r for _, r in self.recent]
    same = [r for r in everything if r.speed == read.speed]
    if len(same) >= FAINT_LOOKS and len(same) == len(everything):
      return read.speed, max(r.confidence for r in same), len(same)
    if read.faint:
      return None
    clear = [r for r in everything if not r.faint]
    same = [r for r in clear if r.speed == read.speed]
    if len(same) * 2 <= len(clear):
      return None  # looks at the same sign disagree
    if read.strong or len(same) >= 2:
      return read.speed, max(r.confidence for r in same), len(same)
    return None


class PlateReaderCore(TrafficSignModelCore):
  """The shared detector and number reader, with plate agreement instead of brightness gates."""

  night_net = None
  dark = False  # night or dusk at the last look: signs are readable for a second or two only

  def __init__(self, *, is_metric: bool, speed_enabled: bool = True):
    self.v_ego: float | None = None
    self.votes = PlateVotes()
    self._read: PlateRead | None = None
    self._in_view = False
    self._view_since = self._viewed_at = 0.
    self._confirm_looks = 0
    self.confirming = False  # a new number was read and waits for a second look
    super().__init__(is_metric=is_metric, speed_enabled=speed_enabled)
    self.night_net = self._load_night_net() if speed_enabled else None

  def reset(self) -> None:
    super().reset()
    self.votes.clear()
    self._read = None
    self._in_view = False
    self._view_since = self._viewed_at = 0.
    self._confirm_looks = 0
    self.confirming = False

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

  def _read_crop(self, crop, night: bool = False) -> tuple[int, float]:
    if min(crop.shape[:2]) < 6:
      return 0, 0.
    if not night or self.night_net is None:
      return self._classify_speed_limit_from_model(crop) or (0, 0.)
    scores = self._night_scores(crop)
    best = int(np.argmax(scores[:-1]))
    if scores[-1] >= max(scores[best], NIGHT_NOT_A_LIMIT):
      return 0, 0.
    return int(model.US_CLASSIFIER_SPEED_VALUES[best]), float(scores[best])

  def _second_opinion(self, crops, speed: int) -> bool:
    """By day: does the night reader see the same number on this plate?"""
    if self.night_net is None:
      return True
    index = model.US_CLASSIFIER_SPEED_VALUES.index(speed)
    return any(min(crop.shape[:2]) >= 6 and self._night_scores(crop)[index] >= SECOND_OPINION for crop in crops)

  def _read_plate(self, frame, box, night: bool) -> PlateRead | None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crops = [frame[max(0, int(y1 - h * top)):min(height, int(y2 + h * bottom)),
                   max(0, int(x1 - w * left)):min(width, int(x2 + w * right))] for left, top, right, bottom in CROPS]
    reads: list[tuple[int, float]] = []
    for crop in crops:
      reads.append(self._read_crop(crop, night))
      if sum(certainty < CROP_READ for _, certainty in reads) > len(CROPS) - VOTES:
        return None
    speed = agreed_speed(reads)
    if not speed or (not night and judge(reads, box) is None):
      return None

    def neighbor_crops(direction):
      for shift in NEIGHBOR_SHIFTS:
        top, bottom = int(y1 + direction * shift * h), int(y2 + direction * shift * h)
        if top >= -.2 * h and bottom <= height:
          yield frame[max(0, top):bottom, max(0, x1):x2]

    def neighbors(direction):
      return tuple(self._read_crop(crop, night) for crop in neighbor_crops(direction))
    # A MINIMUM plate is 60 or less, and daylight reads need no check from below.
    above = neighbors(-1) if speed <= MAX_MINIMUM_PLATE else ()
    below = neighbors(1) if night and speed <= MAX_MINIMUM_PLATE else ()
    lit = lit_neighbors(frame, box) if night and speed <= MAX_MINIMUM_PLATE else (False, False)
    if night and speed < MINIMUM_PLATE:  # never a MINIMUM plate, and the night reader sees a 35 in plain darkness
      above, below = above if lit[0] else (), below if lit[1] else ()
    if night and speed == NIGHT_DOUBTFUL:  # a glaring 65 on red posts passes for a 60: any light below is a doubt
      lit = lit[0], lit_neighbors(np.repeat(frame.max(2, keepdims=True), 3, 2), box)[1]
    read = judge(reads, box, night=night, above=above, below=below, lit=lit)
    if read is not None and read.speed == speed and MINIMUM_PLATE <= speed <= MAX_MINIMUM_PLATE:
      # A box around a MINIMUM plate and half of the limit above it finds nothing one box height up.
      top, bottom = (int(y1 + part * h) for part in STRADDLE)
      upper, certainty = self._read_crop(frame[max(0, top):bottom, max(0, x1):x2], night)
      if upper in VALUES and upper > speed and certainty >= CROP_READ:
        return None
    if read is not None and not night and not self._second_opinion(crops if read.speed == speed else neighbor_crops(-1), read.speed):
      return None
    return read

  def _tan_at_dusk(self, frame, box, night: bool) -> bool:
    """Too yellow for the color rule, but it could still be a white plate in headlights."""
    colors = plate_colors(frame, box)
    return self.dark and self.night_net is not None and (colors.amber() if night else colors.tan())

  def _read_at_dusk(self, frame, box) -> PlateRead | None:
    """By color this could be a yellow sign, so only the night reader counts: it was trained to tell them apart."""
    read = self._read_plate(frame, box, True)
    return read if read is not None and read.confidence >= DUSK_READ else None

  def _read_plates(self, frame, proposals) -> PlateRead | None:
    brightness = float(np.median(frame[:int(.66 * frame.shape[0]):8, ::8]))
    night = brightness < NIGHT_BRIGHTNESS
    self.dark = brightness < DUSK_BRIGHTNESS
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
      read = None
      # At night a tall box is two glowing plates; by day it can also be one tall plate.
      whole = ASPECT[0] <= w / h <= ASPECT[1] and not (night and w / h <= STACK_ASPECT[1])
      dusk = self._tan_at_dusk(frame, box, night)
      if whole and (dusk or not plate_colors(frame, box).look_alike(night)):
        self._in_view |= confidence >= VIEW_CONFIDENCE
        read = self._read_at_dusk(frame, box) if dusk else self._read_plate(frame, box, night)
        if read is not None and read.speed in SCHOOL_VALUES and w / h <= SCHOOL_ASPECT and not lamp_lit(frame, box):
          continue
      if read is None and STACK_ASPECT[0] <= w / h <= STACK_ASPECT[1]:
        upper = (x1, y1, x2, y1 + h // 2)
        dusk = self._tan_at_dusk(frame, upper, night)
        if dusk or not plate_colors(frame, upper).look_alike(night):
          self._in_view |= confidence >= VIEW_CONFIDENCE
          read = self._read_at_dusk(frame, upper) if dusk else self._read_plate(frame, upper, night)
          if read is not None and read.speed in SCHOOL_VALUES:
            continue
      if read is not None:
        found.append(read)
    return best_read(found)

  def _detect_sign_from_detector_classifier(self, frame_bgr, *, proposals=None):
    if self.is_metric:
      return super()._detect_sign_from_detector_classifier(frame_bgr, proposals=proposals)
    self._read = self._read_plates(frame_bgr, self._collect_detector_classifier_proposals(frame_bgr)
                                   if proposals is None else proposals)
    if self._read is None and proposals is None and self.net is not None:
      feedback = feedback_panel_region(frame_bgr)
      region = feedback[0] if feedback is not None else left_panel_region(frame_bgr)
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
        self._read = self._read_plates(frame_bgr, sorted(extra, reverse=True)[:model.MODEL_PROPOSAL_MAX_COUNT])
    return None if self._read is None else model.Detection(self._read.speed, self._read.confidence, self._read.strong)

  def observe(self, frame_bgr: np.ndarray, *, now: float) -> tuple[int, float, int, int] | None:
    if self.is_metric:
      return super().observe(frame_bgr, now=now)
    if not math.isfinite(now) or now <= 0:
      raise ValueError("Invalid observation time")
    self._read, self._in_view = None, False
    self.infer(frame_bgr)
    if self._in_view:
      # The producer looks again sooner while this is recent.
      if now - self._viewed_at > AGREE_S:
        self._view_since = now
      self._viewed_at = now
      moving = self.v_ego is not None and self.v_ego >= MOVING_V
      if now - self._view_since <= (VIEW_MAX_DARK_S if self.dark and moving else VIEW_MAX_S):
        self.last_detection_at = now
    confirmed = None if self._read is None else self.votes.add(self._read, now, self.published_speed_limit_mph, self.v_ego)
    waiting = self._read is not None and confirmed is None and self._read.speed != self.published_speed_limit_mph
    self._confirm_looks = self._confirm_looks + 1 if waiting else 0
    self.confirming = 0 < self._confirm_looks <= MAX_CONFIRM_LOOKS
    if confirmed is not None:
      speed, confidence, support = confirmed
      if speed != self.published_speed_limit_mph:
        self.previous_published_speed_limit_mph = self.published_speed_limit_mph
        self.published_speed_limit_mph = speed
        self.last_publish_change_at = now
        self.episode += 1
      self.published_confidence = confidence
      self.published_support_count = support
      self.last_published_support_at = now
    if self.published_speed_limit_mph:
      return self.published_speed_limit_mph, self.published_confidence, self.published_support_count, self.episode
    return None
