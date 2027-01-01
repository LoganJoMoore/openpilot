"""The new sign reader: one look at a sign says what kind it is and which number is on it, and looks are added up.

It was trained from scratch on signs a person has checked one by one, and knows limits, school limits, END SCHOOL ZONE,
MINIMUM plates and everything that is none of these. So unlike plate_reader it needs no rules about brightness, colors or
neighboring plates. It runs on the DSP (hexagon_signs), where a look is cheap enough for more of the picture and more often.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from openpilot.common.constants import CV
from openpilot.starpilot.speed_limits.vision import model
from openpilot.starpilot.speed_limits.vision.hexagon_signs import READER_HEIGHT, READER_WIDTH

NUMBERS = (10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80)
NOT, LIMIT, SCHOOL, END, END_AND_LIMIT, MINIMUM = range(6)
LOWEST = 15

# Where to look besides the finder's usual region on the right: parts of the width and height. On 199 signs of 220 recorded
# minutes these four alone found as many as six areas did, and the two large ones alone lost ten: signs are bigger in small areas.
AREAS = ((.70, .18, 1., .62), (.48, .18, .78, .62), (.22, .18, .52, .62), (0., .18, .30, .62))
FIND_CONFIDENCE = .06
MIN_FOUND = 6, 9
MAX_FOUND_AREA = .18
MAX_TOP = .82
SAME_SIGN = .35    # of the smaller box
MAX_SIGNS = 6      # of one look; the widest READ_SIGNS are read
READ_SIGNS = 3
MIN_WIDTH = 10

KEEP_READ = .25
WINDOW_S = 3.
ENOUGH = 1.5       # certainties added up
ENOUGH_FAR = 1.    # more than that while the sign is narrower than FAR_WIDTH
FAR_WIDTH = 15
TINY_WIDTH, ENOUGH_TINY = 13, 3.3  # a 40 this small was read as 45 three times
SLOW, SLOW_WIDTH, SLOW_LOOKS = 20 * CV.MPH_TO_MS, 20, 3  # a small limit sign stays in view when driving slowly
SLOW_SURE = .75   # of all its looks together: a crosswalk button sign was read as 45, but rarely with certainty
OUTWEIGH = 3.      # times everything that speaks against it
BEST_READ = .85    # at least one look this sure
SURE_READ, SURE_WIDTH = .93, 30  # one look is enough
SEEN = .35         # a look that counts for AGREE_LOOKS
AGREE_LOOKS = 3    # school signs and zone ends are rare in training: many looks that agree replace one sure look
AGREE = {'school': 1.8, 'end': 1.5}
AGREE_OUTWEIGH = 4.
OF_THE_SAME = 1.3  # a number seen as a limit and as a school limit goes to the kind this much ahead
PASSED_WIDTH = 1.4 # earlier looks at a sign this much wider were at the one just passed
BESIDE = 1.2       # widths apart in one look: another plate on the same post


@dataclass(frozen=True)
class Look:
  """One sign in one look. what: ('limit', 65), ('school', 20) or ('end', 0) and how sure."""
  time: float
  what: dict[tuple[str, int], float]
  doubt: float  # that it is any of these
  box: tuple[int, int, int, int]
  lamp: bool = False  # the lamps of a school sign have been flashing, see lamps

  @property
  def width(self) -> int:
    return self.box[2] - self.box[0]

  @property
  def center(self) -> float:
    return (self.box[0] + self.box[2]) / 2


@dataclass(frozen=True)
class Confirmed:
  kind: str
  speed: int
  confidence: float
  looks: int
  lamp: bool  # they are flashing


def meaning(kinds: np.ndarray, numbers: np.ndarray) -> tuple[dict[tuple[str, int], float], float]:
  """The reader's certainties -> what the sign says, and the certainty that it says nothing of the kind."""
  result: dict[tuple[str, int], float] = {}
  number, certainty = NUMBERS[int(numbers.argmax())], float(numbers.max())
  if number >= LOWEST:
    result['limit', number] = float(kinds[LIMIT] + kinds[END_AND_LIMIT]) * certainty
    result['school', number] = float(kinds[SCHOOL]) * certainty
  result['end', 0] = float(kinds[END] + kinds[END_AND_LIMIT])
  return {what: sure for what, sure in result.items() if sure >= KEEP_READ}, float(kinds[NOT] + kinds[MINIMUM])


@dataclass
class Votes:
  recent: deque[Look] = field(default_factory=deque)

  def clear(self) -> None:
    self.recent.clear()

  def add(self, looks: list[Look], now: float, v_ego: float | None = None) -> list[Confirmed]:
    """The signs of one look, widest first -> what is certain now, at most one of each kind."""
    while self.recent and now - self.recent[0].time > WINDOW_S:
      self.recent.popleft()
    latest: dict[tuple[str, int], tuple[float, int]] = {}
    for look in looks:
      if look.what:
        self.recent.append(look)
        for what, sure in look.what.items():
          latest[what] = max(latest.get(what, (0., 0)), (sure, look.width))
    result = []
    for kind in ('limit', 'school', 'end'):
      candidates = [what for what in latest if what[0] == kind]
      if candidates:
        confirmed = self._confirm(max(candidates, key=lambda what: latest[what][0]), latest, now, v_ego)
        if confirmed is not None:
          result.append(confirmed)
    return result

  def _total(self, what) -> float:
    return sum(look.what.get(what, 0.) for look in self.recent)

  def _confirm(self, what, latest, now: float, v_ego: float | None) -> Confirmed | None:
    kind, speed = what
    sure, width = latest[what]
    total = self._total(what)
    twin = ('school' if kind == 'limit' else 'limit', speed) if kind != 'end' else None
    share = self._total(twin) if twin is not None and total >= OF_THE_SAME * self._total(twin) else 0.
    if not share:
      twin = None
    # the box of this sign in each look that saw it well
    own = {look.time: look for look in self.recent if look.what.get(what, 0.) >= .5}

    def another_sign(look: Look) -> bool:
      if look.width > PASSED_WIDTH * width and look.time < now - .05:
        return True
      same = own.get(look.time)
      return same is not None and same is not look and abs(look.center - same.center) > BESIDE * width

    against = sum(.5 * look.doubt for look in self.recent if what in look.what)
    for look in self.recent:
      if not another_sign(look):
        weight = min(1., look.width / width) ** 2
        against += weight * sum(value for other, value in look.what.items()
                                if other not in (what, twin) and {other[0], kind} != {'limit', 'end'})  # one sign can say both
    best = max(look.what.get(what, 0.) + (look.what.get(twin, 0.) if twin else 0.) for look in self.recent)
    looks = sum(look.what.get(what, 0.) >= SEEN for look in self.recent)
    agree = kind in AGREE and looks >= AGREE_LOOKS and total >= AGREE[kind] and total >= AGREE_OUTWEIGH * against
    widest = max(look.width for look in self.recent if what in look.what)
    if kind == 'limit':
      slow = widest < SLOW_WIDTH and v_ego is not None and v_ego < SLOW
      average = total / sum(what in look.what for look in self.recent)
      if (widest < TINY_WIDTH and total < ENOUGH_TINY) or (slow and (looks < SLOW_LOOKS or average < SLOW_SURE)):
        return None
    near = widest >= FAR_WIDTH
    enough = total + .5 * share >= ENOUGH + (0. if near else ENOUGH_FAR)
    if total < OUTWEIGH * against or not (best >= BEST_READ or agree) or not (enough or (sure >= SURE_READ and width >= SURE_WIDTH)):
      return None
    return Confirmed(kind, speed, min(best, .95), looks, any(look.lamp for look in self.recent if what in look.what))


def signs_in(outputs: np.ndarray, area, letterbox, frame_shape) -> list[tuple[float, tuple[int, int, int, int]]]:
  """The finder's answer for one area (pixels: left, top, right, bottom) -> boxes in the whole picture."""
  height, width = frame_shape[:2]
  left, top, right, bottom = area
  ratio, pad_width, pad_height = letterbox
  found = []
  for index in np.flatnonzero(outputs[0, 4] >= FIND_CONFIDENCE):
    x, y, w, h, confidence = (float(v) for v in outputs[0, :, index])
    x1 = int(max((x - w / 2 - pad_width) / ratio, 0) + left)
    y1 = int(max((y - h / 2 - pad_height) / ratio, 0) + top)
    x2 = int(min((x + w / 2 - pad_width) / ratio, right - left) + left)
    y2 = int(min((y + h / 2 - pad_height) / ratio, bottom - top) + top)
    cut = (x2 >= right - 2 and right < width - 2) or (x1 <= left + 2 and left > 2)  # another area has all of it
    if (x2 - x1 >= MIN_FOUND[0] and y2 - y1 >= MIN_FOUND[1] and not cut and y1 < MAX_TOP * height and
        (x2 - x1) * (y2 - y1) < MAX_FOUND_AREA * width * height):
      found.append((confidence, (x1, y1, x2, y2)))
  return found


def distinct(found) -> list[tuple[float, tuple[int, int, int, int]]]:
  """The surest box of each sign."""
  kept: list[tuple[float, tuple[int, int, int, int]]] = []
  for confidence, box in sorted(found, reverse=True):
    size = (box[2] - box[0]) * (box[3] - box[1])
    for _, other in kept:
      w, h = min(box[2], other[2]) - max(box[0], other[0]), min(box[3], other[3]) - max(box[1], other[1])
      if w > 0 and h > 0 and w * h > SAME_SIGN * min(size, (other[2] - other[0]) * (other[3] - other[1])):
        break
    else:
      kept.append((confidence, box))
      if len(kept) == MAX_SIGNS:
        break
  return kept


def sign_views(frame: np.ndarray, box) -> np.ndarray:
  """The two pictures the reader gets of a sign, with half a sign above and below: as found, and a little lower and wider.
  Made the way the training pictures were: small signs are enlarged smoothly first."""
  cv2 = model.cv2
  assert cv2 is not None
  x1, y1, x2, y2 = box
  w, h = x2 - x1, y2 - y1
  left, top = max(0, x1 - w), max(0, int(y1 - .6 * h))
  piece = frame[top:int(y2 + .6 * h), left:x2 + w]
  scale = min(60 / h, 176 / max(piece.shape[:2])) if h < 60 else min(1., 176 / max(piece.shape[:2]))
  if abs(scale - 1) > .01:
    size = max(1, round(piece.shape[1] * scale)), max(1, round(piece.shape[0] * scale))
    piece = cv2.resize(piece, size, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
  piece = cv2.cvtColor(piece, cv2.COLOR_BGR2RGB)
  views = []
  for a, b, c, d in ((0., 0., 0., 0.), (-.03, .01, .03, .07)):
    l, t = (x1 + a * w - left) * scale, (y1 + b * h - top) * scale
    r, e = (x2 + c * w - left) * scale, (y2 + d * h - top) * scale
    half_width = max(.57 * (r - l), .98 * (e - t) * READER_WIDTH / READER_HEIGHT)
    step = 2 * half_width / READER_WIDTH
    x0, y0 = (l + r) / 2 - half_width, (t + e) / 2 - step * READER_HEIGHT / 2
    place = np.float32(((step, 0, x0 + .5 * step - .5), (0, step, y0 + .5 * step - .5)))
    views.append(cv2.warpAffine(piece, place, (READER_WIDTH, READER_HEIGHT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0))
  return np.stack(views)
