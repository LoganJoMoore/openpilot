"""Are the lamps of a school sign flashing? One look shows a glowing lens, two looks show it going on or off.

Sun on the yellow housing of a lamp that is off is as bright as a lit lens, so a lens has to outshine what is around it on
every side and be a deeper amber than paint. Dim or brief flashes do not reach that, but paint never blinks: the same spot
amber in one look and dark in the next, while its surroundings stay as they were, is a lamp too.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from openpilot.starpilot.speed_limits.vision import model

SCALE = 32  # lamps are measured with the plate this many pixels wide
SIDE, ABOVE, BELOW = .6, 1.45, 1.1  # how far from the plate they hang, in plate widths
MARGIN = 10
BORDER = 15             # as far as the largest ring reaches
MIN_PLATE = 4
MIN_GLOW = 50
RADII = (4, 5, 6.5, 8)
BLINK_RADII = 2  # only the smaller ones: a large disc also fits on housings and buildings

OUTSHINES = 45   # how much a lit lens outshines its surroundings, 0 to 255
SURELY = 75      # sunlit housings reach 67
LENS_HUE = 17.5  # a lit lens is orange, a housing is yellow (19 to 22)
SATURATION = .75

BLINK_S = .21           # views further apart are not compared
VIEWS = 4               # of one sign, kept to compare with
BLINK = 35              # how much less amber it is afterwards
DISTINCT = 15, 10       # how much its amber and its light stand out while it is on
REDDEST = 11            # brake lights are redder
ORANGE = 16.8, .56      # up to this hue it has to be this saturated
YELLOW = 24.5, .72
WENT_DARK = .6          # of its light: a housing in the sun stays bright
HOUSING_HUE, WENT_DARKER = 19, .5  # as yellow as a housing: that much darker
SAME_AROUND = 35        # the surroundings changed more than this: something else came into view
MOVED = 7               # pixels at SCALE the lens may seem to move

WINDOW_S = 3.           # evidence older than this is forgotten
SAME_PLACE = 6          # pixels at SCALE
BACK_S = .2             # how far to go back from the first look at a sign
GONE_S = .5             # a sign not seen for this long is another sign
NEEDED = 2              # views that saw it blink or lit, at least one of them a blink
ALIKE, SEARCH = .6, .6  # to find a plate again: how alike, and how many widths it may be off
NIGHT = 30              # how bright the surroundings are. Other lights pass behind a sign then, mostly low and faint
NIGHT_LIGHT, NIGHT_BELOW = 130, .9
RED_HUE, RED_GLOW = 8, 60  # around a lens: these are the tail lamps of a car


def _rings(radius):
  """Averages over a disc and over the eight parts of a ring around it."""
  n = int(np.ceil(1.8 * radius))
  y, x = np.mgrid[-n:n + 1, -n:n + 1]
  far, angle = np.hypot(x, y), np.arctan2(y, x)
  masks = [far <= .75 * radius]
  for part in range(8):
    turn = np.abs((angle - part * np.pi / 4 + np.pi) % (2 * np.pi) - np.pi)
    masks.append((far >= 1.4 * radius) & (far <= 1.8 * radius) & (turn <= np.pi / 8 + .01))
  pieces = []  # each without the empty part around it, and where it belongs: far less to add up
  for mask in masks:
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    piece = mask[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1].astype(np.float32)
    pieces.append((piece / piece.sum(), int(rows[0]), int(columns[0])))
  whole = np.sum([mask / mask.sum() for mask in masks[1:]], 0).astype(np.float32) / 8
  return n, pieces, (whole, 0, 0)


RINGS = [_rings(radius) for radius in RADII]


@dataclass(frozen=True)
class Spots:
  """For every place near the plate, as if a lens of one size were there. Only glow is known where nothing is amber enough to be one."""
  glow: np.ndarray        # how amber
  light: np.ndarray       # how bright
  glow_over: np.ndarray   # both, compared with the brightest side of the surroundings
  light_over: np.ndarray
  hue: np.ndarray
  other: np.ndarray       # a light of something else: red next to it, or faint at night
  value: np.ndarray
  ring: tuple

  @cached_property
  def around(self) -> np.ndarray:
    """How bright the surroundings are."""
    return _average(self.value, *self.ring)

  @cached_property
  def may_blink(self) -> np.ndarray:
    return (~self.other & (self.glow >= BLINK) & (self.glow_over >= DISTINCT[0]) & (self.light_over >= DISTINCT[1]) &
            (self.hue >= REDDEST) & (_deeper(self, ORANGE) | _deeper(self, YELLOW)))


Place = tuple[int, int, int]  # above or below the plate, and where


@dataclass(frozen=True)
class View:
  time: float
  box: tuple[int, int, int, int]
  sides: tuple[tuple[np.ndarray, list[Spots]], ...]  # above and below the plate; what is inside the picture

  @property
  def lit(self) -> list[Place]:
    found = []
    for side, (inside, sizes) in enumerate(self.sides):
      for spot in sizes:
        over = np.minimum(spot.glow_over, spot.light_over)
        deep = (spot.hue <= LENS_HUE) | (spot.glow >= SATURATION * spot.light) | (over >= SURELY)
        found += _best(side, over, inside & ~spot.other & (spot.hue >= REDDEST) & (spot.glow >= MIN_GLOW) & (over >= OUTSHINES) & deep)
    return found


def _best(side: int, how_much: np.ndarray, where: np.ndarray) -> list[Place]:
  if not where.any():
    return []
  y, x = np.unravel_index(np.argmax(np.where(where, how_much, -np.inf)), where.shape)
  return [(side, int(x), int(y))]


def _average(pixels: np.ndarray, piece, n: int) -> np.ndarray:
  """Of the pixels a piece of a ring covers, for every place; pixels have BORDER more on every side."""
  where, row, column = piece
  top, left = BORDER - n + row, BORDER - n + column
  height, width = pixels.shape[0] - 2 * BORDER, pixels.shape[1] - 2 * BORDER
  return model.cv2.filter2D(pixels, -1, where, anchor=(0, 0))[top:top + height, left:left + width]


def see(image: np.ndarray, box, now: float = 0.) -> View | None:
  cv2 = model.cv2
  assert cv2 is not None
  x1, y1, x2, y2 = (int(round(float(value))) for value in box)
  w = x2 - x1
  if w < MIN_PLATE:
    return None
  scale = SCALE / w
  left, right = max(0, int(x1 - (SIDE + .4) * w)), int(x2 + (SIDE + .4) * w)
  sides = []
  for top, tall in ((y1 - ABOVE * w, ABOVE), (y2, BELOW)):
    first, last = max(0, int(top - .4 * w)), max(0, int(top + (tall + .4) * w))
    area = image[first:last, left:right]
    if min(area.shape[:2]) < 4:
      continue
    size = round((1 + 2 * SIDE) * SCALE) + 2 * MARGIN, round(tall * SCALE) + 2 * MARGIN
    place = np.array([[scale, 0, MARGIN - (x1 - SIDE * w - left) * scale], [0, scale, MARGIN - (top - first) * scale]], np.float32)
    if scale < .8:
      area = cv2.GaussianBlur(area, (0, 0), .5 / scale)
    pixels = cv2.warpAffine(area, place, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.warpAffine(np.ones(area.shape[:2], np.uint8), place, size, flags=cv2.INTER_NEAREST)
    inside = cv2.erode(inside, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE) > 0
    inside[:MARGIN] = inside[-MARGIN:] = inside[:, :MARGIN] = inside[:, -MARGIN:] = False  # a ring may reach into this
    blue, green, red = cv2.split(pixels.astype(np.float32))
    value = np.maximum(np.maximum(blue, green), red)
    amber = np.where((red >= green) & (green >= blue - 15), red - blue, 0).astype(np.float32)
    red_light = ((amber >= RED_GLOW) & (30 * (green - blue) < RED_HUE * amber)).astype(np.float32)
    night = float(np.median(value)) < NIGHT
    if night and sides:
      inside[MARGIN + round(NIGHT_BELOW * SCALE):] = False
    wide = cv2.copyMakeBorder(cv2.merge((amber, value, green - blue, red_light)), BORDER, BORDER, BORDER, BORDER, cv2.BORDER_REPLICATE)
    wide_amber, wide_value = wide[..., 0].copy(), wide[..., 1].copy()
    sizes = []
    for i, (n, (disc, *ring), whole_ring) in enumerate(RINGS):
      blinks = i < BLINK_RADII
      glow = _average(wide_amber, disc, n)
      light = _average(wide_value, disc, n) if blinks else np.zeros_like(glow)
      glow_over, light_over, hue = np.full_like(glow, -255), np.full_like(glow, -255), np.zeros_like(glow)
      other = np.ones(glow.shape, bool)
      lens = inside & (glow >= (BLINK if blinks else MIN_GLOW))
      rows, columns = np.flatnonzero(lens.any(1)), np.flatnonzero(lens.any(0))
      if len(rows):  # everything else only around what may be a lens: mostly nothing, or a small part
        part = slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)
        near = wide[part[0].start:part[0].stop + 2 * BORDER, part[1].start:part[1].stop + 2 * BORDER]
        _, light[part], yellow, _ = cv2.split(_average(near, disc, n))
        most = np.max([_average(near, piece, n) for piece in ring], 0)
        glow_over[part], light_over[part] = glow[part] - most[..., 0], light[part] - most[..., 1]
        hue[part] = 30 * yellow / np.maximum(1, glow[part])
        other[part] = (most[..., 3] >= .5) | (night & (light[part] < NIGHT_LIGHT))
      sizes.append(Spots(glow, light, glow_over, light_over, hue, other, wide_value, (whole_ring, n)))
    sides.append((inside, sizes))
  return View(now, (x1, y1, x2, y2), tuple(sides)) if len(sides) == 2 else None


def same_sign(view: View, other: View) -> bool:
  width, was = view.box[2] - view.box[0], other.box[2] - other.box[0]
  apart = np.hypot(*((view.box[i] + view.box[i + 2] - other.box[i] - other.box[i + 2]) / 2 for i in (0, 1)))
  return 0 < abs(view.time - other.time) <= BLINK_S and .67 <= width / was <= 1.5 and apart <= 2.5 * max(width, was)


def _deeper(spot: Spots, color: tuple[float, float]) -> np.ndarray:
  return (spot.hue <= color[0]) & (spot.glow >= color[1] * spot.light)


def _went_out(on: View, off: View) -> list[Place]:
  cv2 = model.cv2
  assert cv2 is not None
  near = np.ones((MOVED, MOVED), np.uint8)
  found = []
  for side, ((inside, sizes), (was_inside, others)) in enumerate(zip(on.sides, off.sides, strict=True)):
    for spot, other in zip(sizes[:BLINK_RADII], others[:BLINK_RADII], strict=True):
      if not (inside & was_inside & spot.may_blink).any():
        continue
      less = spot.glow - cv2.dilate(other.glow, near)
      dark = np.where(spot.hue < HOUSING_HUE, WENT_DARK, WENT_DARKER) * spot.light
      went_out = inside & was_inside & spot.may_blink & (less >= BLINK) & (other.light <= dark)
      if went_out.any():
        went_out &= np.abs(spot.around - other.around) < SAME_AROUND
      found += _best(side, less, went_out)
  return found


def _at(place: Place, places: list[Place]) -> bool:
  return any(place[0] == side and abs(place[1] - x) <= SAME_PLACE and abs(place[2] - y) <= SAME_PLACE for side, x, y in places)


class Track:
  """The lamps of one sign over time."""

  def __init__(self) -> None:
    self.views: deque[View] = deque(maxlen=VIEWS)
    self.seen: deque[tuple[float, list[Place], list[Place]]] = deque()  # time, where it blinked, where it was lit
    self.boxes: deque[tuple[float, np.ndarray]] = deque(maxlen=1)

  def add(self, view: View) -> None:
    blinked = [place for before in self.views if same_sign(view, before)
               for place in _went_out(view, before) + _went_out(before, view)]
    self.views.append(view)
    self.seen.append((view.time, blinked, view.lit))
    while view.time - self.seen[0][0] > WINDOW_S:
      self.seen.popleft()

  def flashing(self, now: float) -> bool:
    recent = [(blinked, lit) for time, blinked, lit in self.seen if now - time <= WINDOW_S]
    for place in {place for blinked, _ in recent for place in blinked}:  # a lamp stays where it is, what passes behind it does not
      blinks = sum(_at(place, blinked) for blinked, _ in recent)
      if blinks + sum(_at(place, lit) for _, lit in recent) >= NEEDED:
        return True
    return False


class Watch:
  """Follows the school signs in view."""

  def __init__(self) -> None:
    self.tracks: list[Track] = []

  def clear(self) -> None:
    self.tracks.clear()

  def look(self, image: np.ndarray, box, now: float, earlier: Sequence[tuple[float, Callable[[int, int], np.ndarray | None]]] = ()) -> bool:
    """A school sign was read in this box -> whether its lamps are flashing. earlier: when the camera's pictures
    before this one were made, and a function that gives the rows of one that are needed."""
    here = np.asarray(box, float)
    self.tracks = [track for track in self.tracks if now - track.boxes[-1][0] <= GONE_S]
    track = min((track for track in self.tracks if track.boxes[-1][0] < now and _near(track.boxes[-1][1], here)),
                key=lambda track: abs(track.boxes[-1][1][0] - here[0]), default=None)
    if track is None:
      track = Track()
      self.tracks.append(track)
      since, before = now - BACK_S, None
    else:
      since, before = track.boxes[-1]
      if track.flashing(now):  # known, and measuring takes time
        track.boxes.append((now, here))
        return True
    views = [see(image, here, now)]
    plate, last, when = _gray(image, here, 0.), here, now
    for time, picture in sorted(earlier, key=lambda one: -one[0]):  # back from where the sign is now
      if not since + .01 < time < now - .01 or now - time > BACK_S + .01:
        continue
      if before is not None:
        last = before + (here - before) * (time - since) / (now - since)
      tall = last[3] - last[1] + last[2] - last[0]
      pixels = picture(int(last[1] - 2 * tall), int(last[3] + 2 * tall))
      found = _find_again(pixels, plate, last) if pixels is not None else None
      if found is None:
        if before is None:
          break
        continue
      last, when = found, time
      views.append(see(pixels, found, when))
    for view in reversed(views):
      if view is not None:
        track.add(view)
    track.boxes.append((now, here))
    return track.flashing(now)


def _near(box: np.ndarray, other: np.ndarray) -> bool:
  width, was = other[2] - other[0], box[2] - box[0]
  apart = np.hypot(*((box[i] + box[i + 2] - other[i] - other[i + 2]) / 2 for i in (0, 1)))
  return was > 0 and .6 <= width / was <= 1.7 and apart <= 3. * max(width, was)


def _gray(image: np.ndarray, box: np.ndarray, around: float) -> np.ndarray | None:
  """The plate, SCALE pixels wide, and this many widths around it."""
  cv2 = model.cv2
  assert cv2 is not None
  x1, y1, x2, y2 = box
  w = x2 - x1
  if w < MIN_PLATE or y2 - y1 < MIN_PLATE:
    return None
  scale = SCALE / w
  left, top = x1 - around * w, y1 - around * w
  size = round((1 + 2 * around) * SCALE), round(((y2 - y1) / w + 2 * around) * SCALE)
  place = np.array([[scale, 0, -left * scale], [0, scale, -top * scale]], np.float32)
  return cv2.cvtColor(cv2.warpAffine(image, place, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), cv2.COLOR_BGR2GRAY)


def _find_again(image: np.ndarray, plate: np.ndarray | None, expected: np.ndarray) -> np.ndarray | None:
  """Where the plate of the last look is now."""
  cv2 = model.cv2
  assert cv2 is not None
  best, found = ALIKE, None
  center, half = (expected[:2] + expected[2:]) / 2, (expected[2:] - expected[:2]) / 2
  for bigger in (.94, 1., 1.07):
    box = np.concatenate([center - half * bigger, center + half * bigger])
    around = _gray(image, box, SEARCH)
    if plate is None or around is None or around.shape[0] < plate.shape[0] or around.shape[1] < plate.shape[1]:
      continue
    _, alike, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(around, plate, cv2.TM_CCOEFF_NORMED))
    if alike > best:
      pixel = (box[2] - box[0]) / SCALE
      best, found = alike, box + np.tile([(x - SEARCH * SCALE) * pixel, (y - SEARCH * SCALE) * pixel], 2)
  return found
