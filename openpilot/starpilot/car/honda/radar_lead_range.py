"""Lead range picker and filter for the Bosch-A XCP radar assist (radar.XCP_LEAD_RANGE).

One lead has up to three ranges: an XCP target, the camera object-list point and the vision lead. Each has its own bias and noise, and
the firmware may report one car as two XCP targets 3-4 m apart. Switching between them made the published dRel jump by more than 1 m about
54 times per lead minute (55 lead minutes, CR-V routes 17, 1d, 1f, 20, 22, 23, 28 of 1d0dbbb037cf4572). This runs last, on leadOne only:

1. RangePick chooses WHICH XCP target is the lead: the one nearest the median of the held target, the list point and the vision lead. The
   range stays that target's own. Without a target that fits, the range is the list point (or the vision lead).
2. RangeFilter predicts the range with the lead's vRel and moves part of the way to each reading.

It only sets dRel. It never creates, drops or coasts a lead, and vRel / vLead / aLeadK stay as published. Asymmetric on purpose: slow to
believe a farther reading, quick to believe a nearer one."""
from __future__ import annotations

import math
from statistics import median
from typing import NamedTuple

from openpilot.common.realtime import DT_MDL

# RangePick
PICK_MAX_DY_M = 1.8            # an XCP target or list point this close laterally to the lead can be the lead
PICK_POINT_DD_ABS_M = 8.0      # a list point within max(this, FRAC * range) of the lead can be the lead
PICK_POINT_DD_FRAC = 0.25
PICK_TOL_ABS_M = 2.5           # the target must be within max(this, FRAC * median) of the median
PICK_TOL_FRAC = 0.08
PICK_SWITCH_M = 1.0            # another target must fit better by this much ...
PICK_SWITCH_S = 0.3            # ... for this long
PICK_HOLD_S = 1.5              # a target that blinks out is carried on by its own vRel for this long
PICK_ONE_CAMERA_M = 2.0        # with only one of list / vision, XCP may read farther than it by at most max(this, FRAC * its range)
PICK_ONE_CAMERA_FRAC = 0.05
PICK_RELOCK_MIN_D_M = 45.0     # XCP lost beyond this range must fit again for PICK_RELOCK_S before it is used
PICK_RELOCK_S = 1.0
PICK_BLEND_S = 0.5             # range change on a source / target switch ...
PICK_BLEND_SKIP_M = 5.0        # ... immediate when the new source is nearer by more than this
PICK_SLOW_VLEAD = 1.5          # behind a slow or stopped lead inside PICK_SLOW_MAX_D_M: the nearer of XCP and vision
PICK_SLOW_MAX_D_M = 25.0
# RangeFilter
FILT_GAIN = {'xcp': 0.3, 'camera': 0.2, 'vision': 0.15}
FILT_NEAR_GAIN = 0.7           # for a nearer reading inside FILT_NEAR_D_M or FILT_NEAR_TTC_S from contact
FILT_NEAR_D_M = 30.0
FILT_NEAR_TTC_S = 8.0
FILT_FARTHER_MPS = 5.0         # the range grows at most this much faster than vRel says ...
FILT_FARTHER_OPEN_MPS = 40.0   # ... or this much, once readings stayed FILT_LEFT_M farther for FILT_LEFT_S (the lead left)
FILT_LEFT_M = 4.0
FILT_LEFT_S = 1.0
FILT_NEW_LEAD_M = 8.0          # the lead's list point and vision both read more than max(this, FRAC * range) farther for FILT_NEW_LEAD_S:
FILT_NEW_LEAD_FRAC = 0.25      # the lead is another car now, so the old car's range is dropped (route 29 8:40: 19 m kept for over 1 s on a car
FILT_NEW_LEAD_S = 0.2          # 55 m away during a lane change)
FILT_NEW_LEAD_AGREE_M = 4.0    # the two readings must be within max(this, FRAC * vision) of each other
FILT_NEW_LEAD_AGREE_FRAC = 0.12
FILT_NEW_LEAD_CAMERA_S = 0.4   # a lead only the camera sees: the same after this long, unless an XCP target is still within
FILT_NEW_LEAD_CLEAR_M = 4.0    # this of the old range (3a 14:45: 29 m kept on a car 98 m away, -1.0 m/s^2 for nothing)
FILT_DROP_M = 3.0              # a reading nearer by more than max(this, FRAC * reading) is taken whole once confirmed: another source
FILT_DROP_FRAC = 0.05          # agrees, or FILT_DROP_FRAMES in a row, or it is inside FILT_DROP_NOW_M
FILT_DROP_FRAMES = 3
FILT_DROP_NOW_M = 25.0
FILT_AGREE_M = 2.5
FILT_AGREE_FRAC = 0.06
CAP_D_M = 25.0                 # with the incoming lead inside this range, never publish more than CAP_FARTHER_M beyond it
CAP_FARTHER_M = 2.5


class XcpTarget(NamedTuple):
  key: tuple
  d: float
  y: float
  v: float


class RangePick:
  """Chooses the range source each cycle; see the module docstring."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.key: tuple | None = None  # the XCP target held as the lead
    self.held_d = self.held_v = 0.0
    self.unseen = 0.0              # s since that target was last reported
    self.switch_n = 0
    self.fit_n = round(PICK_BLEND_S / dt)
    self.lost_far = False
    self.src: tuple | None = None
    self.blend_n = round(PICK_BLEND_S / dt)
    self.blend_from = self.last_d = 0.0

  def _hold(self, t: XcpTarget) -> None:
    self.key, self.held_d, self.held_v, self.unseen, self.switch_n = t.key, t.d, t.v, 0.0, 0

  def _xcp_range(self, targets: dict[tuple, XcpTarget], point_d: float | None, vision_d: float | None, lead_d: float) -> float | None:
    """The held target's range if it fits the median of the sources, else None."""
    if self.key is not None:
      self.unseen += self.dt
      if self.key in targets:
        t = targets[self.key]
        self.held_d, self.held_v, self.unseen = t.d, t.v, 0.0
      elif self.unseen > PICK_HOLD_S:
        self.key = None
    held = self.held_d + self.held_v * self.unseen if self.key is not None else None
    ref = median([d for d in (held, point_d, vision_d) if d is not None] or [lead_d])
    tol = max(PICK_TOL_ABS_M, PICK_TOL_FRAC * ref)
    if targets:
      best = min(targets.values(), key=lambda t: abs(t.d - ref))
      err = abs(best.d - ref)
      if held is None:
        if err <= tol:
          self._hold(best)
      elif best.key != self.key and err <= tol and err + PICK_SWITCH_M < abs(held - ref):
        self.switch_n += 1
        if self.switch_n >= round(PICK_SWITCH_S / self.dt):
          self._hold(best)
      else:
        self.switch_n = 0
    if self.key is None:
      return None
    held = self.held_d + self.held_v * self.unseen
    if abs(held - ref) > tol:
      return None
    if (point_d is None) != (vision_d is None):
      only = point_d if point_d is not None else vision_d
      if held - only > max(PICK_ONE_CAMERA_M, PICK_ONE_CAMERA_FRAC * only):
        return None
    return held

  def update(self, targets: dict[tuple, XcpTarget], point_d: float | None, vision_d: float | None, lead_d: float, base_d: float,
             base_src: str, v_lead: float) -> float:
    d = self._xcp_range(targets, point_d, vision_d, lead_d)
    relock_n = round(PICK_RELOCK_S / self.dt)
    if d is not None:
      self.fit_n += 1
      if self.fit_n >= relock_n:
        self.lost_far = False
      elif self.lost_far:
        d = None
    else:
      self.fit_n = 0
      if self.src is not None and self.src[0] == 'xcp':
        self.lost_far = base_d > PICK_RELOCK_MIN_D_M
    if d is None:
      d, src = base_d, (base_src,)
    else:
      src = ('xcp', self.key)
      near = min(d, vision_d if vision_d is not None else base_d)
      if abs(v_lead) < PICK_SLOW_VLEAD and near < PICK_SLOW_MAX_D_M:
        d = near
    blend = round(PICK_BLEND_S / self.dt)
    if self.src is not None and src != self.src:
      self.blend_from = self.last_d
      self.blend_n = blend if d < self.last_d - PICK_BLEND_SKIP_M else 0
    self.src = src
    if self.blend_n < blend:
      self.blend_n += 1
      d = self.blend_from + (d - self.blend_from) * self.blend_n / blend
    self.last_d = d
    return d


class RangeFilter:
  """Predicts the range with vRel and moves toward each reading; see the module docstring."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.x: float | None = None
    self.drop_n = 0
    self.left_n = 0

  def update(self, d: float, v_rel: float, src: str, others: list[float]) -> float:
    if self.x is None:
      self.x = d
      return d
    pred = self.x + v_rel * self.dt
    err = d - pred
    self.left_n = self.left_n + 1 if err > FILT_LEFT_M else 0
    gain = FILT_GAIN[src]
    if err >= 0.0:
      self.drop_n = 0
      rate = FILT_FARTHER_OPEN_MPS if self.left_n >= round(FILT_LEFT_S / self.dt) else FILT_FARTHER_MPS
      self.x = pred + min(gain * err, rate * self.dt)
      return self.x
    if d < FILT_NEAR_D_M or (v_rel < -1.0 and d < -v_rel * FILT_NEAR_TTC_S):
      gain = FILT_NEAR_GAIN
    drop = max(FILT_DROP_M, FILT_DROP_FRAC * d)
    if -err <= drop:
      self.drop_n = 0
      self.x = pred + gain * err
      return self.x
    self.drop_n += 1
    agree = d + max(FILT_AGREE_M, FILT_AGREE_FRAC * d)
    if d < FILT_DROP_NOW_M or self.drop_n >= FILT_DROP_FRAMES or any(o < agree for o in others):
      self.drop_n = 0
      self.x = d
    else:
      self.x = pred - gain * drop
    return self.x


class LeadRange:
  """RangePick + RangeFilter for one lead; reset whenever the lead is absent."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.pick, self.filt = RangePick(self.dt), RangeFilter(self.dt)
    self.raw_d: float | None = None  # for replay/debug: the picked range before the filter
    self.src = 'none'                # for replay/debug
    self.new_lead_n = 0

  def _new_lead(self, lead: dict, base_d: float, vision_d: float | None, in_lane: list[XcpTarget]) -> bool:
    """True once the lead is clearly another, farther car than the one the filter holds."""
    x = self.filt.x
    if x is None or vision_d is None or (not lead.get('radar', False) and any(abs(t.d - x) < FILT_NEW_LEAD_CLEAR_M for t in in_lane)):
      self.new_lead_n = 0
      return False
    farther = min(base_d, vision_d) - x > max(FILT_NEW_LEAD_M, FILT_NEW_LEAD_FRAC * x)
    agree = abs(base_d - vision_d) <= max(FILT_NEW_LEAD_AGREE_M, FILT_NEW_LEAD_AGREE_FRAC * vision_d)
    self.new_lead_n = self.new_lead_n + 1 if farther and agree else 0
    return self.new_lead_n >= round((FILT_NEW_LEAD_S if lead.get('radar', False) else FILT_NEW_LEAD_CAMERA_S) / self.dt)

  def update(self, lead: dict, base_d: float, points: list[tuple[float, float]], targets: list[XcpTarget], vision: tuple[float, float] | None) -> float:
    """The dRel to publish. `lead` is the lead as published so far, base_d its list range (or its own dRel), points the camera-list
    (d, y) and vision the vision lead's (d, y), None without a confident one."""
    lead_d, v_rel = float(lead['dRel']), float(lead['vRel'])
    if not (math.isfinite(lead_d) and math.isfinite(v_rel) and math.isfinite(base_d)):
      self.reset()
      return lead_d
    vision_d, y = vision if vision is not None else (None, float(lead['yRel']))
    ref = vision_d if vision_d is not None else lead_d
    reach = max(PICK_POINT_DD_ABS_M, PICK_POINT_DD_FRAC * ref)
    near = [d for d, py in points if abs(py - y) < PICK_MAX_DY_M and abs(d - ref) < reach]
    point_d = min(near, key=lambda d: abs(d - ref)) if near else None
    in_lane = {t.key: t for t in targets if abs(t.y - y) < PICK_MAX_DY_M}
    if self._new_lead(lead, base_d, vision_d, list(in_lane.values())):
      self.pick, self.filt, self.new_lead_n = RangePick(self.dt), RangeFilter(self.dt), 0
    base_src = 'camera' if lead.get('radar', False) else 'vision'
    d = self.raw_d = self.pick.update(in_lane, point_d, vision_d, lead_d, base_d, base_src, float(lead['vLeadK']))
    # a held or blending range is no longer the target's own reading: weigh it like the base source
    self.src = 'xcp' if any(abs(d - t.d) < 0.05 for t in in_lane.values()) else base_src
    others = ([vision_d] if vision_d is not None and self.src != 'vision' else []) + ([point_d] if point_d is not None and self.src != 'camera' else [])
    if self.src != 'xcp':
      others += [t.d for t in in_lane.values()]
    out = self.filt.update(d, v_rel, self.src, others)
    if lead_d < CAP_D_M and out > lead_d + CAP_FARTHER_M:
      out = self.filt.x = lead_d + CAP_FARTHER_M
    return out
