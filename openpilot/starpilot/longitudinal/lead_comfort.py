"""Lead comfort on a Bosch-A Honda with the radar on (upstream planner): brake later for a far moving lead, no gas when too close.

far_lead_floor: the MPC wants its full time gap back early, so on routes 26 (41:41, 52:53) and 27 (30:23) it braked 0.3-0.7
m/s^2 for leads 50-90 m ahead when 0.1-0.4 was enough, with the model asking for none. While the lead is moving and there is
room beyond the following gap, the lead candidate brakes no harder than NEED_MULT times the constant decel that matches the
lead's speed at the following gap. A lead that keeps closing raises that need, so the MPC's own brake returns by itself.

near_lead_cap: route 27 14:28 closed to 6.6 m at 17 mph while the MPC still asked +0.3, because the model expected the lead to
keep speeding up. Under NEAR_V the target is capped by the gap and speed difference as they are now. Route 37 37:09: creeping at
6 mph 7 m behind a lead it still asked +0.4, the lead braked and the driver had to; so at creeping speed the cap starts sooner, and the
camera's distance counts when it is the shorter one (there the radar read 2 m more).

NewFarLead: route 39 3:42, 65 mph: a radar lead first seen 118 m ahead read 55 -> 44 mph and braking at -3 m/s^2, the camera saw no
braking and the lead was really doing about 55; the car braked -1.8. The radar's own speed for it stayed level for 1.5 s of that. While
a far radar lead is new, its radar speed is not falling as its braking says and the camera sees it hold its speed, the braking is
not counted beyond NEW_MAX_DECEL. Its speed and distance are: the car still brakes as much as those need. A lead that really brakes
loses speed on the radar too and is left alone, also when the camera misses it.

CameraCheck: route 3a 17:33, 48 mph: the radar speed of a steady lead fell 50 -> 37 mph within 0.6 s and came back, the camera stayed at 46-47;
the car braked -2.3. While the radar claims a slower or braking lead, the camera sees the same car hold its speed and there is room, the
lead candidate brakes no harder than the model, or than the camera's lead needs, plus CHECK_EXTRA. It ends when the camera's lead slows,
when the radar's distance shrinks as its speed says, when it gets close, or after CHECK_S, from where the rest of the braking comes in.
Route 3b 20:58, 60 mph: the distance slid too, 61 -> 43 m, twice as far as the radar's own speed said, while the camera's lead stayed at 58 m;
the car braked -1.55. A distance that the radar's speed cannot explain, against a camera whose distance and speed agree, is a misread as well.

These change only the plan; radar points, should_stop and the model's own braking are untouched. Log replay only, not driven.
"""
import math

import numpy as np

from openpilot.starpilot.car.honda.radar_camera_witness import RADAR_TO_CAMERA
from openpilot.starpilot.longitudinal.honda_bosch_a_long import _BoundedLead, _BoundedRadarState

STOP_M = 6.0            # mpc.STOP_DISTANCE
FAR_MIN_V = 13.5        # m/s
FAR_MIN_V_LEAD = 8.0    # m/s, a lead that is really moving
FAR_MIN_TTC = 7.0       # s
FAR_FADE_TTC = 2.0      # s, eases in over this much more TTC
FAR_MAX_LEAD_DECEL = 1.2  # m/s^2, a lead braking harder is left to the MPC
FAR_LOOKAHEAD = 1.5     # s the lead's present braking is assumed to go on
FAR_FADE_S = 0.4        # s of gap beyond the following gap over which it eases in
FAR_MIN_ROOM = 5.0      # m
NEED_MULT = 1.15
FAR_EASE_S = (1.5, 0.5)  # s over which the let-off comes in and goes; it follows every wiggle of the radar speed otherwise
NEAR_V = (2.0, 13.0)    # m/s; below it the stop gap's crawl cap owns the gas, above it the MPC does
NEW_S = 4.0             # s since the radar lead was first seen
NEW_MAX_DECEL = 0.5     # m/s^2
NEW_MIN_GAP_S = 2.5     # s of time gap
NEW_CHECK_S = 0.5       # s over which the radar speed has to fall ..
NEW_CHECK_SHARE = 0.5   # .. by this share of what the braking says
NEW_CAMERA_PROB = 0.5
NEW_CAMERA_RANGE = (6.0, 0.2)   # m, share of the distance: the camera's lead is the same car within this
NEW_CAMERA_DECEL = 0.5  # m/s^2, the camera sees no more braking than this ..
NEW_CAMERA_DROP = 2.5   # m/s, .. and its speed (averaged over NEW_CAMERA_TAU) is no more than this under the highest since the lead was first seen
NEW_CAMERA_TAU = 0.3    # s
CHECK_FRAMES = 4        # camera frames averaged (0.2 s)
CHECK_LOOK_S = 1.0      # s over which the camera's lead must hold its speed ..
CHECK_DROP = 0.8        # m/s, .. within this
CHECK_DECEL = 0.6       # m/s^2, and it sees no more braking than this
CHECK_PROB = 0.9
CHECK_RANGE = (6.0, 0.2)  # m, share of the distance: the camera's lead is the same car within this
CHECK_SLOWER = 1.5      # m/s the radar speed is below the camera's, or ..
CHECK_BRAKES = 1.0      # m/s^2 .. more braking than the camera sees
CHECK_EXTRA = 0.4       # m/s^2
CHECK_S = 2.0           # s at most ..
CHECK_FADE = 2.5        # m/s^3, .. then the floor sinks this fast
CHECK_REST_S = 2.0      # s without a disagreement before it may act again
CHECK_V = (8.0, 12.0)   # m/s, eases in
CHECK_GAP_S = (1.0, 1.4)  # s of time gap, eases in
CHECK_SHRINK = (0.7, 0.5)  # m, share of what the radar speed claims: a distance really shorter by more than the camera's speed says is no glitch
CHECK_TTC_S = (4.0, 5.5)  # s to contact by the radar's own numbers, eases in
SLIDE_LOOK_S = 2.0      # s over which distances and speeds are compared
SLIDE_M = (3.0, 0.7)    # m, share of what the radar speed explains: the radar's distance shrank by more than that on top of it ..
SLIDE_CAMERA = (1.5, 0.35)  # m, share of that: .. and the camera's distance by less than this on top of what the camera's speed explains
SLIDE_JUMP_M = 3.0      # m in one frame is another car, not a slide
SLIDE_SOON_S = 0.5      # s after the distance first looked really shorter in which it must show; a real stop looks like this only later
SLIDE_S = 3.0           # s at most, instead of CHECK_S
SLIDE_DROP = 2.0        # m/s, instead of CHECK_DROP: the camera's distance vouches for it too
NEAR_GAP_M, NEAR_GAP_S = 4.0, 0.8
NEAR_CREEP_M = 6.0      # m, instead of NEAR_GAP_M at creeping speed: the distance the car stops at
NEAR_CREEP_V = (5.0, 9.0)  # m/s, creeping below the first, NEAR_GAP_M from the second
NEAR_CAMERA_M = 3.0     # m the camera's distance may be shorter than the radar's and still be the same car
NEAR_BASE, NEAR_K_V, NEAR_K_D = 0.3, 0.7, 0.3
NEAR_MIN = -0.6         # m/s^2, never brakes harder than this by itself


def _leads(leads):
  out = [lead for lead in leads if lead is not None and bool(getattr(lead, 'present', False))]
  return out if all(math.isfinite(float(v)) for lead in out for v in (lead.dRel, lead.vLead, lead.aLeadK)) else []


def far_lead_floor(leads, target: float, v_ego: float, t_follow: float, camera_v: float | None = None) -> float:
  """The lead candidate, let off to what the worst present lead needs. camera_v: the model's speed for the lead, if sure."""
  leads = _leads(leads)
  if target >= 0.0 or not leads or v_ego < FAR_MIN_V:
    return float(target)
  floor, weight = 0.0, 1.0
  for lead in leads:
    d, v_lead, decel = float(lead.dRel), float(lead.vLead), max(0.0, -float(lead.aLeadK))
    if camera_v is not None and math.isfinite(camera_v):
      v_lead = min(v_lead, camera_v)  # the radar speed can lag a braking lead
    if not bool(getattr(lead, 'radar', False)) or v_lead < FAR_MIN_V_LEAD or decel > FAR_MAX_LEAD_DECEL:
      return float(target)
    room = d - (t_follow * v_lead + STOP_M)
    closing = max(0.0, v_ego - v_lead)
    ttc = d / max(closing, 0.1)
    weight = min(weight, float(np.clip(room / (FAR_FADE_S * v_ego), 0.0, 1.0)), float(np.clip((ttc - FAR_MIN_TTC) / FAR_FADE_TTC, 0.0, 1.0)))
    if closing > 0.0:
      closing += decel * FAR_LOOKAHEAD
    floor = min(floor, -NEED_MULT * closing ** 2 / (2.0 * max(room, FAR_MIN_ROOM)))
  return float(target + weight * max(0.0, floor - target))


class FarLead:
  """far_lead_floor with the let-off eased in and out (route 42: 26 instead of 17 small gas / brake corrections a minute behind a lead).
  A lead that brakes hard, is slow or is near in time ends the let-off at once. Call `update` once per frame."""

  def __init__(self, dt: float):
    self.dt = dt
    self.let_off = 0.0

  def update(self, leads, target: float, v_ego: float, t_follow: float, camera_v: float | None = None, active: bool = True) -> float:
    present = _leads(leads)
    if not active or target >= 0.0 or not present or v_ego < FAR_MIN_V or any(self._urgent(lead, v_ego, camera_v) for lead in present):
      self.let_off = 0.0
      return float(target)
    wanted = far_lead_floor(leads, target, v_ego, t_follow, camera_v) - target
    self.let_off += (wanted - self.let_off) * min(1.0, self.dt / FAR_EASE_S[0 if wanted > self.let_off else 1])
    return float(target + min(self.let_off, -target))

  @staticmethod
  def _urgent(lead, v_ego: float, camera_v: float | None) -> bool:
    v_lead = float(lead.vLead)
    if camera_v is not None and math.isfinite(camera_v):
      v_lead = min(v_lead, camera_v)
    return bool(-float(lead.aLeadK) > FAR_MAX_LEAD_DECEL or v_lead < FAR_MIN_V_LEAD or not getattr(lead, 'radar', False) or
                float(lead.dRel) < FAR_MIN_TTC * max(0.0, v_ego - v_lead))


def near_lead_cap(leads, target: float, v_ego: float, camera_d: float | None = None) -> float:
  """The final target, capped while too close behind the nearest radar lead at low speed. It only lowers.
  camera_d: the model's distance to its first lead, from the radar, if sure."""
  radar = [lead for lead in _leads(leads) if bool(getattr(lead, 'radar', False)) and float(lead.dRel) > 0.0]
  if not radar or not NEAR_V[0] <= v_ego <= NEAR_V[1]:
    return float(target)
  lead = min(radar, key=lambda x: float(x.dRel))
  d = float(lead.dRel)
  if camera_d is not None and 0.0 < d - camera_d < NEAR_CAMERA_M:
    d = camera_d
  gap_m = float(np.interp(v_ego, NEAR_CREEP_V, (NEAR_CREEP_M, NEAR_GAP_M)))
  short = d - (gap_m + NEAR_GAP_S * v_ego)
  if short >= 0.0:
    return float(target)
  return float(min(target, max(NEAR_MIN, NEAR_BASE + NEAR_K_V * (float(lead.vLead) - v_ego) + NEAR_K_D * short)))


class NewFarLead:
  """Bounds aLeadK of a far radar lead that is new while neither its radar speed nor the camera shows that braking; call `accel` once per frame per lead."""

  def __init__(self, dt: float):
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.track = None
    self.age = 0.0
    self.speeds = []     # the radar speed over the last NEW_CHECK_S
    self.camera_v = None
    self.camera_top = -math.inf

  def accel(self, lead, camera, v_ego: float) -> float | None:
    """The aLeadK to plan with, or None to leave it. camera: (prob, distance from the radar, speed, accel) of the model's lead, or None."""
    if lead is None or not lead.present or not lead.radar or int(lead.radarTrackId) < 0:
      self.reset()
      return None
    if int(lead.radarTrackId) != self.track:
      self.reset()
      self.track = int(lead.radarTrackId)
    self.age += self.dt
    d, v_lead, a_lead = float(lead.dRel), float(lead.vLead), float(lead.aLeadK)
    frames = round(NEW_CHECK_S / self.dt)
    self.speeds = [*self.speeds[-frames:], v_lead]
    if camera is None or not all(math.isfinite(x) for x in (d, v_lead, a_lead, *camera)):
      return None
    prob, camera_d, camera_v, camera_a = camera
    if prob <= NEW_CAMERA_PROB or abs(camera_d - d) > max(NEW_CAMERA_RANGE[0], NEW_CAMERA_RANGE[1] * d):
      return None
    self.camera_v = camera_v if self.camera_v is None else self.camera_v + (camera_v - self.camera_v) * self.dt / NEW_CAMERA_TAU
    self.camera_top = max(self.camera_top, self.camera_v)
    if len(self.speeds) <= frames or self.speeds[0] - v_lead >= -a_lead * NEW_CHECK_SHARE * NEW_CHECK_S:
      return None
    if self.age > NEW_S or a_lead >= -NEW_MAX_DECEL or v_ego < FAR_MIN_V or v_lead < FAR_MIN_V_LEAD or \
       d < NEW_MIN_GAP_S * v_ego or d < FAR_MIN_TTC * (v_ego - v_lead) or \
       camera_a < -NEW_CAMERA_DECEL or self.camera_top - self.camera_v > NEW_CAMERA_DROP:
      return None
    return -NEW_MAX_DECEL

  def bound(self, radar_state, model_leads, v_ego: float):
    """radarState with leadOne's aLeadK bounded, or radar_state itself."""
    camera = None
    if len(model_leads) and len(model_leads[0].x) and len(model_leads[0].v) and len(model_leads[0].a):
      m = model_leads[0]
      camera = (float(m.prob), float(m.x[0]) - RADAR_TO_CAMERA, float(m.v[0]), float(m.a[0]))
    accel = self.accel(radar_state.leadOne, camera, v_ego)
    if accel is None:
      return radar_state
    fields = {'aLeadK': accel, **({'aLead': accel} if hasattr(radar_state.leadOne, 'aLead') else {})}
    return _BoundedRadarState(radar_state, _BoundedLead(radar_state.leadOne, **fields), radar_state.leadTwo)


class CameraCheck:
  """The lead candidate while the radar claims a slower lead than a sure, steady camera does; call `update` once per frame."""

  def __init__(self, dt: float):
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.track = []      # (radar distance, camera distance, their change by the radar's and the camera's speed) over SLIDE_LOOK_S
    self.raw = []        # the camera's last CHECK_FRAMES speeds of the lead
    self.speeds = []     # their average over the last CHECK_LOOK_S
    self.active_s = 0.0
    self.expected = self.claimed = 0.0  # since the disagreement began: the distance if the camera is right, and how much shorter the radar speed says
    self.real = self.slid = False
    self.real_s = 0.0
    self.rest_s = math.inf
    self.active = False

  def slides(self, d: float, camera_d: float, v_rel: float, camera_v_rel: float) -> bool:
    """The radar's distance shrank much more than its own speed explains, the camera's did not."""
    if self.track and abs(d - self.track[-1][0]) > SLIDE_JUMP_M:
      self.track = []
    self.track = [*self.track, (d, camera_d, v_rel * self.dt, camera_v_rel * self.dt)][-round(SLIDE_LOOK_S / self.dt):]
    if len(self.track) < 4 * CHECK_FRAMES:
      return False
    first, last = (np.mean([x[:2] for x in part], axis=0) for part in (self.track[:CHECK_FRAMES], self.track[-CHECK_FRAMES:]))
    middle = self.track[CHECK_FRAMES // 2:len(self.track) - CHECK_FRAMES // 2]
    explained, camera_explained = (max(0.0, -sum(x[i] for x in middle)) for i in (2, 3))
    extra = first[0] - last[0] - explained
    return bool(extra > max(SLIDE_M[0], SLIDE_M[1] * explained) and
                first[1] - last[1] - camera_explained < max(SLIDE_CAMERA[0], SLIDE_CAMERA[1] * extra))

  def update(self, leads, target: float, model_accel: float, v_ego: float, camera, reset: bool = False) -> float:
    """camera: (prob, distance from the radar, speed, accel) of the model's first lead, or None. It only lets off a brake."""
    self.active = False
    first = leads[0]
    if reset or camera is None or not all(math.isfinite(x) for x in (*camera, v_ego, model_accel)) or camera[0] <= CHECK_PROB:
      self.reset()
      return target
    _, camera_d, camera_v, camera_a = camera
    self.raw = [*self.raw, camera_v][-CHECK_FRAMES:]
    speed = sum(self.raw) / len(self.raw)
    self.speeds = [*self.speeds, speed][-round(CHECK_LOOK_S / self.dt):]
    present = _leads(leads)
    if not first.present or not first.radar or not present:
      self.track = []
      return target
    d, v_lead, a_lead = float(first.dRel), float(first.vLead), float(first.aLeadK)
    slides = self.slides(d, camera_d, v_lead - v_ego, speed - v_ego)
    self.expected += (speed - v_ego) * self.dt
    still_short = self.slid and len(self.track) > 1 and camera_d - d > SLIDE_M[0]  # the speed is back before the distance
    if speed - v_lead <= CHECK_SLOWER and camera_a - a_lead <= CHECK_BRAKES and not still_short:
      self.rest_s += self.dt
      if self.rest_s >= CHECK_REST_S:
        self.active_s = self.claimed = self.real_s = 0.0
        self.real = self.slid = False
      return target
    if self.active_s <= 0.0:
      self.expected = d
    self.rest_s = 0.0
    self.active_s += self.dt
    self.claimed += max(0.0, speed - v_lead) * self.dt
    self.real = self.real or self.expected - d > max(CHECK_SHRINK[0], CHECK_SHRINK[1] * self.claimed)
    self.real_s += self.dt if self.real else 0.0
    if len(self.track) < 2:  # another car
      self.slid = False
    elif slides and self.real_s <= SLIDE_SOON_S:
      self.slid = True
    real, drop = self.real and not self.slid, SLIDE_DROP if self.slid else CHECK_DROP
    if (real or target >= 0.0 or len(self.speeds) < round(CHECK_LOOK_S / self.dt) or max(self.speeds) - speed > drop or
        camera_a < -CHECK_DECEL or (abs(camera_d - d) > max(CHECK_RANGE[0], CHECK_RANGE[1] * d) and not self.slid) or
        any(abs(float(lead.dRel) - d) > CHECK_RANGE[0] for lead in present)):
      return target
    near = min(d, camera_d)
    closing = max(0.0, v_ego - speed)
    need = closing ** 2 / (2.0 * max(near - (NEAR_GAP_S * v_ego + NEAR_GAP_M), 1.0))
    floor = min(model_accel, -NEED_MULT * need) - CHECK_EXTRA - CHECK_FADE * max(0.0, self.active_s - (SLIDE_S if self.slid else CHECK_S))
    weight = min(float(np.interp(v_ego, CHECK_V, (0.0, 1.0))), float(np.interp(near / max(v_ego, 1.0), CHECK_GAP_S, (0.0, 1.0))),
                 float(np.interp(near / max(v_ego - v_lead, 0.1), CHECK_TTC_S, (0.0, 1.0))))
    out = float(target + weight * max(0.0, floor - target))
    self.active = out > target
    return out
