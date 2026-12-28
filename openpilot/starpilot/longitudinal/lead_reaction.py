"""Smoother following behind a lead (verified Bosch-A Hondas, upstream planner).

The planner copies the lead's speed 2-5 s late, passes it and then corrects the other way: gas, brake, gas (routes 29 6:54, 2d 23:42, 43:33,
45:34 of 1d0dbbb037cf4572). Behind a lead whose speed drifts over 40 s the car swung 1.3 times as much as the lead. Seven pieces:

1. gas_cap: no more gas than brings the car to the lead's speed and closes the spare gap: gently while it is a little long, as fast as
   lifting off the gas can take back once it is far too long (closing_speed). It only lowers gas and never brakes. The lead's
   speed counts what the camera model expects it to gain (its forecast was 25% closer than the radar's acceleration 4 s ahead), and Launch
   keeps the cap off after a stop until the gap has closed: with it the car fell back to 2.6 s behind a lead that pulled away (was 2.1 s).
2. gentle_brake: while next to no braking is needed, no harder braking than a gentle return to the gap.
3. PlanSmoothness: a smoother lead plan while next to no braking is needed.
4. LaneChangeBrake: no braking to win back the gap to the car being left in a lane change (route 2f 26:19: 65 -> 55 mph, then hard gas).
5. TurnedOff: no braking for a car that has turned off the road, which the radar keeps 0.5-1 s longer than the camera (route 32 61:42, 2a 16:39).
6. LeavingLead: the same at any speed for a car that is seen sliding out of our path: turning off, taking an exit (route 37 16:42, 30:03).
7. CloseUp: in Experimental Mode the driving model has its own, longer gap and holds the gas near zero once it is there (route 3a: 1.5 s
   behind steady leads at 60-66 mph with Closer Highway Following at 0.75 s). While the lead is steady, there is spare gap and the model asks
   for neither braking nor slowing ahead, its target is lifted to what the lead plan asks. When it wants to brake it is in charge at once.

2 and 3 stop within one cycle once brake_need says real braking is needed, the gap is short or the camera sees a slower lead. All are off
below GAS_V_MPS[0] (stop and go). Simulation on logged drives and made-up hard brakes only, not road tested."""
import math

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.starpilot.longitudinal.highway_follow import FADE_SPEED

# gas_cap
STOP_M = 6.0                # m, the MPC's standstill gap
GAS_TAU_S = 7.0             # s to take the speed difference out over
GAS_CLOSE_S = (40.0, 25.0)  # s to close the gap beyond the following distance over: gently while it is only a little long (at 25 s the car
GAS_CLOSE_M = (10.0, 25.0)  # passed the lead's speed by 1-2 mph and drifted back), ... m; the first up to this much spare gap, the second from this
GAS_GLIDE = (0.08, 10.0, 2.0)  # m/s^2, m, m/s; more spare gap than the second closes at up to the speed that lifting off the gas (the first)
                            # takes back by then, at most the third (route 31 26:00: a gap that opened behind a faster lead took 40 s)
GAS_LOOK_S = 2.0            # s ahead; the speed the camera expects the lead to gain by then ...
GAS_LOOK_SHARE = 0.9        # ... counts this much ...
GAS_LOOK_MAX = 4.0          # m/s; ... and at most this
LOOK_PROB = 0.5             # least model probability, and how far the camera's range may be off: max(m, share of the range)
LOOK_MATCH = (6.0, 0.2)
GAS_FLOOR = -0.05           # m/s^2; the cap never goes below about a coast
GAS_V_MPS = (8.0, 12.0)     # off below the first speed, all of it from the second
# Launch
LAUNCH_V_MPS = (5.0, 15.0)  # a launch starts below the first speed and cannot end below the second
LAUNCH_GAP_S = 0.1          # s; it ends once the gap is within this of the following distance ...
LAUNCH_PULL = 0.5           # m/s; ... and the lead is no more than this faster
LAUNCH_LOST_S = 2.0         # s without a lead that end it; one lost reading at 17 mph on route 29 8:18 must not
# gentle_brake
EASE_TAU_S = 5.0            # s to take the speed difference out over ...
EASE_CLOSE_S = 15.0         # ... and to open the missing gap over
EASE_NEED = (0.1, 0.35)     # m/s^2 of braking needed: gentle up to the first, the planner's own braking from the second
EASE_GAP_S = (1.0, 1.2)     # s; the planner's own braking below the first gap, gentle from the second ...
EASE_GAP_SHARE = (0.65, 0.85)  # ... and the same for the share of the following distance that is there
# plan smoothness
SMOOTH_FACTOR = 4.0         # the lead MPC's jerk factor while little braking is needed (its own: 0.5 aggressive, 1.0 standard / relaxed)
SMOOTH_NEED = (0.05, 0.35)  # m/s^2 of braking needed: smoothest up to the first, the personality's own factor from the second
SMOOTH_GAP_S = (1.1, 1.5)   # s; the personality's own factor below the first gap_ahead, smoothest from the second
SMOOTH_PULL_AWAY = (1.5, 3.5)  # m/s; a lead faster than us by the second (counting NEED_LOOK_S of its speeding up) gets the personality's factor
SMOOTH_RISE = 1.0           # per s; it gets smoother this fast, and stops at once
# brake_need
NEED_GAP = (0.7, 4.0)       # s, m; the gap that braking has to keep
NEED_LOOK_S = 1.5           # s the lead's present braking is assumed to go on
GAP_LOOK_S = 5.0            # s; gap_ahead looks this far, so that the car does not drift into a short gap while everything is still calm
LEAD_BRAKES = (-1.3, -0.7)  # m/s^2; a lead braking harder than the first always gets the planner's own braking
# LaneChangeBrake
CHANGING = ('laneChangeStarting', 'laneChangeFinishing')
CHANGE_CLEAR_S = 4.5        # s from the start of a change until the car is out of the old lane (76 changes: 4-5 s) ...
CHANGE_LEFT_S = 1.5         # ... with never less than this still to go
CHANGE_KEEP = (0.6, 3.0)    # s, m; the gap to the car being left that must be there until then
CHANGE_ABORT = (0.6, 1.0)   # m/s^2 of brake_need, what a cancelled change would take: the rule in full up to the first, off from the second
CHANGE_BEYOND = (10.0, 0.35)  # m, share of the range; the camera's lead this much farther than the radar's: our path no longer leads to that car
CHANGE_BEYOND_S = 0.3       # s of that before it counts (radar keeps the old car about 2 s longer than the camera)
CHANGE_ABORT_BEYOND = (1.5, 2.5)  # m/s^2; CHANGE_ABORT from then on
CHANGE_GAP_S = (0.6, 0.8)   # s; the planner's own braking below the first gap, the rule in full from the second
CHANGE_MAX_S = 6.0          # s; a change that takes longer gets the planner's own braking again
CHANGE_JUMP = (4.0, 0.12)   # m, share of the range; a lead whose range jumps by more between two cycles is another car
# TurnedOff
TURN_V_MPS = (3.0, 16.0)    # m/s; only between these speeds
TURN_MAX_D = 25.0           # m; only for a car this near
TURN_PROB = 0.5             # the camera sees no lead below this probability
TURN_BEYOND = (6.0, 0.5)    # m, share of the range; the camera's lead this much farther than the radar's is another car
TURN_SEEN_S = 0.15          # s of that before it counts
TURN_LEFT_S = 1.5           # s until the turning car is surely out of the way; CHANGE_KEEP must still be there then
TURN_ABORT = (0.7, 1.2)     # m/s^2 of brake_need: the rule in full up to the first, the planner's own braking from the second (at 1.5, 2.5 a
                            # car the camera had lost but that was still there and braked was met with up to 1.2 m/s^2 harder braking)
TURN_MAX_S = 1.2            # s; a car the radar keeps for longer gets the planner's own braking again
TURN_GAS_S = 2.0            # s after the rule was last on in which the gas may build faster (pedal_smoothing.TURN_JERK)

# LeavingLead
LEAVE_V_MPS = (3.0, 42.0)   # m/s; only between these speeds
LEAVE_MAX_D = 70.0          # m; only for a car this near
LEAVE_BEYOND = (6.0, 0.35)  # m, share of the range; the camera's lead this much farther than the radar's is another car ...
LEAVE_SEEN_S = 0.1          # ... s of that before it counts
LEAVE_LOOK_S = 1.5          # s; in this time the radar must have seen the car slide out ...
LEAVE_SLID = ((0.3, 0.4), (0.35, 0.6))  # m; ... by the first, to at least the second off the middle of our path: in town, on the highway
LEAVE_TOWN_V = (13.0, 18.0)  # m/s; town below the first, highway above the second
LEAVE_JERK = 5.0            # m/s^3; the brake may let off this fast, the rate of a confirmed turn-off (bosch_a_ghost.FAST_JERK)
LEAVE_RATE = (0.5, 0.4)     # s, m/s; its sideways speed is measured over the first and taken as at least the second
LEAVE_BRISK = (0.5, 0.3)    # m/s; it must slide out at least this fast, in town and on the highway: slower is a car wandering in its lane
LEAVE_CLEAR_M = 2.0         # m off the middle of our path where it is out of the way
LEAVE_LEFT_S = (0.4, 1.5)   # s; least and most time until then
LEAVE_KEEP = (0.3, 3.0)     # s, m; the gap that must be there until then
LEAVE_GAS_KEEP = (0.8, 3.0)  # s, m; with this gap the car may already speed up again
LEAVE_NEXT = (0.2, 0.5)     # m/s^2 of brake_need for the next car ahead: the rule in full up to the first, off from the second
LEAVE_LATE_S = 0.5          # s; a car that is not gone this long after it should have been gets the planner's own braking again
LEAVE_ABORT = ((3.0, 6.0), (0.7, 1.2))  # m/s^2 of brake_need, the rule in full up to the first, off from the second: in town, on the highway.
                            # Cars brake hard for a turn in town; on the highway a car that brakes hard may be braking for something in our lane.

# CloseUp: nothing at the first value, all of it from the second
UP_MODEL = (-0.25, -0.1)     # m/s^2 the model asks for
UP_MODEL_SLOWS = (-2.0, -1.0)  # m/s the model's plan gains (loses) over UP_LOOK_S
UP_LEAD_ACCEL = (-0.5, -0.2)  # m/s^2, the lead's acceleration, the lower of radar and camera
UP_CLOSING = (2.0, 1.0)      # m/s faster than the lead
UP_SPARE_M = (0.0, 5.0)      # m beyond the following distance
UP_FAR_S = (3.5, 3.0)        # s of gap
UP_LAT = (2.0, 1.2)          # m/s^2 sideways along the model's plan
UP_LOOK_S = 4.0
UP_MAX = 0.5                 # m/s^2, the target is never lifted above this
UP_PROB = 0.9                # the camera must surely see the same car: within ...
UP_MATCH = (6.0, 0.2)        # ... m, or this share of the distance
UP_RATE = (0.5, 2.0)         # per s: how fast the lift comes in and goes


def _ramp(x: float, zero: float, one: float) -> float:
  return min(max((x - zero) / (one - zero), 0.0), 1.0)


def expected_gain(lead, model_leads, index: int) -> float:
  """The speed (m/s) the camera model expects this lead to gain in GAS_LOOK_S; 0.0 without a gain or a model lead at the same range."""
  if not lead.present or index >= len(model_leads):
    return 0.0
  model = model_leads[index]
  if not model.prob > LOOK_PROB or not len(model.x) or len(model.v) < 2 or len(model.v) != len(model.t):
    return 0.0
  d = float(lead.dRel)
  if not abs(float(model.x[0]) - RADAR_TO_CAMERA - d) <= max(LOOK_MATCH[0], LOOK_MATCH[1] * d):
    return 0.0
  gain = GAS_LOOK_SHARE * (float(np.interp(GAS_LOOK_S, model.t, model.v)) - float(model.v[0]))
  return min(max(gain, 0.0), GAS_LOOK_MAX) if math.isfinite(gain) else 0.0


def _spare(lead, t_follow: float) -> float:
  return float(lead.dRel) - (t_follow * float(lead.vLead) + STOP_M)


def close_s(spare: float) -> float:
  return GAS_CLOSE_S[0] + (GAS_CLOSE_S[1] - GAS_CLOSE_S[0]) * _ramp(spare, *GAS_CLOSE_M)


def closing_speed(spare: float) -> float:
  """How much faster than the lead (m/s) the car may be with this much spare gap (m); negative with a short gap."""
  glide = min(math.sqrt(2.0 * GAS_GLIDE[0] * max(0.0, spare - GAS_GLIDE[1])), GAS_GLIDE[2])
  return max(spare / close_s(spare), glide) if spare > 0.0 else spare / close_s(spare)


def gas_cap(leads, target: float, v_ego: float, t_follow: float, signal: bool = False, model_leads=()) -> float:
  """`target` (m/s^2), lowered to the cap of the most limiting lead."""
  if signal or target <= GAS_FLOOR or v_ego <= GAS_V_MPS[0]:
    return target
  cap = math.inf
  for i, lead in enumerate(leads):
    if not lead.present:
      continue
    d, v = float(lead.dRel), float(lead.vLead)
    if math.isfinite(d) and math.isfinite(v):
      cap = min(cap, (v + expected_gain(lead, model_leads, i) + closing_speed(_spare(lead, t_follow)) - v_ego) / GAS_TAU_S)
  if cap >= target:
    return target
  return target + _ramp(v_ego, *GAS_V_MPS) * (max(cap, GAS_FLOOR) - target)


class Launch:
  """True from a (near) stop until the car has caught up with the lead."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.active = False
    self.lost_s = 0.0

  def update(self, leads, v_ego: float, t_follow: float, reset: bool = False) -> bool:
    leads = [lead for lead in leads if lead.present]
    self.lost_s = 0.0 if leads else self.lost_s + self.dt
    if reset:
      self.active = False
    elif v_ego < LAUNCH_V_MPS[0]:
      self.active = True
    elif not leads:
      self.active = self.active and self.lost_s < LAUNCH_LOST_S
    elif self.active and v_ego > LAUNCH_V_MPS[1]:
      caught_up = (min(_spare(lead, t_follow) for lead in leads) / v_ego < LAUNCH_GAP_S and
                   min(float(lead.vLead) for lead in leads) - v_ego < LAUNCH_PULL)
      self.active = not caught_up
    return self.active


def brake_need(lead, v_ego: float, camera_v: float | None = None) -> float:
  """The constant braking (m/s^2) that keeps NEED_GAP to this lead, if it goes on braking as it does now for NEED_LOOK_S."""
  v = float(lead.vLead)
  slow = v if camera_v is None else min(v, camera_v)
  closing = max(0.0, v_ego - slow) + max(0.0, -float(lead.aLeadK)) * NEED_LOOK_S
  return closing ** 2 / (2.0 * max(float(lead.dRel) - (NEED_GAP[0] * slow + NEED_GAP[1]), 1.0))


def gap_ahead(lead, v_ego: float) -> float:
  """The gap (s) to this lead now, less what the car closes in GAP_LOOK_S at the present speeds."""
  return (float(lead.dRel) - GAP_LOOK_S * max(0.0, v_ego - float(lead.vLead))) / max(v_ego, 5.0)


def _calm(lead, v_ego: float, camera_v: float | None, need: tuple[float, float]) -> float:
  """1 while next to no braking is needed for this lead, 0 once real braking is."""
  return min(1.0 - _ramp(brake_need(lead, v_ego, camera_v), *need), _ramp(float(lead.aLeadK), *LEAD_BRAKES))


def gentle_brake(leads, target: float, v_ego: float, t_follow: float, camera_v: float | None = None) -> float:
  """The lead candidate, braking no harder than a gentle return to the lead's speed and gap while little braking is needed. The MPC makes up
  a slightly short gap by dropping 3-4 mph under the lead's speed, which then takes gas again."""
  leads = [lead for lead in leads if lead.present]
  if target >= 0.0 or not leads or v_ego <= GAS_V_MPS[0]:
    return target
  weight, gentle, speed = _ramp(v_ego, *GAS_V_MPS), 0.0, max(v_ego, 5.0)
  for i, lead in enumerate(leads):
    camera = camera_v if i == 0 else None
    d, a = float(lead.dRel), min(float(lead.aLeadK), 0.0)
    v = float(lead.vLead) if camera is None else min(float(lead.vLead), camera)
    if not all(math.isfinite(x) for x in (d, v, a)):
      return target
    weight = min(weight, _calm(lead, v_ego, camera, EASE_NEED), _ramp(d / speed, *EASE_GAP_S),
                 _ramp(d / (t_follow * speed + STOP_M), *EASE_GAP_SHARE))
    gentle = min(gentle, (v + a + (d - (t_follow * v + STOP_M)) / EASE_CLOSE_S - v_ego) / EASE_TAU_S)
  return target + weight * max(0.0, gentle - target)


class LaneChangeBrake:
  """The lead candidate while the car changes lanes: behind the car it was already following, brake for closing in but not to win back the
  following distance or to match its speed: only the room until the car is out of its lane counts. Any other lead (the one in the new lane) gets
  the planner's own braking, and so does this one as soon as a cancelled change would take more than moderate braking."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.active_s = 0.0
    self.beyond_s = 0.0
    self.d: float | None = None  # range to the car being left; None: no such car, or it is gone
    self.track = -1

  def _same(self, lead) -> bool:
    d = float(lead.dRel)
    return self.d is not None and int(lead.radarTrackId) == self.track and abs(d - self.d) <= max(CHANGE_JUMP[0], CHANGE_JUMP[1] * self.d)

  def update(self, leads, target: float, v_ego: float, changing: bool, camera_v: float | None = None,
             camera_d: float | None = None) -> float:
    first = leads[0]
    if not changing:  # the car ahead now is the one a lane change would leave
      self.active_s = self.beyond_s = 0.0
      self.d, self.track = (float(first.dRel), int(first.radarTrackId)) if first.present else (None, -1)
      return target
    self.active_s += self.dt
    if self.d is None or not first.present or not self._same(first):
      self.d = None
      return target
    self.d = float(first.dRel)
    if self.beyond_s < CHANGE_BEYOND_S - 1e-6:  # stays set for the rest of the change
      far = camera_d is not None and camera_d - self.d > max(CHANGE_BEYOND[0], CHANGE_BEYOND[1] * self.d)
      self.beyond_s = self.beyond_s + self.dt if far else 0.0
    beyond = self.beyond_s >= CHANGE_BEYOND_S - 1e-6
    present = [lead for lead in leads if lead.present]
    if (target >= 0.0 or self.active_s > CHANGE_MAX_S or v_ego <= GAS_V_MPS[0] or any(
        not all(math.isfinite(float(x)) for x in (lead.dRel, lead.vLead, lead.aLeadK)) or
        abs(float(lead.dRel) - self.d) > max(CHANGE_JUMP[0], CHANGE_JUMP[1] * self.d) for lead in present)):
      return target
    left_s = CHANGE_LEFT_S if beyond else max(CHANGE_LEFT_S, CHANGE_CLEAR_S - self.active_s)
    weight, needed = min(_ramp(v_ego, *GAS_V_MPS), _ramp(self.d / max(v_ego, 5.0), *CHANGE_GAP_S)), 0.0
    for i, lead in enumerate(present):
      camera = camera_v if i == 0 and not beyond else None  # beyond: the camera's speed is another car's
      slow = float(lead.vLead) if camera is None else min(float(lead.vLead), camera)
      closing = max(0.0, v_ego - slow) + max(0.0, -float(lead.aLeadK)) * NEED_LOOK_S
      short = CHANGE_KEEP[0] * v_ego + CHANGE_KEEP[1] - (float(lead.dRel) - closing * left_s)
      needed = min(needed, -2.0 * max(0.0, short) / left_s ** 2)
      weight = min(weight, 1.0 - _ramp(brake_need(lead, v_ego, camera), *(CHANGE_ABORT_BEYOND if beyond else CHANGE_ABORT)), _ramp(float(lead.aLeadK), *LEAD_BRAKES))
    return target + weight * max(0.0, needed - target)


class TurnedOff:
  """The lead candidate for a near car that has turned off: the camera already looks past it while the radar still reports it. Only the braking
  needed to stay clear of it until it is out of the way is kept, and only while the driving model does not want to brake as hard either.
  Never gas for as long as the car is reported."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.seen_s = 0.0
    self.active_s = 0.0
    self.since_s = math.inf
    self.active = False

  @property
  def quick_gas(self) -> bool:
    return self.since_s <= TURN_GAS_S

  def update(self, leads, target: float, model_accel: float, v_ego: float, camera_prob: float | None, camera_d: float | None,
             reset: bool = False) -> float:
    first, self.active = leads[0], False
    self.since_s = math.inf if reset else self.since_s + self.dt
    d = float(first.dRel) if first.present else math.inf
    past = (not reset and d < TURN_MAX_D and TURN_V_MPS[0] < v_ego < TURN_V_MPS[1] and camera_prob is not None and camera_d is not None and
            (camera_prob < TURN_PROB or camera_d - d > max(TURN_BEYOND[0], TURN_BEYOND[1] * d)))
    self.seen_s = self.seen_s + self.dt if past else 0.0
    if not past:
      self.active_s = 0.0
    if self.seen_s < TURN_SEEN_S - 1e-6 or target >= 0.0 or model_accel <= target:
      return target
    self.active_s += self.dt
    present = [lead for lead in leads if lead.present]
    if self.active_s > TURN_MAX_S or any(not all(math.isfinite(float(x)) for x in (lead.dRel, lead.vLead, lead.aLeadK)) for lead in present):
      return target
    weight, needed = 1.0, 0.0
    for lead in present:
      closing = max(0.0, v_ego - float(lead.vLead)) + max(0.0, -float(lead.aLeadK)) * NEED_LOOK_S
      short = CHANGE_KEEP[0] * v_ego + CHANGE_KEEP[1] - (float(lead.dRel) - closing * TURN_LEFT_S)
      needed = min(needed, -2.0 * max(0.0, short) / TURN_LEFT_S ** 2)
      weight = min(weight, 1.0 - _ramp(brake_need(lead, v_ego), *TURN_ABORT))
    self.active = weight > 0.0
    if self.active:
      self.since_s = 0.0
    return target + weight * max(0.0, needed - target)


class LeavingLead:
  """The lead candidate for a car that is leaving our path. Two things must agree: the camera already looks past it, and the radar has seen it slide
  out of our path. TurnedOff has only the first and so must stop as soon as the car looks like it needs braking, which a car slowing for its turn
  always does. Kept is the braking that leaves LEAVE_KEEP until the car is out of the way; no gas before LEAVE_GAS_KEEP is there."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.since_s = math.inf
    self._forget()

  def _forget(self):
    self.track = -1
    self.d: float | None = None
    self.offsets: list[float] = []  # m off the middle of our path, one per cycle
    self.seen_s = 0.0
    self.active_s = 0.0
    self.left_s = 0.0    # s, from the start of the rule until the car should be gone
    self.leaving = False
    self.active = False
    self.free = False    # active, and with room to speed up: gas_cap must not hold the car back for this lead either

  @property
  def quick_gas(self) -> bool:
    return self.since_s <= TURN_GAS_S

  def update(self, leads, target: float, model_accel: float, v_ego: float, path_y: float | None, camera_prob: float | None,
             camera_d: float | None, camera_v: float | None, reset: bool = False) -> float:
    """path_y: how far (m, right positive) our path has moved sideways at the lead's range; camera_d, camera_v: the camera's first lead."""
    first, self.active, self.free = leads[0], False, False
    self.since_s = math.inf if reset else self.since_s + self.dt
    if (reset or not first.present or path_y is None or camera_prob is None or camera_d is None or
        not LEAVE_V_MPS[0] < v_ego < LEAVE_V_MPS[1] or
        not all(math.isfinite(float(x)) for x in (first.dRel, first.vLead, first.aLeadK, first.yRel, path_y, camera_d))):
      self._forget()
      return target
    d, track = float(first.dRel), int(first.radarTrackId)
    jumped = self.d is not None and abs(d - self.d) > max(CHANGE_JUMP[0], CHANGE_JUMP[1] * self.d)
    # Once it is leaving, another echo at the same range is the same car: a car really in our path there would be the camera's lead.
    if jumped or track < 0 or (track != self.track and not self.leaving):
      self._forget()
    self.d = d
    if track < 0:
      return target
    if track == self.track or not self.offsets:
      self.offsets = (self.offsets + [-float(first.yRel) - path_y])[-round(LEAVE_LOOK_S / self.dt) - 1:]
      self.track = track
    past = camera_prob < TURN_PROB or camera_d - d > max(LEAVE_BEYOND[0], LEAVE_BEYOND[1] * d)
    self.seen_s = self.seen_s + self.dt if past else 0.0
    if self.seen_s < LEAVE_SEEN_S - 1e-6:
      self.leaving = False
      self.active_s = self.left_s = 0.0
      return target
    side = math.copysign(1.0, self.offsets[-1])
    off = [side * x for x in self.offsets]
    highway = _ramp(v_ego, *LEAVE_TOWN_V)
    grown, beyond = (a + highway * (b - a) for a, b in zip(*LEAVE_SLID, strict=True))
    n = min(round(LEAVE_RATE[0] / self.dt), len(off) - 1)
    rate = (off[-1] - off[-1 - n]) / (n * self.dt) if n else 0.0
    brisk = rate >= LEAVE_BRISK[0] + highway * (LEAVE_BRISK[1] - LEAVE_BRISK[0])
    self.leaving = self.leaving or (brisk and off[-1] >= beyond and off[-1] - min(off) >= grown)
    if not self.leaving or model_accel <= target:
      return target
    self.active_s += self.dt
    second = leads[1]
    if d > LEAVE_MAX_D or (second.present and abs(float(second.dRel) - d) > CHANGE_JUMP[0]):
      return target  # a second radar lead at another range is a car the plan may be braking for
    abort = [a + highway * (b - a) for a, b in zip(*LEAVE_ABORT, strict=True)]
    weight = 1.0 - _ramp(brake_need(first, v_ego), *abort)
    if camera_prob >= TURN_PROB and camera_v is not None:
      closing = max(0.0, v_ego - camera_v)
      need = closing ** 2 / (2.0 * max(camera_d - (NEED_GAP[0] * camera_v + NEED_GAP[1]), 1.0))
      weight *= 1.0 - _ramp(need, *LEAVE_NEXT)
    left_s = min(max((LEAVE_CLEAR_M - off[-1]) / max(rate, LEAVE_RATE[1]), LEAVE_LEFT_S[0]), LEAVE_LEFT_S[1])
    self.left_s = self.left_s or left_s
    if self.active_s > self.left_s + LEAVE_LATE_S:
      return target
    room = d - max(0.0, v_ego - float(first.vLead)) * left_s - 0.5 * max(0.0, -float(first.aLeadK)) * left_s ** 2
    short = LEAVE_KEEP[0] * v_ego + LEAVE_KEEP[1] - room
    self.free = weight >= 1.0 and room >= LEAVE_GAS_KEEP[0] * v_ego + LEAVE_GAS_KEEP[1]
    wanted = max(0.0, model_accel) if self.free else -2.0 * max(0.0, short) / left_s ** 2
    self.active = weight > 0.0
    if self.active:
      self.since_s = 0.0
    return target + weight * max(0.0, wanted - target)


class PlanSmoothness:
  """The least jerk factor for the lead MPC. A high factor for good was too slow for a braking lead (18 more crashes in 320 simulated hard
  brakes), so it is high only while next to no braking is needed and drops to the personality's own within one cycle."""
  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.factor = 0.0

  def update(self, leads, v_ego: float, camera_v: float | None = None, reset: bool = False) -> float:
    leads = [lead for lead in leads if lead.present]
    if reset or not leads or not all(math.isfinite(float(x)) for lead in leads for x in (lead.dRel, lead.vLead, lead.aLeadK)):
      self.factor = 0.0
      return self.factor
    weight = _ramp(v_ego, *GAS_V_MPS)
    for i, lead in enumerate(leads):
      weight = min(weight, _calm(lead, v_ego, camera_v if i == 0 else None, SMOOTH_NEED),
                   _ramp(gap_ahead(lead, v_ego), *SMOOTH_GAP_S))
    # the first lead pulling away: a smooth plan would add gas late and let the gap grow
    faster = float(leads[0].vLead) - v_ego + max(0.0, float(leads[0].aLeadK)) * NEED_LOOK_S
    weight = min(weight, 1.0 - _ramp(faster, *SMOOTH_PULL_AWAY))
    self.factor = min(weight * SMOOTH_FACTOR, self.factor + SMOOTH_RISE * self.dt)
    return self.factor


class CloseUp:
  """The model's target behind a steady lead with spare gap; call `update` once per frame."""

  def __init__(self, dt: float = DT_MDL):
    self.dt = dt
    self.weight = 0.0

  def share(self, lead, model, v_ego: float, t_follow: float, lat: float) -> float:
    if not (lead.present and lead.radar and len(model.leadsV3)):
      return 0.0
    camera = model.leadsV3[0]
    if not (camera.prob > UP_PROB and len(camera.x) and len(camera.a) and len(model.velocity.x) and
            len(model.velocity.x) == len(model.velocity.t)):
      return 0.0
    d, v_lead = float(lead.dRel), float(lead.vLead)
    slows = float(np.interp(UP_LOOK_S, model.velocity.t, model.velocity.x)) - float(model.velocity.x[0])
    values = (d, v_lead, float(lead.aLeadK), float(camera.x[0]), float(camera.a[0]), slows, lat, v_ego, t_follow)
    if not all(map(math.isfinite, values)) or abs(float(camera.x[0]) - RADAR_TO_CAMERA - d) > max(UP_MATCH[0], UP_MATCH[1] * d):
      return 0.0
    return min(_ramp(v_ego, *FADE_SPEED), _ramp(min(float(lead.aLeadK), float(camera.a[0])), *UP_LEAD_ACCEL),
               _ramp(v_ego - v_lead, *UP_CLOSING), _ramp(d - (t_follow * v_lead + STOP_M), *UP_SPARE_M),
               _ramp(d / max(v_ego, 1.0), *UP_FAR_S), _ramp(slows, *UP_MODEL_SLOWS), _ramp(lat, *UP_LAT))

  def update(self, target: float, lead_accel: float, model_accel: float, lead, model, v_ego: float, t_follow: float, lat: float, *,
             allowed: bool) -> float:
    """target: the model's candidate as it stands; model_accel: what the model itself asks for; lead_accel: the lead candidate."""
    share = self.share(lead, model, v_ego, t_follow, lat) if allowed else 0.0
    self.weight = min(max(share, self.weight - UP_RATE[1] * self.dt), self.weight + UP_RATE[0] * self.dt) if allowed else 0.0
    weight = min(self.weight, _ramp(model_accel, *UP_MODEL))
    return target + weight * max(0.0, min(lead_accel, UP_MAX) - target) if weight > 0.0 else target
