"""Cruise Trim: make up a small lasting shortfall below the set speed (upstream planner).

The cruise candidate is proportional only, so a car that answers a little weaker than asked settles under the set speed. On
route 26 40:38 the plan asked +0.2 m/s^2, the car held its speed, and the dashboard sat at 67-68 with 69 set for half a minute.
The trim adds a slow, bounded offset to the cruise target while cruise is in charge and speed is steady, and never goes negative.
"""
MIN_SPEED = 15.0      # m/s
MAX_ERROR = 1.5       # m/s; a larger shortfall is a normal speed-up
MAX_ACCEL = 0.3       # m/s^2
KI = 0.1              # 1/s
MAX_TRIM = 0.8        # m/s added to the cruise target
RELEASE_RATE = 0.2    # m/s per s while cruise is not in charge


class CruiseTrim:
  def __init__(self, dt: float):
    self.dt = dt
    self.trim = 0.0
    self.v_cruise = None

  def reset(self) -> None:
    self.trim = 0.0
    self.v_cruise = None

  def update(self, v_cruise: float, v_ego: float, a_ego: float, *, allowed: bool, cruising: bool) -> float:
    """m/s to add to the cruise target. cruising: the cruise candidate won last cycle."""
    if not allowed or v_ego < MIN_SPEED or self.v_cruise is None or abs(v_cruise - self.v_cruise) > 0.2:
      self.trim = 0.0  # a new set speed starts clean
    elif not cruising:
      self.trim = max(0.0, self.trim - RELEASE_RATE * self.dt)
    else:
      error = v_cruise - v_ego
      if error < 0.0 or error < MAX_ERROR and abs(a_ego) < MAX_ACCEL:
        self.trim = min(MAX_TRIM, max(0.0, self.trim + KI * error * self.dt))
    self.v_cruise = v_cruise
    return self.trim
