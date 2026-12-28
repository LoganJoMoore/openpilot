from types import SimpleNamespace

import pytest

from openpilot.starpilot.longitudinal import lead_comfort as lc
from openpilot.starpilot.longitudinal.cruise_trim import MAX_TRIM, CruiseTrim


def lead(d, v, a=0.0, radar=True, present=True):
  return SimpleNamespace(present=present, radar=radar, dRel=d, vLead=v, aLeadK=a)


def test_far_moving_lead_brakes_only_as_much_as_needed():
  # route 27 30:19: 69 mph, lead 84 m ahead and 11 mph slower, the plan asked -0.74
  out = lc.far_lead_floor((lead(84.2, 25.7, -0.1), None), -0.74, 30.5, 1.1)
  assert -0.4 < out < -0.2


@pytest.mark.parametrize('leads,v_ego,camera_v', [
  ((lead(84., 25.7, -1.5),), 30.5, None),                    # braking hard
  ((lead(84., 25.7), lead(30., 5.)), 30.5, None),            # a second, slow lead
  ((lead(84., 25.7, radar=False),), 30.5, None),             # camera only
  ((lead(84., 3.),), 30.5, None),                            # nearly stopped
  ((lead(84., 25.7),), 30.5, 12.0),                          # the camera sees it much slower
  ((lead(34., 30.0),), 30.5, None),                          # at the following gap
  ((lead(40., 24.0),), 30.5, None),                          # closing fast
  ((lead(20., 9.0),), 12.0, None),                           # low speed
  ((lead(float('nan'), 25.7),), 30.5, None),
  ((), 30.5, None),
])
def test_far_floor_leaves_every_other_case_to_the_mpc(leads, v_ego, camera_v):
  assert lc.far_lead_floor(leads, -0.9, v_ego, 1.1, camera_v) == pytest.approx(-0.9)


def test_far_floor_only_lets_off_and_never_adds_gas():
  for target in (-3.5, -1.0, -0.2, 0.0, 0.5):
    for d in range(10, 130, 5):
      for v_lead in range(0, 36, 3):
        out = lc.far_lead_floor((lead(d, v_lead),), target, 30., 1.1)
        assert target <= out <= max(target, 0.0)


def test_far_floor_deepens_as_a_closing_lead_gets_nearer():
  out = [lc.far_lead_floor((lead(d, 25.7),), -3.5, 30.5, 1.1) for d in range(110, 34, -4)]
  assert out == sorted(out, reverse=True)


def test_no_gas_when_already_too_close_at_low_speed():
  # route 27 14:19: 6.8 m behind at 16 mph and matched, the plan asked +0.34
  assert lc.near_lead_cap((lead(6.8, 7.1), None), 0.34, 7.15) <= -0.4
  assert lc.near_lead_cap((lead(6.8, 7.1), None), -2.0, 7.15) == -2.0  # never weakens a brake
  assert lc.near_lead_cap((lead(3.0, 2.0), None), 0.34, 7.15) == lc.NEAR_MIN


def test_creeping_close_behind_a_lead_gives_no_gas():
  """Route 37 37:11: 6.8 mph, radar 7.2 m, camera 5.2 m, matched speed, the plan asked +0.37."""
  close = (lead(7.2, 3.0), None)
  assert lc.near_lead_cap(close, 0.37, 3.0) < 0.0
  assert lc.near_lead_cap(close, 0.37, 3.0, 5.2) < lc.near_lead_cap(close, 0.37, 3.0)
  assert lc.near_lead_cap(close, 0.37, 3.0, 9.0) == lc.near_lead_cap(close, 0.37, 3.0)   # the camera never lengthens it
  assert lc.near_lead_cap((lead(30.0, 3.0), None), 0.37, 3.0, 5.2) == 0.37               # another car
  assert lc.near_lead_cap((lead(7.2, 6.0), None), 1.2, 3.0) == 1.2                       # a lead that pulls away
  assert lc.near_lead_cap((lead(11.5, 9.0), None), 0.5, 9.0) == 0.5                      # faster: as before


@pytest.mark.parametrize('leads,v_ego', [
  ((lead(7.0, 4.0),), 1.5),                 # pulling away from a stop
  ((lead(15.0, 7.1),), 7.15),               # normal following gap
  ((lead(6.8, 7.1, radar=False),), 7.15),
  ((lead(18.0, 20.0),), 20.0),              # highway
  ((), 7.0),
])
def test_near_cap_leaves_normal_driving_alone(leads, v_ego):
  assert lc.near_lead_cap(leads, 1.2, v_ego) == 1.2


def settle(trim, seconds, shortfall, v=29.3, target=29.6):
  x, a = v, 0.0
  for _ in range(int(seconds / .05)):
    add = trim.update(target, v, a, allowed=True, cruising=True) if trim else 0.0
    x += .05 / 2.0 * (v - x)
    ask = min(.6, max(-1.2, target + add - x))
    x += .05 * ask
    a += .05 / .4 * (ask - shortfall - a)
    v += .05 * a
  return target - v


def test_cruise_trim_removes_the_lasting_shortfall():
  assert settle(None, 60, .2) > .5
  assert abs(settle(CruiseTrim(.05), 60, .2)) < .05


def test_cruise_trim_is_bounded_and_resets():
  trim = CruiseTrim(.05)
  for _ in range(4000):
    assert 0.0 <= trim.update(30., 28.8, 0., allowed=True, cruising=True) <= MAX_TRIM
  assert trim.trim == MAX_TRIM
  held = trim.trim
  assert trim.update(30., 28.8, 0., allowed=True, cruising=False) < held   # another source is in charge
  assert trim.update(32., 28.8, 0., allowed=True, cruising=True) == 0.0    # a new set speed
  trim.trim = .5
  assert trim.update(32., 28.8, 0., allowed=False, cruising=True) == 0.0   # disengaged, pedal, or a speed limit in charge
  assert trim.update(32., 10.0, 0., allowed=True, cruising=True) == 0.0    # low speed
