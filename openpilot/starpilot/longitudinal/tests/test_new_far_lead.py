from types import SimpleNamespace as NS

import pytest

from openpilot.starpilot.car.honda.radar_camera_witness import RADAR_TO_CAMERA
from openpilot.starpilot.longitudinal.lead_comfort import NEW_CAMERA_DROP, NEW_CHECK_S, NEW_MAX_DECEL, NEW_S, NewFarLead

DT = 0.05
V = 29.0
CHECKED = round(NEW_CHECK_S / DT) + 1  # frames until the radar speed can be checked
CAMERA = (0.75, 105.0, 28.0, 0.0)


def lead(d=102.0, v=19.7, a=-3.0, track=56, radar=True, present=True):
  return NS(present=present, radar=radar, radarTrackId=track, dRel=d, vLead=v, vRel=v - V, aLeadK=a)


def after(car=None, camera=CAMERA, frames=CHECKED, falling=0.0):
  """The rule's answer after `frames` with this lead; falling: m/s^2 the radar speed really drops."""
  rule, car, out = NewFarLead(DT), lead() if car is None else car, None
  for i in range(frames):
    out = rule.accel(NS(**{**vars(car), 'vLead': car.vLead + falling * DT * (frames - 1 - i)}), camera, V)
  return out


def test_a_new_far_lead_the_camera_sees_steady_is_not_braking():
  """Route 39 3:42."""
  assert after() == -NEW_MAX_DECEL


@pytest.mark.parametrize('car', [
  lead(a=-0.3),            # hardly braking
  lead(d=60.0),            # near
  lead(d=80.0, v=16.0),    # closing fast
  lead(v=5.0),             # nearly stopped
  lead(radar=False), lead(track=-1), lead(present=False),
])
def test_left_alone(car):
  assert after(car) is None


@pytest.mark.parametrize('camera', [
  None, (0.4, 105.0, 28.0, 0.0), (0.9, 150.0, 28.0, 0.0), (0.9, 105.0, 28.0, -1.0), (0.9, float('nan'), 28.0, 0.0),
])
def test_needs_a_camera_that_sees_the_same_car_hold_its_speed(camera):
  assert after(camera=camera) is None


@pytest.mark.parametrize('falling', (2.0, 3.0, 8.0))
def test_a_lead_that_loses_speed_on_the_radar_really_brakes(falling):
  assert after(falling=falling) is None


def test_waits_until_the_radar_speed_can_be_checked():
  assert after(frames=CHECKED - 1) is None


def test_only_while_the_lead_is_new():
  rule = NewFarLead(DT)
  out = [rule.accel(lead(), CAMERA, V) for _ in range(round(NEW_S / DT) + 5)]
  assert out[0] is None and out[20] == -NEW_MAX_DECEL and out[-1] is None
  assert [rule.accel(lead(track=57), CAMERA, V) for _ in range(20)][-1] == -NEW_MAX_DECEL


def test_ends_when_the_camera_sees_it_slow():
  rule = NewFarLead(DT)
  assert [rule.accel(lead(), CAMERA, V) for _ in range(20)][-1] is not None
  for _ in range(30):
    out = rule.accel(lead(), (0.9, 105.0, 28.0 - NEW_CAMERA_DROP - 0.5, 0.0), V)
  assert out is None


def test_bound_changes_only_the_braking_of_lead_one():
  radar = NS(leadOne=lead(), leadTwo=lead(track=9))
  model = [NS(prob=0.75, x=[105.0 + RADAR_TO_CAMERA], v=[28.0], a=[0.0])]
  rule = NewFarLead(DT)
  out = [rule.bound(radar, model, V) for _ in range(20)][-1]
  assert out.leadOne.aLeadK == -NEW_MAX_DECEL and radar.leadOne.aLeadK == -3.0
  assert (out.leadOne.dRel, out.leadOne.vLead, out.leadOne.vRel) == (radar.leadOne.dRel, radar.leadOne.vLead, radar.leadOne.vRel)
  assert out.leadTwo is radar.leadTwo
  assert NewFarLead(DT).bound(radar, [], V) is radar
