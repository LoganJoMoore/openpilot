"""XCP_LEAD_RANGE: the picked XCP target and the range filter for leadOne (radar_lead_range.py)."""
import math
from types import SimpleNamespace

import pytest

import openpilot.starpilot.car.honda.radar as radar_mod
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.radard import KalmanParams
from openpilot.starpilot.car.honda.radar import RADAR_TO_CAMERA, Track, XcpRangeAuthority
from openpilot.starpilot.car.honda.radar_lead_range import CAP_FARTHER_M, FILT_FARTHER_MPS, LeadRange, RangeFilter, XcpTarget

V_EGO = 25.0


def lead(d=40.0, v_rel=0.0, radar=True, v_lead=V_EGO, y=0.0):
  return {'present': True, 'dRel': d, 'vRel': v_rel, 'yRel': y, 'vLeadK': v_lead, 'radar': radar}


def target(slot, d, y=0.0, v=0.0):
  return XcpTarget((slot, slot), d, y, v)


def run(lr, seconds, *, d=40.0, point=40.0, vision=40.0, targets=(), v_rel=0.0, v_lead=V_EGO, radar=True):
  out = []
  for _ in range(round(seconds / DT_MDL)):
    out.append(lr.update(lead(d, v_rel, radar, v_lead), point if point is not None else d, [(point, 0.0)] if point is not None else [], list(targets),
                         (vision, 0.0) if vision is not None else None))
  return out


def steps(out):
  return max(abs(a - b) for a, b in zip(out, out[1:], strict=False))


# --- the pick ---

def test_picks_the_target_the_cameras_back_and_keeps_its_own_range():
  assert run(LeadRange(), 2.0, d=44.0, point=39.0, vision=40.5, targets=[target(1, 44.0), target(2, 40.0)])[-1] == pytest.approx(40.0, abs=0.05)


def test_two_targets_on_one_car_do_not_make_the_range_jump():
  lr, out = LeadRange(), []
  for i in range(60):  # the good target blinks out for 0.5 s at a time and the long one stays
    t = [target(1, 44.0)] + ([target(2, 40.0)] if i // 10 % 2 == 0 else [])
    out += run(lr, DT_MDL, d=44.0 if i // 10 % 2 else 40.0, point=39.0, vision=40.5, targets=t)
  assert steps(out) < 0.1 and max(out) < 40.5


def test_without_a_fitting_target_the_list_point_is_used():
  assert run(LeadRange(), 3.0, d=40.0, point=40.0, vision=41.0, targets=[target(1, 55.0)])[-1] == pytest.approx(40.0, abs=0.05)


def test_target_in_the_next_lane_is_ignored():
  assert run(LeadRange(), 3.0, d=40.0, point=40.0, vision=42.0, targets=[target(1, 42.0, y=3.5)])[-1] == pytest.approx(40.0, abs=0.05)


@pytest.mark.parametrize('point,vision', [(None, 44.0), (44.0, None)])
def test_one_camera_does_not_let_xcp_read_much_farther(point, vision):
  out = run(LeadRange(), 2.0, d=44.0, point=point, vision=vision, targets=[target(1, 47.0)], radar=point is not None)
  assert max(out) == pytest.approx(44.0, abs=0.05)


def test_far_target_that_dropped_out_must_be_steady_before_it_is_used_again():
  lr = LeadRange()
  run(lr, 2.0, d=64.0, point=60.0, vision=66.0, targets=[target(1, 64.0)])
  run(lr, 5.0, d=60.0, point=60.0, vision=66.0)
  assert max(run(lr, 0.9, d=64.0, point=60.0, vision=66.0, targets=[target(1, 64.0)])) < 60.5
  assert run(lr, 3.0, d=64.0, point=60.0, vision=66.0, targets=[target(1, 64.0)])[-1] == pytest.approx(64.0, abs=0.1)


def test_slow_lead_uses_the_nearer_of_xcp_and_vision():
  assert run(LeadRange(), 3.0, d=8.0, point=8.0, vision=6.0, targets=[target(1, 8.0)], v_lead=0.0)[-1] == pytest.approx(6.0, abs=0.05)


# --- the filter ---

def test_lone_near_blip_is_not_published_but_a_lasting_one_is():
  f = RangeFilter()
  for _ in range(20):
    f.update(50.0, 0.0, 'camera', [])
  assert f.update(32.0, 0.0, 'camera', [50.0]) > 49.0
  for _ in range(20):
    f.update(50.0, 0.0, 'camera', [50.0])
  out = [f.update(32.0, 0.0, 'camera', [50.0]) for _ in range(3)]
  assert out[1] > 48.0 and out[2] == 32.0  # 0.1 s after the first reading


@pytest.mark.parametrize('d,others', [(32.0, [32.5]), (20.0, [50.0])])
def test_confirmed_or_close_cut_in_is_published_at_once(d, others):
  f = RangeFilter()
  f.update(50.0, 0.0, 'camera', [])
  assert f.update(d, 0.0, 'vision', others) == d


def test_farther_readings_are_believed_slowly_then_quickly_once_the_lead_left():
  f = RangeFilter()
  f.update(30.0, 0.0, 'xcp', [])
  out = [f.update(60.0, 0.0, 'xcp', []) for _ in range(40)]
  assert out[17] - 30.0 <= FILT_FARTHER_MPS * 18 * DT_MDL + 1e-6
  assert out[-1] > 58.0


@pytest.mark.parametrize('src', ['xcp', 'camera', 'vision'])
def test_steady_closing_has_no_lag(src):
  f, d = RangeFilter(), 60.0
  f.update(d, -10.0, src, [])
  for _ in range(80):
    d -= 10.0 * DT_MDL
    assert f.update(d, -10.0, src, []) == pytest.approx(d, abs=1e-6)


def test_hard_braking_lead_whose_speed_lags_is_followed_closely():
  f, d, v = RangeFilter(), 25.0, 0.0
  f.update(d, 0.0, 'camera', [])
  for _ in range(30):
    v -= 6.0 * DT_MDL
    d += v * DT_MDL
    assert f.update(d, min(v + 2.0, 0.0), 'camera', []) - d < 0.2


def test_close_range_is_never_much_farther_than_the_incoming_lead():
  lr = LeadRange()
  run(lr, 2.0, d=30.0, point=30.0, vision=30.0, targets=[target(1, 30.0)])
  assert max(run(lr, 2.0, d=20.0, point=30.0, vision=30.0, targets=[target(1, 30.0)])) <= 20.0 + CAP_FARTHER_M + 1e-6


def test_a_new_farther_lead_drops_the_old_range_at_once():
  lr = LeadRange()
  run(lr, 2.0, d=19.0, point=19.0, vision=20.0)
  out = run(lr, 0.5, d=55.0, point=55.0, vision=54.0)
  assert out[2] < 21.0 and out[4] == pytest.approx(55.0, abs=0.5)  # 0.2 s: the list point and vision agree on another car


@pytest.mark.parametrize('point,vision,radar', [(55.0, 20.0, True), (19.0, 54.0, True), (40.0, 60.0, True), (55.0, None, True)])
def test_without_both_cameras_agreeing_the_old_range_is_kept(point, vision, radar):
  lr = LeadRange()
  run(lr, 2.0, d=19.0, point=19.0, vision=20.0)
  assert run(lr, 0.5, d=point, point=point, vision=vision, radar=radar)[-1] < 23.0


def test_camera_only_lead_far_beyond_the_old_range_drops_it():
  """Route 3a 14:45: the car ahead turned off, the next one 98 m away was only seen by the camera, 29 m was kept."""
  lr = LeadRange()
  run(lr, 2.0, d=29.0, point=29.0, vision=30.0)
  out = run(lr, 0.8, d=98.0, point=None, vision=98.0, radar=False)
  assert out[5] < 32.0 and out[9] == pytest.approx(98.0, abs=0.5)  # after 0.4 s


def test_camera_only_lead_keeps_the_old_range_while_xcp_still_sees_that_car():
  lr = LeadRange()
  run(lr, 2.0, d=29.0, point=29.0, vision=30.0)
  assert run(lr, 0.8, d=98.0, point=None, vision=98.0, radar=False, targets=[target(1, 30.0)])[-1] < 36.0


def test_non_finite_input_passes_the_lead_through_and_resets():
  lr = LeadRange()
  run(lr, 1.0)
  assert lr.update(lead(35.0, math.nan), 35.0, [], [], None) == 35.0
  assert lr.filt.x is None


# --- wired into XcpRangeAuthority ---

def step(xr, xcp=40.0, point=40.0, vision=40.0, targets=(), present=True, prob=0.99):
  track = Track(8, V_EGO, KalmanParams(DT_MDL))
  track.update(xcp, 0.0, 0.0, V_EGO, True, True, hist_d_rel=point)
  track.xcp_active = True
  out = {**track.get_RadarState(prob)} if present else {'present': False}
  m = SimpleNamespace(prob=prob, x=[vision + RADAR_TO_CAMERA], y=[0.0], v=[V_EGO])
  snap = {'targets': [{'slot': s, 'rtid': s, 'stage': 'measured', 'ghost': False, 'flags': fl, 'age': 50, 'kin_age_ms': 20.0, 'dRel_m': d, 'yRel_m': 0.0,
                       'vRel_mps': 0.0} for s, d, fl in targets]}
  return xr.apply([out, dict(out)], {8: track}, snap, V_EGO, [m, m], V_EGO)


def test_only_lead_one_range_changes_and_kinematics_are_kept():
  xr = XcpRangeAuthority()
  for _ in range(60):
    one, two = step(xr, xcp=44.0, point=41.8, vision=40.0, targets=[(1, 44.0, 0), (2, 41.0, 0)])
  assert one['dRel'] == pytest.approx(41.0, abs=0.05) and two['dRel'] == pytest.approx(44.0)
  assert {k: v for k, v in one.items() if k != 'dRel'} == {k: v for k, v in two.items() if k != 'dRel'}


def test_ghost_target_is_never_picked():
  xr = XcpRangeAuthority()
  for _ in range(60):
    one = step(xr, xcp=40.0, point=40.0, vision=40.5, targets=[(1, 41.5, radar_mod.XCP_FLAG_GHOST)])[0]
  assert one['dRel'] == pytest.approx(40.0, abs=0.05)


def test_no_lead_is_created_and_state_resets():
  xr = XcpRangeAuthority()
  for _ in range(20):
    step(xr, targets=[(1, 40.0, 0)])
  assert step(xr, targets=[(1, 40.0, 0)], present=False)[0] == {'present': False}
  assert step(xr, xcp=70.0, point=70.0, vision=70.0)[0]['dRel'] == pytest.approx(70.0)  # a new lead starts fresh


def test_missing_snapshot_and_vision_are_fine():
  xr = XcpRangeAuthority()
  track = Track(8, V_EGO, KalmanParams(DT_MDL))
  track.update(40.0, 0.0, 0.0, V_EGO, True, True)
  m = SimpleNamespace(prob=0.0, x=[math.nan], y=[math.nan], v=[math.nan])
  assert xr.apply([track.get_RadarState(0.0), {'present': False}], {8: track}, None, V_EGO, [m, m], V_EGO)[0]['dRel'] == pytest.approx(40.0)


def test_cut_in_seen_only_by_vision_is_not_ramped_twice(monkeypatch):
  """Route 00000028 18:29: the list lost the lead at 62 m while vision fell to a car at 33 m; the published range must not trail the source blend."""
  def drive(on):
    monkeypatch.setattr(radar_mod, 'XCP_LEAD_RANGE', on)
    xr, out = XcpRangeAuthority(), []
    for _ in range(40):
      step(xr, xcp=62.0, point=62.0, vision=62.0)
    m = SimpleNamespace(prob=0.99, x=[33.0 + RADAR_TO_CAMERA], y=[0.0], v=[V_EGO])
    lead = {'present': True, 'radar': False, 'radarTrackId': -1, 'dRel': 33.0, 'yRel': 0.0, 'vRel': 0.0, 'vLead': V_EGO, 'vLeadK': V_EGO,
            'aLeadK': 0.0, 'aLeadTau': 0.3, 'modelProb': 0.99, 'deprecated': {'fcw': False}}
    for _ in range(12):
      out.append(xr.apply([dict(lead), {'present': False}], {}, None, V_EGO, [m, m], V_EGO)[0]['dRel'])
    return out
  new, old = drive(True), drive(False)
  assert all(n <= o + 5.0 for n, o in zip(new, old, strict=True))  # the 0.1 s confirmation, then nearer than the blend
  assert new[2] == pytest.approx(33.0, abs=0.1) and old[2] > 50.0


def test_flag_off_keeps_the_prior_range(monkeypatch):
  monkeypatch.setattr(radar_mod, 'XCP_LEAD_RANGE', False)
  xr = XcpRangeAuthority()
  for _ in range(60):
    one = step(xr, xcp=44.0, point=41.8, vision=40.0, targets=[(1, 44.0, 0), (2, 41.0, 0)])[0]
  assert one['dRel'] == pytest.approx(44.0)
