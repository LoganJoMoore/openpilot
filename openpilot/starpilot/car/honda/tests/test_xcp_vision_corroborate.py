"""XCP_VISION_CORROBORATE: a farther XCP range the vision lead backs qualifies past the camera-point dd band.

Road case: CR-V route 1d0dbbb037cf4572/0000001b--4ca2d7548e t=3986.5: camera list point 56.6 m, XCP 68.4 m, vision lead 68.6 m."""
from types import SimpleNamespace

import pytest

from openpilot.starpilot.car.honda import radar as R


def _t(xd, xy=-0.3, xv=0.0, slot=7, rtid=8785, op=None):
  t = {"stage": "measured", "lat_valid": True, "lat_updated_ns": 1, "kin_age_ms": 50.0, "flags": 0, "age": 130,
       "dRel_m": xd, "yRel_m": xy, "vRel_mps": xv, "slot": slot, "rtid": rtid}
  if op is not None:
    t["op_track_id"] = op
  return t


def _pt(pd, py=-0.36, pv=0.2, tid=8):
  return SimpleNamespace(dRel=pd, yRel=py, vRel=pv, trackId=tid)


@pytest.fixture
def vc(monkeypatch):
  monkeypatch.setattr(R, "XCP_VISION_CORROBORATE", True)
  monkeypatch.setattr(R, "LEAD_STAB_XCP_HYST", True)


def q(t, p, vision_d, **kw):
  return R._xcp_target_qualifies(t, p, 30.0, vision_d=vision_d, **kw)[0]


def test_road_case_relocks_with_vision(vc):
  assert q(_t(68.4), _pt(56.6), 68.6)
  assert q(_t(68.4), _pt(56.6), 68.6, locked_slot_key=(7, 8785))


def test_road_case_refused_without_vision_or_flag(vc, monkeypatch):
  assert not q(_t(68.4), _pt(56.6), None)  # prior behavior: dd 11.8 > entry band
  monkeypatch.setattr(R, "XCP_VISION_CORROBORATE", False)
  assert not q(_t(68.4), _pt(56.6), 68.6)


@pytest.mark.parametrize("vision_d", [57.0, 62.0, 75.0])
def test_vision_must_agree_with_xcp(vc, vision_d):
  # vision with the camera point, between the two (6.4 m off XCP), or past XCP by more than 5 m
  assert not q(_t(68.4), _pt(56.6), vision_d)


def test_vision_must_be_clearly_nearer_xcp_than_the_camera_point(vc):
  # xd 45, pd 34 (past the entry band): vision 40.5 is 4.5 m from XCP and 6.5 m from the camera point, under the 3 m margin
  assert not q(_t(45.0), _pt(34.0), None)
  assert not q(_t(45.0), _pt(34.0), 40.5)
  assert q(_t(45.0), _pt(34.0), 45.0)


def test_only_from_min_range(vc):
  assert not q(_t(27.0), _pt(20.0), 27.0)


def test_never_for_an_xcp_range_nearer_than_the_camera_point(vc):
  assert not q(_t(50.0), _pt(62.0), 50.0)


def test_dd_ceiling(vc):
  assert not q(_t(80.0), _pt(45.0), 80.0)  # 35 m > 0.35 * 80


def test_point_must_be_in_lane(vc):
  assert not q(_t(68.4, xy=-1.3), _pt(56.6, py=-1.5), 68.6)


def test_other_gates_still_apply(vc):
  assert not q(_t(68.4, xv=4.0), _pt(56.6, pv=0.2), 68.6)  # dv 3.8 > 3.0
  assert not q(_t(68.4, xy=1.2), _pt(56.6, py=-0.36), 68.6)  # dy 1.56 > 1.2
  assert not q(_t(68.4), _pt(56.6), 68.6, refuse_key=(7, 8785))  # EB1 refusal
  ghost = _t(68.4)
  ghost["ghost"] = True
  assert not q(ghost, _pt(56.6), 68.6)


def test_a_corroborated_target_is_never_near_released(vc):
  for xd, pd, vd in ((68.4, 56.6, 68.6), (68.4, 56.6, 63.4), (45.0, 34.0, 45.0), (79.0, 60.0, 74.0)):
    if R._xcp_vision_corroborates(xd, pd, -0.3, vd):
      assert not R._xcp_near_release_cond(xd, pd, [vd])


def test_matcher_passes_vision_through(vc):
  points = {8: _pt(56.6)}
  snap = {"targets": [_t(68.4)]}
  assert R.BoschALeadPolicy._match_xcp_targets_one_to_one(points, snap, 30.0) == {}
  m = R.BoschALeadPolicy._match_xcp_targets_one_to_one(points, snap, 30.0, vision_d_by_id={8: 68.6})
  assert m[8]["dRel_m"] == 68.4
  assert R.BoschALeadPolicy._match_xcp_targets_one_to_one(points, snap, 30.0, vision_d_by_id={9: 68.6}) == {}


def test_agreement_must_persist(vc):
  tr = SimpleNamespace(xcp_vc_since_ns=0)
  targets = [_t(68.4), _t(71.0, slot=12, rtid=8791, op=8)]
  holds = R._xcp_vc_holds(targets, _pt(56.6), 68.6)
  assert holds and not R._xcp_vc_holds(targets, _pt(56.6), 62.0)
  t0, dt = 1_000_000_000, 50_000_000
  out = [R._xcp_vc_persist(tr, True, t0 + i * dt) for i in range(21)]  # 1.0 s elapsed at index 20
  assert not any(out[:20]) and out[20]
  assert not R._xcp_vc_persist(tr, False, t0 + 21 * dt)
  assert not R._xcp_vc_persist(tr, True, t0 + 22 * dt)  # restarted
