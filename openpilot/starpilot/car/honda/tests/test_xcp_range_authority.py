"""XCP range authority (XCP_RANGE_*; replay evidence only, static unit tests, not road tested): source-handoff blend and the
vision-corroborated bridge over a camera-list dropout. Driven directly on XcpRangeAuthority with real Track objects."""
import pytest

import openpilot.starpilot.car.honda.radar as radar_mod
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.radard import KalmanParams
from openpilot.starpilot.car.honda.radar import (XCP_RANGE_BLEND_FRAMES, Track, XcpRangeAuthority, xcp_bridge_target_ok)

V_EGO = 15.0


@pytest.fixture(autouse=True)
def _no_source_dwell(monkeypatch):
  # These tests pin the blend ramp itself, which assumes a source change takes effect on the first frame; LEAD_STAB_DWELL (default on) delays it.
  monkeypatch.setattr(radar_mod, 'LEAD_STAB_DWELL', False)


@pytest.fixture(autouse=True)
def _no_lead_range(monkeypatch):
  # These tests pin the stages before XCP_LEAD_RANGE (test_xcp_lead_range.py), which sets the final range.
  monkeypatch.setattr(radar_mod, 'XCP_LEAD_RANGE', False)


KALMAN_PARAMS = KalmanParams(DT_MDL)


def lead(d, *, radar, tid=7, y=0.1, v=-2.0, a=-0.5):
  return {'present': True, 'radar': radar, 'radarTrackId': tid if radar else -1, 'dRel': d, 'yRel': y, 'vRel': v, 'vLead': V_EGO + v,
          'vLeadK': V_EGO + v, 'aLeadK': a, 'aLeadTau': 0.4, 'modelProb': 0.9, 'deprecated': {'fcw': False}}


def xcp_track(d=40.0):
  t = Track(7, V_EGO - 2.0, KALMAN_PARAMS)
  t.update(d, 0.1, -2.0, V_EGO - 2.0, True, True)
  t.xcp_active, t.xcp_slot_key, t.xcp_kin_sig, t.xcp_last_kin_ts_ns = True, (3, 611), ((3, 611), 1), 1_000_000_000
  t.xcp_var_kf.reset(V_EGO - 2.0, -0.5)
  return t


def target(d, **kw):
  t = {'slot': 3, 'rtid': 611, 'age': 20, 'stage': 'measured', 'ghost': False, 'flags': 0, 'dRel_m': d, 'yRel_m': 0.2, 'vRel_mps': -2.0,
       'ax_mps2': -0.5, 'kin_age_ms': 30.0, 'kin_updated_ns': 1_050_000_000, 'kin_changed_ns': 1_050_000_000, 'lat_valid': True}
  t.update(kw)
  return t


def snap(*targets):
  return {'mono_ns': 1_050_000_000, 'targets': list(targets), 'tracks_by_op_id': {}}


def run(xr, outputs, tracks, snapshot):
  return xr.apply(outputs, tracks, snapshot, V_EGO)


def test_same_source_and_first_lead_are_not_blended():
  xr = XcpRangeAuthority()
  assert run(xr, [lead(40.0, radar=False), {'present': False}], {}, None)[0]['dRel'] == 40.0  # first lead: no ramp
  for k in range(XCP_RANGE_BLEND_FRAMES + 2):
    assert run(xr, [lead(50.0 + 0.1 * k, radar=False), {'present': False}], {}, None)[0]['dRel'] == pytest.approx(50.0 + 0.1 * k)  # vision -> vision


def test_camera_to_vision_handoff_is_gradual():
  xr = XcpRangeAuthority()
  tracks = {7: Track(7, 13.0, KALMAN_PARAMS)}
  run(xr, [lead(40.0, radar=True), {'present': False}], tracks, None)
  out = [run(xr, [lead(46.0 + 0.05 * k, radar=False), {'present': False}], tracks, None)[0]['dRel'] for k in range(XCP_RANGE_BLEND_FRAMES + 1)]
  assert out[0] == pytest.approx(40.0 + (46.0 - 40.0) * 0.1)
  assert all(b > a for a, b in zip(out, out[1:], strict=False))  # moving every cycle
  assert out[XCP_RANGE_BLEND_FRAMES - 1] == pytest.approx(46.0 + 0.05 * (XCP_RANGE_BLEND_FRAMES - 1))  # reached the live source
  assert out[-1] == pytest.approx(46.0 + 0.05 * XCP_RANGE_BLEND_FRAMES)


def test_bridge_publishes_xcp_lead_when_vision_agrees_and_carries_kf():
  xr = XcpRangeAuthority()
  tracks = {7: xcp_track()}
  run(xr, [lead(40.0, radar=True), {'present': False}], tracks, snap(target(44.0)))
  tracks.clear()  # the camera-list track vanishes, the model lead stays at the same range
  out = run(xr, [lead(45.0, radar=False), {'present': False}], tracks, snap(target(44.0)))[0]
  assert xr.active[0] and out['radar'] and out['radarTrackId'] == 7
  assert out['dRel'] == 44.0  # XCP-backed camera lead -> XCP bridge is the same source (xcp), no ramp; the XCP value is published as is
  assert out['yRel'] == 0.2 and out['vRel'] == -2.0
  assert out['aLeadK'] >= -3.0 and abs(out['aLeadK'] - -0.5) < 1.0  # KF state carried over, not reseeded from anything
  assert abs(out['vLeadK'] - (V_EGO - 2.0)) < 0.5


def test_bridge_needs_vision_agreement_and_a_vision_lead():
  for vision_d, present in ((60.0, True), (44.0, False)):
    xr = XcpRangeAuthority()
    tracks = {7: xcp_track()}
    run(xr, [lead(40.0, radar=True), {'present': False}], tracks, snap(target(44.0)))
    tracks.clear()
    first = lead(vision_d, radar=False) if present else {'present': False}
    out = run(xr, [first, {'present': False}], tracks, snap(target(44.0)))[0]
    assert not xr.active[0]
    assert out.get('radar', False) is False  # XCP never creates a lead without vision corroboration


@pytest.mark.parametrize('kw', [{'ghost': True}, {'kin_age_ms': 250.0}, {'age': 3}, {'stage': 'stale'}, {'yRel_m': 1.9}, {'flags': 0x0020}])
def test_bridge_gates_reject(kw):
  assert xcp_bridge_target_ok(target(44.0), 0.2)
  assert not xcp_bridge_target_ok(target(44.0, **kw), 0.9 if kw.get('yRel_m') == 1.9 else 0.2)


def test_bridge_gate_accepts_low_confidence_band():
  assert xcp_bridge_target_ok(target(44.0, flags=0xF040), 0.2)  # XCP_ACCEPT_LOW_CONF: 0x1000 alone no longer rejects


def test_bridge_gate_lateral_and_in_lane():
  assert not xcp_bridge_target_ok(target(44.0, yRel_m=1.4), 0.1)  # |dy| 1.3 > 1.2
  assert not xcp_bridge_target_ok(target(44.0, yRel_m=1.4), 1.4)  # same object but outside the in-lane bound


def test_bridge_ends_when_xcp_is_lost_or_camera_returns():
  xr = XcpRangeAuthority()
  tracks = {7: xcp_track()}
  run(xr, [lead(40.0, radar=True), {'present': False}], tracks, snap(target(44.0)))
  tracks.clear()
  run(xr, [lead(45.0, radar=False), {'present': False}], tracks, snap(target(44.0)))
  assert xr.active[0]
  run(xr, [lead(45.0, radar=False), {'present': False}], tracks, snap(target(44.0, ghost=True)))
  assert not xr.active[0] and xr.ended[0] == 'xcp_lost'
  # camera track returns: bridge cleared with a reason
  xr = XcpRangeAuthority()
  tracks = {7: xcp_track()}
  run(xr, [lead(40.0, radar=True), {'present': False}], tracks, snap(target(44.0)))
  tracks.clear()
  run(xr, [lead(45.0, radar=False), {'present': False}], tracks, snap(target(44.0)))
  tracks[7] = xcp_track()
  run(xr, [lead(45.0, radar=True), {'present': False}], tracks, snap(target(44.0)))
  assert not xr.active[0] and xr.ended[0] == 'camera_returned'


def test_track_range_history_stays_on_camera_series():
  t = Track(1, 10.0, KALMAN_PARAMS)
  t.update(52.0, 0.0, -1.0, 10.0, True, True, hist_d_rel=50.0)
  assert t.dRel == 52.0 and list(t.range_history) == [50.0]


def _handoff(d_new, n=XCP_RANGE_BLEND_FRAMES + 1):
  xr = XcpRangeAuthority()
  tracks = {7: Track(7, 13.0, KALMAN_PARAMS)}
  run(xr, [lead(40.0, radar=True), {'present': False}], tracks, None)
  return [run(xr, [lead(d_new, radar=False), {'present': False}], tracks, None)[0]['dRel'] for _ in range(n)]


def test_skip_nearer_handoff_jumps_in_one_frame(monkeypatch):
  monkeypatch.setattr(radar_mod, 'XCP_BLEND_SKIP_NEARER', True)
  out = _handoff(34.0)
  assert out[0] == pytest.approx(34.0) and all(d == pytest.approx(34.0) for d in out)


def test_skip_nearer_within_margin_still_blends(monkeypatch):
  monkeypatch.setattr(radar_mod, 'XCP_BLEND_SKIP_NEARER', True)
  out = _handoff(39.7)  # only 0.3 m nearer: below the margin
  assert out[0] == pytest.approx(40.0 + (39.7 - 40.0) * 0.1)


def test_skip_nearer_farther_handoff_still_blends_over_10_frames(monkeypatch):
  monkeypatch.setattr(radar_mod, 'XCP_BLEND_SKIP_NEARER', True)
  out = _handoff(46.0)
  assert [round(d, 6) for d in out[:XCP_RANGE_BLEND_FRAMES]] == [round(40.0 + 6.0 * (k + 1) / XCP_RANGE_BLEND_FRAMES, 6) for k in range(XCP_RANGE_BLEND_FRAMES)]
  assert out[-1] == pytest.approx(46.0)


def test_skip_flag_off_nearer_handoff_blends_as_before():
  assert radar_mod.XCP_BLEND_SKIP_NEARER is False
  out = _handoff(34.0)
  assert out[0] == pytest.approx(40.0 - 6.0 * 0.1) and out[XCP_RANGE_BLEND_FRAMES - 1] == pytest.approx(34.0)
  assert all(b < a for a, b in zip(out[:XCP_RANGE_BLEND_FRAMES], out[1:XCP_RANGE_BLEND_FRAMES], strict=False))


# --- XCP_LOWSPEED_NEARER: min(XCP, vision) dRel behind a slow/stopped lead (replay only; static unit tests) ---
class _ModelLead:
  def __init__(self, d, v_abs=0.0, prob=0.9):
    self.x, self.v, self.prob = [d + radar_mod.RADAR_TO_CAMERA], [v_abs + 0.0], prob  # model_v_ego = V_EGO below, so lead.v is the absolute speed


def _xcp_lead(d, *, v_abs=0.0):
  return lead(d, radar=True, v=v_abs - V_EGO)


def _xcp_tracks():
  return {7: xcp_track(40.0)}


def _guard_run(xr, d_xcp, vision, *, v_abs=0.0, tracks=None, n=1):
  tracks = tracks if tracks is not None else _xcp_tracks()
  ml = [vision, _ModelLead(0.0, prob=0.0)]
  return [xr.apply([_xcp_lead(d_xcp, v_abs=v_abs), {'present': False}], tracks, None, V_EGO, ml, V_EGO)[0]['dRel'] for _ in range(n)]


def test_guard_xcp_farther_stopped_lead_publishes_vision_d():
  xr = XcpRangeAuthority()
  out = _guard_run(xr, 10.2, _ModelLead(5.0), n=2 * XCP_RANGE_BLEND_FRAMES)
  assert out[-1] == pytest.approx(5.0) and xr.guard[0] and xr.src[0] == 'xcp'
  assert all(d <= 10.2 + 1e-9 for d in out)


def test_guard_xcp_nearer_stopped_lead_publishes_xcp_d():
  xr = XcpRangeAuthority()
  out = _guard_run(xr, 4.0, _ModelLead(5.5), n=2 * XCP_RANGE_BLEND_FRAMES)
  assert all(d == pytest.approx(4.0) for d in out) and xr.guard[0]


def test_guard_moving_lead_leaves_xcp_d_unchanged():
  xr = XcpRangeAuthority()
  out = _guard_run(xr, 10.2, _ModelLead(5.0, v_abs=radar_mod.XCP_LOWSPEED_VLEAD + 0.5), v_abs=radar_mod.XCP_LOWSPEED_VLEAD + 0.5, n=3)
  assert all(d == pytest.approx(10.2) for d in out) and not xr.guard[0]


def test_guard_needs_vision_lead_and_range_limit():
  xr = XcpRangeAuthority()
  assert _guard_run(xr, 10.2, _ModelLead(5.0, prob=0.4))[0] == pytest.approx(10.2) and not xr.guard[0]  # no vision lead
  xr = XcpRangeAuthority()
  assert _guard_run(xr, 40.0, _ModelLead(30.0))[0] == pytest.approx(40.0) and not xr.guard[0]  # both beyond XCP_LOWSPEED_MAX_D


def test_guard_authority_off_does_nothing(monkeypatch):
  monkeypatch.setattr(radar_mod, 'XCP_LOWSPEED_NEARER', False)
  xr = XcpRangeAuthority()
  assert all(d == pytest.approx(10.2) for d in _guard_run(xr, 10.2, _ModelLead(5.0), n=3))
  # authority off: BoschALeadPolicy never calls XcpRangeAuthority.apply (self.xcp_assist and XCP_RANGE_AUTHORITY), so the guard has no entry point
  import inspect
  src = inspect.getsource(radar_mod.BoschALeadPolicy.leads)
  assert 'if self.xcp_assist and XCP_RANGE_AUTHORITY:\n      output = self.xcp_range.apply(' in src


def test_guard_not_active_for_camera_or_vision_lead():
  xr = XcpRangeAuthority()
  tracks = {7: Track(7, 13.0, KALMAN_PARAMS)}  # no xcp_active: camera-sourced lead
  out = xr.apply([lead(10.2, radar=True), {'present': False}], tracks, None, V_EGO, [_ModelLead(5.0), _ModelLead(0, prob=0)], V_EGO)
  assert out[0]['dRel'] == pytest.approx(10.2) and not xr.guard[0]


def test_guard_release_goes_through_the_blend_not_a_step():
  xr = XcpRangeAuthority()
  tracks = _xcp_tracks()
  _guard_run(xr, 10.2, _ModelLead(5.0), tracks=tracks, n=2 * XCP_RANGE_BLEND_FRAMES)  # settled on vision d = 5.0
  rel = _guard_run(xr, 10.2, _ModelLead(5.0, v_abs=3.0), v_abs=3.0, tracks=tracks, n=XCP_RANGE_BLEND_FRAMES + 2)  # lead moves off: guard releases
  assert not xr.guard[0]
  assert rel[0] == pytest.approx(5.0 + 5.2 / XCP_RANGE_BLEND_FRAMES)  # first release frame moves one blend step, not to 10.2
  assert all(b > a for a, b in zip(rel[:XCP_RANGE_BLEND_FRAMES], rel[1:XCP_RANGE_BLEND_FRAMES], strict=False))
  assert rel[XCP_RANGE_BLEND_FRAMES - 1] == pytest.approx(10.2) and rel[-1] == pytest.approx(10.2)
  assert max(abs(b - a) for a, b in zip(rel, rel[1:], strict=False)) <= 5.2 / XCP_RANGE_BLEND_FRAMES + 1e-9


def test_guard_never_publishes_farther_than_authority_alone():
  import random
  rnd = random.Random(3)
  g, ref = XcpRangeAuthority(), XcpRangeAuthority()
  tracks = _xcp_tracks()
  for k in range(300):
    d = 8.0 + rnd.uniform(-1, 6) if k % 50 < 35 else 30.0
    vis, v = _ModelLead(d - rnd.uniform(-2, 6), v_abs=rnd.choice([0.0, 0.0, 2.5]), prob=rnd.choice([0.9, 0.9, 0.3])), rnd.choice([0.0, 0.0, 2.5])
    og = g.apply([_xcp_lead(d, v_abs=v), {'present': False}], tracks, None, V_EGO, [vis, _ModelLead(0, prob=0)], V_EGO)[0]['dRel']
    radar_mod.XCP_LOWSPEED_NEARER = False
    try:
      orf = ref.apply([_xcp_lead(d, v_abs=v), {'present': False}], tracks, None, V_EGO, [vis, _ModelLead(0, prob=0)], V_EGO)[0]['dRel']
    finally:
      radar_mod.XCP_LOWSPEED_NEARER = True
    assert og <= orf + 1e-9


# LEAD_STAB_KIN_BLEND (replay prototype, not road tested): vRel/vLead/vLeadK/aLeadK ramp across a source handoff.
def _kin_run(handoff: bool, v_new: float, a_new: float, n: int = 12):
  xr = XcpRangeAuthority()
  tracks = {7: Track(7, 13.0, KALMAN_PARAMS)}
  for _ in range(5):  # settled vision lead
    run(xr, [lead(40.0, radar=False, v=-3.0, a=-1.0), {'present': False}], tracks, None)
  outs = []
  for k in range(n):
    out = run(xr, [lead(40.0 - 0.2 * k, radar=handoff, v=v_new, a=a_new), {'present': False}], tracks, None)[0]
    outs.append(out)
  return outs


def test_handoff_step_in_kinematics_is_smoothed():
  outs = _kin_run(True, -4.5, -3.0)
  v = [o['vRel'] for o in outs]
  a = [o['aLeadK'] for o in outs]
  assert v[0] > -3.4 and a[0] > -1.5            # not a one-cycle step to -4.5 / -3.0
  assert all(y <= x + 1e-9 for x, y in zip(v, v[1:], strict=False))  # monotone toward the source
  assert v[-1] == pytest.approx(-4.5) and a[-1] == pytest.approx(-3.0)


def test_sustained_true_step_reaches_90pct_within_half_second():
  outs = _kin_run(True, -6.0, -3.0, n=int(0.5 / DT_MDL))
  frac = (-3.0 - outs[-1]['vRel']) / (-3.0 - -6.0)
  assert frac >= 0.9
  assert outs[-1]['vLeadK'] == pytest.approx(V_EGO - 6.0, abs=0.3)


def test_kin_blend_off_publishes_the_step_and_no_handoff_no_smoothing(monkeypatch):
  monkeypatch.setattr(radar_mod, 'LEAD_STAB_KIN_BLEND', False)
  assert _kin_run(True, -4.5, -3.0)[0]['vRel'] == pytest.approx(-4.5)
  monkeypatch.setattr(radar_mod, 'LEAD_STAB_KIN_BLEND', True)
  assert _kin_run(False, -4.5, -3.0)[0]['vRel'] == pytest.approx(-4.5)  # same source: a real step passes unchanged


def test_clearly_nearer_lead_passes_unramped():
  xr = XcpRangeAuthority()
  tracks = {7: Track(7, 13.0, KALMAN_PARAMS)}
  for _ in range(5):
    run(xr, [lead(40.0, radar=False, v=-3.0, a=-1.0), {'present': False}], tracks, None)
  out = run(xr, [lead(30.0, radar=True, v=-6.0, a=-3.0), {'present': False}], tracks, None)[0]  # handoff AND 10 m nearer
  assert out['vRel'] == pytest.approx(-6.0) and out['aLeadK'] == pytest.approx(-3.0)


# --- LEAD_STAB_XCP_LINK_KEEP (replay only): a locked XCP match survives the exit gates while its op_track_id link is recent --------------------
def _lk_setup(monkeypatch, on=True):
  from collections import deque
  from types import SimpleNamespace
  from opendbc.car.honda.bosch_a_radar import BOSCH_A_FREQ_HZ
  from openpilot.starpilot.car.honda.radar import BoschALeadPolicy
  monkeypatch.setattr(radar_mod, 'LEAD_STAB_XCP_LINK_KEEP', on)
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = SimpleNamespace(ready=True, v_ego=20.0, v_ego_hist=deque([20.0], maxlen=4), tracks={}, kalman_params=KalmanParams(1.0 / BOSCH_A_FREQ_HZ))
  frame = [0]

  def step(t_s, targets, pd=28.0, py=0.2, vis=()):
    frame[0] += 1
    t_ns = int(t_s * 1e9)

    class SM(dict):
      pass
    leads = [SimpleNamespace(x=[v + radar_mod.RADAR_TO_CAMERA], prob=0.9) for v in vis]
    sm = SM({'carState': SimpleNamespace(aEgo=0.0, standstill=False), 'modelV2': SimpleNamespace(leadsV3=leads)})
    sm.recv_frame = {'radarTracks': frame[0]}
    sm.logMonoTime = {'radarTracks': t_ns, 'modelV2': t_ns}
    pt = SimpleNamespace(trackId=22, dRel=pd, yRel=py, vRel=-2.0, deprecated=SimpleNamespace(measured=True))
    targets = [dict(x, kin_updated_ns=t_ns - 20_000_000, kin_changed_ns=t_ns - 20_000_000, lat_updated_ns=t_ns - 20_000_000) for x in targets]
    pol.set_xcp_snapshot({'mono_ns': t_ns, 'targets': targets, 'tracks_by_op_id': {}})
    pol.update_tracks(sm, SimpleNamespace(points=[pt]), rad)
    return rad.tracks[22]
  return step


def _lk_t(d, *, op=22, slot=4, **kw):
  t = {'slot': slot, 'rtid': 70 + slot, 'age': 30, 'stage': 'measured', 'ghost': False, 'flags': 0, 'dRel_m': d, 'yRel_m': 0.4, 'vRel_mps': -3.2,
       'ax_mps2': -0.4, 'kin_age_ms': 40.0, 'lat_valid': True, 'op_track_id': op}
  t.update(kw)
  return t


def test_link_keep_holds_match_inside_grace_window(monkeypatch):
  step = _lk_setup(monkeypatch)
  assert step(10.00, [_lk_t(28.2)]).xcp_active
  for k in range(1, 9):  # +0.1..0.8 s: target 10 m farther than the camera point (normal exit gate ~5 m), link already gone
    tr = step(10.0 + 0.1 * k, [_lk_t(38.0, op=None)])
    assert tr.xcp_active and tr.vRel == pytest.approx(-3.2)


def test_link_keep_drops_when_link_is_stale(monkeypatch):
  step = _lk_setup(monkeypatch)
  step(10.00, [_lk_t(28.2)])
  assert step(10.50, [_lk_t(38.0, op=None)]).xcp_active
  tr = step(11.10, [_lk_t(38.0, op=None)])  # 1.1 s since the link was last seen
  assert not tr.xcp_active and tr.vRel == pytest.approx(-2.0)


@pytest.mark.parametrize('kw', [{'stage': 'coasting'}, {'kin_age_ms': 160.0}])
def test_link_keep_drops_when_target_not_fresh_measured(monkeypatch, kw):
  monkeypatch.setattr(radar_mod, 'XCP_DROPOUT_HOLD', False)  # a coasting target is a dropout the hold covers (test_xcp_low_conf_and_dropout_hold)
  step = _lk_setup(monkeypatch)
  step(10.00, [_lk_t(28.2)])
  assert not step(10.20, [_lk_t(38.0, op=None, **kw)]).xcp_active


@pytest.mark.parametrize('d, y', [(41.0, 0.4), (38.0, 3.2)])  # dd 13 > cap 12.5, dy 3.0 > 2.8
def test_link_keep_drops_past_the_cap(monkeypatch, d, y):
  step = _lk_setup(monkeypatch)
  step(10.00, [_lk_t(28.2)])
  assert not step(10.20, [_lk_t(d, op=None, yRel_m=y)], py=0.2).xcp_active


def test_link_keep_nearer_xcp_target_is_not_kept_and_new_nearer_source_preempts(monkeypatch):
  step = _lk_setup(monkeypatch)
  step(10.00, [_lk_t(28.2)])
  assert not step(10.20, [_lk_t(20.0, op=None)]).xcp_active  # XCP 8 m nearer than the camera point and outside the normal gates
  step2 = _lk_setup(monkeypatch)
  step2(10.00, [_lk_t(28.2)])
  tr = step2(10.20, [_lk_t(38.0, op=None), _lk_t(28.5, slot=9, op=22, vRel_mps=-1.0)])  # a normally-qualifying source wins over the kept one
  assert tr.xcp_active and tr.last_xcp_match['slot'] == 9


def test_link_keep_flag_off_is_unchanged(monkeypatch):
  step = _lk_setup(monkeypatch, on=False)
  step(10.00, [_lk_t(28.2)])
  tr = step(10.20, [_lk_t(38.0, op=None)])
  assert not tr.xcp_active and tr.vRel == pytest.approx(-2.0)


# LINK_KEEP agree gate (OoLogan R1 t=241.78: off-path kept XCP ran 6-12 m long vs vision): never lengthen vs vision; off-path needs agreeing vision
def _lk_lock(monkeypatch, py):
  step = _lk_setup(monkeypatch)
  step(10.00, [_lk_t(28.2, yRel_m=py)], py=py)
  return step


def test_link_keep_off_path_without_agreeing_vision_is_dropped(monkeypatch):
  step = _lk_lock(monkeypatch, 2.5)
  assert not step(10.20, [_lk_t(38.0, op=None, yRel_m=2.5)], py=2.5).xcp_active  # no vision at all
  step = _lk_lock(monkeypatch, 2.5)
  assert not step(10.20, [_lk_t(38.0, op=None, yRel_m=2.5)], py=2.5, vis=[28.0]).xcp_active  # vision nearer than XCP by > tol


def test_link_keep_off_path_with_agreeing_vision_is_kept(monkeypatch):
  step = _lk_lock(monkeypatch, 2.5)
  tr = step(10.20, [_lk_t(38.0, op=None, yRel_m=2.5)], py=2.5, vis=[36.0])  # |38-36| = 2 <= max(3.0, 0.08*38)
  assert tr.xcp_active and tr.vRel == pytest.approx(-3.2)


def test_link_keep_in_path_vision_nearer_than_tol_is_dropped(monkeypatch):
  step = _lk_lock(monkeypatch, 0.2)
  assert not step(10.20, [_lk_t(38.0, op=None)], py=0.2, vis=[30.0]).xcp_active  # XCP 8 m longer than vision


def test_link_keep_in_path_without_vision_is_kept(monkeypatch):
  step = _lk_lock(monkeypatch, 0.2)
  assert step(10.20, [_lk_t(38.0, op=None)], py=0.2).xcp_active
