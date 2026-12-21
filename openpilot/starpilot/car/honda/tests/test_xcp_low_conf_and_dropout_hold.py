"""XCP_ACCEPT_LOW_CONF and XCP_DROPOUT_HOLD (CR-V route 1d0dbbb037cf4572/0000001d--f6f5f505d1: leadOne flipped camera <-> XCP behind
60-120 m leads). Static unit tests through BoschALeadPolicy.update_tracks; no Params/UI imports so they run on x86."""
from collections import deque
from types import SimpleNamespace

import pytest

import openpilot.starpilot.car.honda.radar as radar_mod
from opendbc.car.honda.bosch_a_radar import BOSCH_A_FREQ_HZ
from openpilot.selfdrive.controls.radard import KalmanParams
from openpilot.starpilot.car.honda.radar import BoschALeadPolicy, _xcp_flags_reject

V_EGO = 30.0
PD = 73.0       # camera-list point range (reads short, within the 5 m near-release)
XD = 76.0       # XCP range of the same lead
XV = -1.0       # XCP vRel
PV = -2.0       # camera-list vRel (a little more closing, under the 3 m/s dv gate)


def _setup(monkeypatch, *, low_conf=True, hold=True):
  monkeypatch.setattr(radar_mod, 'XCP_ACCEPT_LOW_CONF', low_conf)
  monkeypatch.setattr(radar_mod, 'XCP_DROPOUT_HOLD', hold)
  monkeypatch.setattr(radar_mod, 'XCP_VISION_CORROBORATE', False)  # the dd entry band alone, no vision in these steps
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = SimpleNamespace(ready=True, v_ego=V_EGO, v_ego_hist=deque([V_EGO], maxlen=4), tracks={},
                        kalman_params=KalmanParams(1.0 / BOSCH_A_FREQ_HZ))
  frame = [0]

  def step(t_s, targets, *, pd=PD, pv=PV, py=0.2, vis=(), extra=()):
    frame[0] += 1
    t_ns = int(t_s * 1e9)

    class SM(dict):
      pass
    leads = [SimpleNamespace(x=[v + radar_mod.RADAR_TO_CAMERA], prob=0.9) for v in vis]
    sm = SM({'carState': SimpleNamespace(aEgo=0.0, standstill=False), 'modelV2': SimpleNamespace(leadsV3=leads)})
    sm.recv_frame = {'radarTracks': frame[0]}
    sm.logMonoTime = {'radarTracks': t_ns, 'modelV2': t_ns}
    pt = SimpleNamespace(trackId=22, dRel=pd, yRel=py, vRel=pv, deprecated=SimpleNamespace(measured=True))
    targets = [dict(x, kin_updated_ns=t_ns - 20_000_000, kin_changed_ns=t_ns - 20_000_000, lat_updated_ns=t_ns - 20_000_000) for x in targets]
    pol.set_xcp_snapshot({'mono_ns': t_ns, 'targets': targets, 'tracks_by_op_id': {}})
    pts = [pt] + [SimpleNamespace(trackId=i, dRel=d, yRel=y, vRel=v, deprecated=SimpleNamespace(measured=True)) for i, d, y, v in extra]
    pol.update_tracks(sm, SimpleNamespace(points=pts), rad)
    return rad.tracks[22]
  return step


def _t(d=XD, **kw):
  t = {'slot': 4, 'rtid': 74, 'age': 30, 'stage': 'measured', 'ghost': False, 'flags': 0xE0C0, 'dRel_m': d, 'yRel_m': 0.3,
       'vRel_mps': XV, 'ax_mps2': 0.0, 'kin_age_ms': 40.0, 'lat_valid': True, 'op_track_id': 22}
  t.update(kw)
  return t


# --- XCP_ACCEPT_LOW_CONF ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('flags, low_conf, rejected', [
  (0xE0C0, True, False), (0xE840, True, False),   # med / high band
  (0xF040, True, False),                          # low band (0x1000 alone): accepted with the flag
  (0xF040, False, True),                          # flag off: the prior 0x1020 gate
  (0xE060, True, True), (0xE060, False, True),    # ghost bit 0x0020: always rejected
])
def test_flags_gate(monkeypatch, flags, low_conf, rejected):
  monkeypatch.setattr(radar_mod, 'XCP_ACCEPT_LOW_CONF', low_conf)
  assert _xcp_flags_reject({'flags': flags}) is rejected


def test_ghost_marker_rejects_regardless_of_flags(monkeypatch):
  monkeypatch.setattr(radar_mod, 'XCP_ACCEPT_LOW_CONF', True)
  assert _xcp_flags_reject({'flags': 0xE0C0, 'ghost': True})


def test_low_confidence_target_locks_and_publishes_xcp_range(monkeypatch):
  step = _setup(monkeypatch)
  tr = step(10.0, [_t(flags=0xF040)])
  assert tr.xcp_active and tr.dRel == pytest.approx(XD) and tr.vRel == pytest.approx(XV)


def test_low_confidence_target_refused_with_flag_off(monkeypatch):
  step = _setup(monkeypatch, low_conf=False)
  tr = step(10.0, [_t(flags=0xF040)])
  assert not tr.xcp_active and tr.dRel == pytest.approx(PD)


def test_lock_survives_flag_turning_low_confidence(monkeypatch):
  # route 0000001d bookmark 5: the locked target's flags went 0xE0C0 -> 0xF040 and the lock dropped to the camera point
  step = _setup(monkeypatch)
  assert step(10.0, [_t()]).xcp_active
  for k in range(1, 20):
    tr = step(10.0 + 0.05 * k, [_t(flags=0xF040)])
    assert tr.xcp_active and tr.dRel == pytest.approx(XD)


# --- XCP_DROPOUT_HOLD ------------------------------------------------------------------------------------------------------------------------
def _locked(monkeypatch, **kw):
  step = _setup(monkeypatch, **kw)
  assert step(10.0, [_t()]).xcp_active
  return step


def test_missing_target_holds_xcp_range_advanced_by_its_vrel(monkeypatch):
  step = _locked(monkeypatch)
  for k in (1, 10, 20):
    tr = step(10.0 + 0.05 * k, [])
    assert tr.xcp_active
    assert tr.dRel == pytest.approx(XD + XV * 0.05 * k, abs=1e-6)
    assert tr.vRel == pytest.approx(XV, abs=0.05)


def test_hold_expires_after_the_window(monkeypatch):
  step = _locked(monkeypatch)
  assert step(10.0 + radar_mod.XCP_DROPOUT_HOLD_S - 0.05, []).xcp_active
  tr = step(10.0 + radar_mod.XCP_DROPOUT_HOLD_S + 0.05, [])
  assert not tr.xcp_active and tr.dRel == pytest.approx(PD)


def test_target_back_after_a_dropout_resumes_without_handoff(monkeypatch):
  step = _locked(monkeypatch)
  step(10.3, [])
  tr = step(10.6, [_t(d=XD - 0.3)])
  assert tr.xcp_active and tr.dRel == pytest.approx(XD - 0.3)


@pytest.mark.parametrize('kw', [{'stage': 'coasting'}, {'kin_age_ms': 250.0}])
def test_stale_or_unmeasured_target_is_a_dropout(monkeypatch, kw):
  step = _locked(monkeypatch)
  tr = step(10.2, [_t(**kw)])
  assert tr.xcp_active and tr.dRel == pytest.approx(XD + XV * 0.2, abs=1e-6)


def test_fresh_target_the_gates_refuse_is_not_held(monkeypatch):
  monkeypatch.setattr(radar_mod, 'LEAD_STAB_XCP_LINK_KEEP', False)
  step = _locked(monkeypatch)
  tr = step(10.05, [_t(d=XD + 20.0)])  # XCP still reads it, 26 m past the camera point: the dd gate decides, the hold does not override
  assert not tr.xcp_active and tr.dRel == pytest.approx(PD)


def test_nearer_camera_point_ends_the_hold(monkeypatch):
  step = _locked(monkeypatch)
  tr = step(10.05, [], pd=XD - 6.0)  # camera point >5 m nearer than the held range, no vision: the closer reading wins
  assert not tr.xcp_active and tr.dRel == pytest.approx(XD - 6.0)


def test_nearer_vision_lead_ends_the_hold(monkeypatch):
  step = _locked(monkeypatch)
  tr = step(10.05, [], pd=XD - 1.0, vis=[XD - 7.0])
  assert not tr.xcp_active


def test_camera_nearer_but_vision_agreeing_with_xcp_keeps_the_hold(monkeypatch):
  step = _locked(monkeypatch)
  tr = step(10.05, [], pd=XD - 8.0, vis=[XD - 1.0])  # the camera point is the outlier (same rule as the near-release)
  assert tr.xcp_active


def test_faster_closing_camera_point_ends_the_hold(monkeypatch):
  step = _locked(monkeypatch)
  tr = step(10.05, [], pv=XV - 3.5)
  assert not tr.xcp_active and tr.vRel == pytest.approx(XV - 3.5)


def test_point_leaving_the_lane_ends_the_hold(monkeypatch):
  step = _locked(monkeypatch)
  assert not step(10.05, [], py=2.0).xcp_active


def test_slot_taken_by_another_track_ends_the_hold(monkeypatch):
  step = _locked(monkeypatch)
  # the same XCP slot now matches a second camera point (track 23, op_track_id 23) and fails track 22's gates: no duplicate hold on 22
  tr = step(10.05, [_t(d=XD + 20.0, op_track_id=23)], extra=[(23, XD + 20.0, 0.3, XV)])
  assert not tr.xcp_active


def test_hold_flag_off_drops_at_once(monkeypatch):
  step = _locked(monkeypatch, hold=False)
  tr = step(10.05, [])
  assert not tr.xcp_active and tr.dRel == pytest.approx(PD)
