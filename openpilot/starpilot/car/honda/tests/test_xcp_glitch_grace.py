"""C-015 camera-bank glitch grace in the XCP dv gate (static unit tests; no Params/UI imports so they run on x86)."""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from opendbc.car.honda.bosch_a_radar import BOSCH_A_FREQ_HZ
from openpilot.starpilot.car.honda.radar import BoschALeadPolicy


class _DummyKalman:
  def __init__(self, dt: float):
    from openpilot.selfdrive.controls.radard import KalmanParams
    kp = KalmanParams(dt)
    self.A, self.C, self.K = kp.A, kp.C, kp.K


def _dummy_radar():
  return SimpleNamespace(ready=True, v_ego=20.0, v_ego_hist=deque([20.0], maxlen=4), tracks={},
                         kalman_params=_DummyKalman(1.0 / BOSCH_A_FREQ_HZ))


@pytest.fixture(autouse=True)
def _isolate_glitch_gate_from_link_keep(monkeypatch):
  # LINK_KEEP is now on by default; these fixtures carry op_track_id == trackId, so it would keep the match past the dv gate for its own 1.0 s
  # link grace and mask the glitch-hold timing under test. Pin it off here so the file keeps testing the dv gate alone.
  import openpilot.starpilot.car.honda.radar as radar_mod
  monkeypatch.setattr(radar_mod, "LEAD_STAB_XCP_LINK_KEEP", False)


def _make_sm(mono_ns: int, *, frame: int = 1):
  class _SM(dict):
    def __init__(self):
      super().__init__({"carState": SimpleNamespace(aEgo=0.0, standstill=False), "modelV2": SimpleNamespace(leadsV3=[])})
      self.recv_frame = {"radarTracks": frame}
      self.logMonoTime = {"radarTracks": mono_ns, "modelV2": mono_ns}
  return _SM()


def _make_point(track_id, d_rel, y_rel, v_rel):
  return SimpleNamespace(trackId=track_id, dRel=d_rel, yRel=y_rel, vRel=v_rel, deprecated=SimpleNamespace(measured=True))


def _glitch_run(bank_v, *, xcp_v=-1.0, lock_steps=25, kin_age_ms=20.0, slot_at=None, monkeypatch=None):
  """Drive 50 ms steps: lock_steps with bank == XCP, then one step per bank_v entry (XCP stays smooth). Returns per-step (xcp_active, aLeadK, vLeadK)."""
  t0 = 90_000_000_000
  pol = BoschALeadPolicy(xcp_assist=True, xcp_path=None)
  rad = _dummy_radar()
  rad.v_ego = 12.0
  rad.v_ego_hist.appendleft(12.0)
  out = []
  seq = [xcp_v] * lock_steps + list(bank_v)
  for i, pv in enumerate(seq):
    ts = t0 + i * 50_000_000
    slot = 34 if (slot_at is not None and i >= slot_at) else 11
    t = {
      "slot": slot, "rtid": 781, "op_track_id": 34, "stage": "measured", "kin_age_ms": kin_age_ms if i >= lock_steps else 15.0,
      "kin_updated_ns": ts, "lat_valid": True, "ghost": False, "flags": 0xE0C0, "age": 40,
      "dRel_m": 40.0 + 0.01 * i, "yRel_m": 0.1, "vRel_mps": xcp_v + 0.001 * i, "ax_mps2": 0.0,
    }
    rr = SimpleNamespace(points=[_make_point(34, 40.0, 0.1, pv)])
    pol.set_xcp_snapshot({"mono_ns": ts, "tracks_by_op_id": {"34": t}, "targets": [t]})
    pol.update_tracks(_make_sm(ts, frame=i + 1), rr, rad)
    tr = rad.tracks[34]
    out.append((tr.xcp_active, tr.aLeadK, tr.vLeadK))
  return out[lock_steps:]


def test_xcp_glitch_grace_reverting_bank_glitch_does_not_pin_alead():
  # bank dips 4 m/s more closing than XCP for 0.3 s (6 steps) then reverts: XCP assist and its smooth aLeadK are kept
  out = _glitch_run([-5.0] * 6 + [-1.0] * 6)
  assert all(active for active, _, _ in out)
  assert min(a for _, a, _ in out) > -0.5


def test_xcp_glitch_grace_persisting_bank_wins_within_hold():
  out = _glitch_run([-5.0] * 20)
  active = [a for a, _, _ in out]
  assert active[0] and active[8] and not active[11]          # held ~0.5 s from onset (step 0), gone by 0.55 s
  assert abs(out[-1][2] - (12.0 - 5.0)) < 1.0                # then the bank is the estimate (plain dv gate resumed)


def test_xcp_glitch_grace_needs_lock_fresh_xcp_and_same_slot():
  # not locked long enough (0.5 s): dropped at the first glitch frame, as before
  assert not _glitch_run([-5.0] * 3, lock_steps=10)[0][0]
  # stale XCP kin (> 200 ms) at the glitch: no match at all
  assert not _glitch_run([-5.0] * 3, kin_age_ms=250.0)[0][0]
  # slot change at the glitch: re-lock restarts, the new slot is not locked so the dv gate rejects it
  assert not _glitch_run([-5.0] * 3, slot_at=25)[0][0]
  # glitch larger than the locked-closing 8 m/s cap is never held
  assert not _glitch_run([-10.0] * 3)[0][0]


def test_xcp_glitch_grace_off_when_lock_never_reached(monkeypatch):
  import openpilot.starpilot.car.honda.radar as radar_mod
  monkeypatch.setattr(radar_mod, "XCP_ASSIST_GLITCH_LOCK_S", 1e9)
  out = _glitch_run([-5.0] * 6 + [-1.0] * 6)
  assert not out[0][0]                                       # old behavior: drop, reseed from the glitching bank KF


def test_xcp_more_closing_than_bank_path_unchanged():
  t = _glitch_run([2.0] * 4, xcp_v=-3.0)                     # XCP 5 m/s MORE closing than the bank: existing locked-closing path
  assert all(active for active, _, _ in t)
