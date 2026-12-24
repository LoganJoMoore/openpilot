"""XCP_NEARER_PAIR: the camera-list point and the vision lead agree on a nearer range than XCP (route 00000028 26:23-26:31)."""
from types import SimpleNamespace

import pytest

import openpilot.starpilot.car.honda.radar as radar_mod
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.radard import KalmanParams
from openpilot.starpilot.car.honda.radar import RADAR_TO_CAMERA, Track, XcpRangeAuthority

V_EGO = 25.0


@pytest.fixture(autouse=True)
def _no_lead_range(monkeypatch):
  # These tests pin the stages before XCP_LEAD_RANGE (test_xcp_lead_range.py), which sets the final range.
  monkeypatch.setattr(radar_mod, 'XCP_LEAD_RANGE', False)


def step(xr, xcp, point, vision, prob=0.99, active=True):
  track = Track(8, V_EGO, KalmanParams(DT_MDL))
  track.update(xcp, 0.0, -0.5, V_EGO - 0.5, True, True, hist_d_rel=point)
  track.xcp_active = active
  out = {'present': True, 'radar': True, 'radarTrackId': 8, 'dRel': xcp, 'yRel': 0.0, 'vRel': -0.5, 'vLead': V_EGO - 0.5,
         'vLeadK': V_EGO - 0.5, 'aLeadK': 0.0, 'aLeadTau': 0.4, 'modelProb': prob, 'deprecated': {'fcw': False}}
  m = SimpleNamespace(prob=prob, x=[vision + RADAR_TO_CAMERA], y=[0.0], v=[V_EGO - 0.5])
  return xr.apply([out, {'present': False}], {8: track}, None, V_EGO, [m, m], V_EGO)[0]


def settle(xr, *args, seconds=1.5, **kw):
  for _ in range(round(seconds / DT_MDL)):
    out = step(xr, *args, **kw)
  return out


def test_agreeing_pair_bounds_a_long_xcp_range():
  out = settle(XcpRangeAuthority(), 31.0, 26.5, 26.0)
  assert out['dRel'] == pytest.approx(26.5)  # the farther of the two
  assert out['vRel'] == -0.5 and out['radar'] and out['radarTrackId'] == 8


def test_flag_off_keeps_xcp(monkeypatch):
  monkeypatch.setattr(radar_mod, 'XCP_NEARER_PAIR', False)
  assert settle(XcpRangeAuthority(), 31.0, 26.5, 26.0)['dRel'] == pytest.approx(31.0)


@pytest.mark.parametrize('xcp,point,vision,prob', [
  (68.5, 56.0, 68.7, 0.99),  # vision backs XCP: the camera list is the short one (route 0000001b)
  (31.0, 30.5, 26.0, 0.99),  # the point backs XCP
  (31.0, 25.0, 29.0, 0.99),  # the two do not agree with each other
  (31.0, 29.8, 29.6, 0.99),  # inside the normal spread
  (31.0, 26.5, 26.0, 0.1),   # no confident vision lead
  (26.0, 31.0, 31.0, 0.99),  # XCP is the nearer one: never lengthened
])
def test_xcp_keeps_the_range_otherwise(xcp, point, vision, prob):
  assert settle(XcpRangeAuthority(), xcp, point, vision, prob=prob)['dRel'] == pytest.approx(xcp)


def test_one_frame_glitch_does_nothing_and_entry_is_gradual():
  xr = XcpRangeAuthority()
  settle(xr, 31.0, 31.0, 31.0)
  step(xr, 31.0, 26.0, 26.0)
  assert settle(xr, 31.0, 31.0, 31.0, seconds=0.5)['dRel'] == pytest.approx(31.0)
  d = [step(xr, 31.0, 26.0, 26.0)['dRel'] for _ in range(30)]
  assert max(a - b for a, b in zip(d, d[1:], strict=False)) < 0.6 and d[-1] == pytest.approx(26.0)


def test_slot_flip_back_to_the_long_reading_does_not_lengthen_the_range():
  xr = XcpRangeAuthority()
  settle(xr, 31.0, 26.5, 26.0)
  settle(xr, 26.2, 26.5, 26.0, seconds=1.0)  # the firmware moves the lead to the good slot ...
  assert max(step(xr, 31.0, 26.5, 26.0)['dRel'] for _ in range(20)) <= 26.5 + 1e-6  # ... and back: held at once


def test_only_acts_on_an_xcp_range():
  assert settle(XcpRangeAuthority(), 31.0, 26.5, 26.0, active=False)['dRel'] == pytest.approx(31.0)
