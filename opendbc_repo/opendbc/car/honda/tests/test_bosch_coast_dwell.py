"""Coast dwell (2026-12-13): coast is held for BOSCH_A_COAST_DWELL_S against a gas request that is only slightly above the
coast force, so planner noise does not flip gas -> coast -> gas. Static tests only (no road evidence)."""
from opendbc.car.honda import bosch_longitudinal as BL
from opendbc.car.honda.bosch_longitudinal import (BOSCH_A_COAST_DWELL_OVERRIDE_MARGIN, BOSCH_A_COAST_DWELL_S,
                                                  BOSCH_A_COAST_RESUME_MARGIN, get_honda_bosch_coast_force)
from opendbc.car.honda.tests.test_bosch_coast_softstart import DT, V, frame, make

COAST_ACCEL = -0.3   # force -0.263 at V: gas off, coast starts
BLIP = 0.0           # force +0.037 = coast force + 0.20: above the resume margin (0.10), below the dwell override (0.30)
BIG = 0.4            # force +0.437 = coast force + 0.60: real demand for gas


def start_coast(controller):
  cc, cs = frame()
  assert not controller.update(cc, cs, COAST_ACCEL)[3]
  assert controller.coast_in and controller.coast_dwell_s >= 0.0
  return cc, cs


def test_constants_are_ordered_and_labelled():
  assert BOSCH_A_COAST_RESUME_MARGIN < BOSCH_A_COAST_DWELL_OVERRIDE_MARGIN
  assert 0.5 <= BOSCH_A_COAST_DWELL_S <= 2.0


def test_dwell_holds_coast_against_a_small_gas_blip_then_releases():
  controller = make()
  cc, cs = start_coast(controller)
  assert get_honda_bosch_coast_force(V, 1.0) + BOSCH_A_COAST_RESUME_MARGIN < 0.037  # the blip would exit without the dwell
  n = int((BOSCH_A_COAST_DWELL_S - 0.1) / DT)
  for _ in range(n):
    controller.update(cc, cs, BLIP)
    assert controller.coast_in and controller.coast_withhold
  # the same request after the dwell has run out takes the old exit (margin 0.10)
  for _ in range(int(0.3 / DT) + 2):
    controller.update(cc, cs, BLIP)
  assert not controller.coast_in and not controller.coast_withhold


def test_dwell_counts_total_coast_time_including_gas_off_ticks():
  controller = make()
  cc, cs = frame()
  for _ in range(int(BOSCH_A_COAST_DWELL_S / DT) + 5):  # a long coast with the gas off the whole time
    controller.update(cc, cs, COAST_ACCEL)
  assert controller.coast_dwell_s >= BOSCH_A_COAST_DWELL_S
  controller.update(cc, cs, BLIP)  # dwell already spent: the blip exits at once
  assert not controller.coast_in


def test_old_behaviour_with_dwell_zero(monkeypatch):
  monkeypatch.setattr(BL, "BOSCH_A_COAST_DWELL_S", 0.0)
  controller = make()
  cc, cs = start_coast(controller)
  controller.update(cc, cs, BLIP)
  controller.update(cc, cs, BLIP)
  assert not controller.coast_in


def test_brake_wins_instantly_with_no_dwell():
  controller = make()
  cc, cs = start_coast(controller)
  for _ in range(3):
    controller.update(cc, cs, BLIP)
  assert controller.coast_in
  braking = controller.update(cc, cs, -1.0)[3]
  assert braking and not controller.coast_in and not controller.coast_withhold and controller.coast_dwell_s == 0.0


def test_large_gas_request_exits_within_the_dwell():
  controller = make()
  cc, cs = start_coast(controller)
  controller.update(cc, cs, BLIP)
  assert controller.coast_in
  gas = controller.update(cc, cs, BIG)[1]
  assert not controller.coast_in and not controller.coast_withhold and gas > 0.0


def test_toggle_off_never_enters_coast():
  controller = make(coast=False)
  cc, cs = frame()
  for request in (COAST_ACCEL, BLIP, BIG, COAST_ACCEL, BLIP):
    controller.update(cc, cs, request)
    assert not controller.coast_in and not controller.coast_withhold and controller.coast_dwell_s == 0.0
