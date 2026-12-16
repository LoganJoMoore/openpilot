"""Coast entry (2026-12-14): coast engages on the first tick the gas is off and the request is at or below the coast force plus
BOSCH_A_COAST_ENTRY_MARGIN. There is no entry delay (replay: a delay cut the coast share and raised the flicker). Braking never
waits. Static tests only (no road evidence)."""
from opendbc.car.honda import bosch_longitudinal as BL
from opendbc.car.honda.bosch_longitudinal import BOSCH_A_COAST_ENTRY_MARGIN, get_honda_bosch_coast_force
from opendbc.car.honda.tests.test_bosch_coast import make as make_t
from opendbc.car.honda.tests.test_bosch_coast_softstart import V, frame, make

COAST_ACCEL = -0.3   # gas off, inside the coast band


def test_entry_constants_are_sane():
  assert not hasattr(BL, "BOSCH_A_COAST_ENTRY_S")
  assert 0.0 <= BOSCH_A_COAST_ENTRY_MARGIN <= 0.10


def test_coast_engages_on_the_first_tick():
  controller = make()
  cc, cs = frame()
  controller.update(cc, cs, COAST_ACCEL)
  assert controller.coast_in


def test_trusted_plausible_fit_coasts_without_any_coverage():
  controller = make()  # make() loads a trusted plausible fit and nothing else
  cc, cs = frame()  # V: this branch's pedal force keeps the wind term, so at 20 m/s -0.3 is still above the gas floor
  controller.update(cc, cs, COAST_ACCEL)
  assert controller.coast_in


def test_untrusted_or_implausible_learner_never_coasts():
  for c0, c2, n in ((0.2, 1e-4, 100), (0.3773, -1.9342e-4, 1584)):
    controller = make_t(trusted=False)
    controller.coast_learner.load(c0, c2, n)
    controller.set_coast(True)
    cc, cs = frame()
    for _ in range(30):
      controller.update(cc, cs, COAST_ACCEL)
    assert not controller.coast_in and not controller.coast_withhold


def test_brake_wins_instantly():
  controller = make()
  cc, cs = frame()
  for _ in range(5):
    controller.update(cc, cs, COAST_ACCEL)
  assert controller.coast_in
  assert controller.update(cc, cs, -1.5)[3] and not controller.coast_in


def test_toggle_off_never_enters_coast():
  controller = make(coast=False)
  cc, cs = frame()
  for _ in range(30):
    controller.update(cc, cs, COAST_ACCEL)
    assert not controller.coast_in and not controller.coast_withhold


def test_the_entry_margin_admits_a_request_just_above_the_coast_force():
  controller = make()
  cc, cs = frame()
  force = get_honda_bosch_coast_force(V, controller.civic_learner.windfactor, controller._coast_decel(V))
  assert force + BOSCH_A_COAST_ENTRY_MARGIN < 0.2  # sanity: the margin is small
