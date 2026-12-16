"""Coast band additions ported from Edward (EdwardApollo/openpilot-ptm-private 707bbcecae + fccd5862e0 brake soft start,
dba1efd593 coast guard), adapted to our coast band. Static tests only; the values are Edward's Accord numbers and are not
validated on the Civic."""
import math
from types import SimpleNamespace

import pytest

from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, gen_empty_fingerprint, structs
from opendbc.car.honda import bosch_longitudinal as BL
from opendbc.car.honda.bosch_longitudinal import (BOSCH_A_COAST_GUARD_CLEAR, BOSCH_A_COAST_GUARD_DEFICIT,
                                                  BOSCH_A_COAST_GUARD_HOLD_S, BOSCH_A_COAST_GUARD_S,
                                                  BOSCH_A_COAST_SOFT_START_S, BOSCH_A_COAST_SOFT_START_SKIP,
                                                  BoschLongitudinal, get_honda_bosch_coast_force)
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, CarControllerParams

V = 15.0
DT = 0.02


def make(identity=CAR.HONDA_CIVIC_BOSCH, coast=True, pitch=0.0):
  cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
  controller = BoschLongitudinal(cp, CarControllerParams(cp))
  controller.set_coast(coast)
  if controller.coast_learner is not None:  # coast is off until the learner is trusted and covers a bin
    from opendbc.car.honda import bosch_coast_learner as BCL
    controller.coast_learner.load(BCL.DEFAULT_C0, BCL.DEFAULT_C2, BCL.TRUST_SAMPLES)
    controller.coast_learner.update = lambda *a, **k: False  # pin the fit: these tests isolate the soft start and the guard
  controller.brake_onset = None      # isolate the coast band from the onset relief
  controller.low_speed_brake = None
  controller.observe_orientation((0.0, pitch, 0.0))
  return controller


def frame(v=V, a_ego=0.0, state="pid", active=True):
  cc = structs.CarControl(longActive=active)
  cc.actuators.longControlState = state
  cs = SimpleNamespace(out=SimpleNamespace(vEgo=v, aEgo=a_ego, gasPressed=False, brakePressed=False))
  return cc, cs


COAST_ACCEL = -0.3  # at V on the level: force -0.236, gas off, inside the coast band (no brake request)


def start_ramp(controller, request, hill=0.0):
  """Coast one frame (same force whatever the hill), then ask for `request`; returns (first-frame accel, braking, ramp origin)."""
  cc, cs = frame()
  assert not controller.update(cc, cs, COAST_ACCEL - hill)[3]
  assert controller.coast_active
  accel, _, force, braking = controller.update(cc, cs, request)
  start = get_honda_bosch_coast_force(V, controller.civic_learner.windfactor, controller._coast_decel(V)) - (force - request)
  return accel, braking, start


def test_soft_start_constants_are_edwards_and_labelled():
  assert BOSCH_A_COAST_SOFT_START_S == 0.5 and BOSCH_A_COAST_SOFT_START_SKIP == -1.0
  assert (BOSCH_A_COAST_GUARD_DEFICIT, BOSCH_A_COAST_GUARD_S, BL.BOSCH_A_COAST_GUARD_TAU) == (0.25, 0.7, 0.3)
  assert (BOSCH_A_COAST_GUARD_CLEAR, BOSCH_A_COAST_GUARD_HOLD_S) == (0.25, 10.0)
  assert BL.BOSCH_A_COAST_BRAKE_MARGIN == 0.15  # ours, not Edward's 0.25


@pytest.mark.parametrize("pitch", (0.0, 0.02, -0.02))
def test_soft_start_ramps_from_the_coast_force_in_accel_terms(pitch):
  controller = make(pitch=pitch)
  hill = math.sin(pitch) * ACCELERATION_DUE_TO_GRAVITY
  request = -0.6 - hill  # the same force whatever the hill
  accel, braking, start = start_ramp(controller, request, hill)
  assert braking and request < start and accel == pytest.approx(start)
  # the origin is the coast force minus the hill and wind offset of the request's own force
  assert start == pytest.approx(get_honda_bosch_coast_force(V, 1.0, controller._coast_decel(V)) - hill - BL.get_honda_bosch_wind_brake_mps2(V), abs=5e-3)
  cc, cs = frame()
  for k in range(1, int(round(BOSCH_A_COAST_SOFT_START_S / DT)) + 1):
    accel, _, _, braking = controller.update(cc, cs, request)
    assert braking
    assert accel == pytest.approx(start + (request - start) * k * DT / BOSCH_A_COAST_SOFT_START_S, abs=2e-3)
    assert request - 1e-9 <= accel <= start + 1e-9  # never harder than the request, never softer than the origin
  # finished: the full request, from then on and forever
  for _ in range(100):
    assert controller.update(cc, cs, request)[0] == pytest.approx(request)


def test_soft_start_never_brakes_less_than_the_request_after_it_ends():
  controller = make()
  request = -0.45
  start_ramp(controller, request)
  cc, cs = frame()
  for _ in range(int(round(BOSCH_A_COAST_SOFT_START_S / DT)) + 2):
    controller.update(cc, cs, request)
  for r in (-0.45, -0.7, -0.45, -0.9):
    assert controller.update(cc, cs, r)[0] == pytest.approx(r)


def test_soft_start_ends_at_once_when_the_request_rises_above_the_ramp():
  controller = make()
  request = -0.6
  _, _, start = start_ramp(controller, request)
  cc, cs = frame()
  controller.update(cc, cs, request)
  rise = start + 0.02
  accel, _, _, braking = controller.update(cc, cs, rise)
  assert braking and accel == pytest.approx(rise)
  assert controller.soft_start_s == 0.0


def test_a_request_that_turns_hard_mid_ramp_is_passed_through_at_once():
  """Not in Edward's code: once a ramp runs, a request at or below the skip level ends it the same frame."""
  controller = make()
  start_ramp(controller, -0.6)
  cc, cs = frame()
  controller.update(cc, cs, -0.6)
  assert controller.soft_start_s > 0.0
  hard = BOSCH_A_COAST_SOFT_START_SKIP - 0.5
  accel, _, _, braking = controller.update(cc, cs, hard)
  assert braking and accel == pytest.approx(hard)
  assert controller.soft_start_s == 0.0


@pytest.mark.parametrize("request_accel", (BOSCH_A_COAST_SOFT_START_SKIP, BOSCH_A_COAST_SOFT_START_SKIP - 0.2, -1.7))
def test_a_hard_request_skips_the_soft_start(request_accel):
  controller = make()
  accel, braking, _ = start_ramp(controller, request_accel)
  assert braking and accel == pytest.approx(request_accel)
  assert controller.soft_start_s == 0.0


def test_soft_start_is_skipped_while_stopping_and_below_the_coast_speed():
  controller = make()
  cc, cs = frame()
  controller.update(cc, cs, COAST_ACCEL)
  cc, cs = frame(state="stopping")
  accel, _, _, braking = controller.update(cc, cs, -0.5)
  # no soft start; the only limit is the stopping fall-rate limit (0.1 m/s^2 per s) from the last applied accel
  assert braking and controller.soft_start_s == 0.0
  assert accel == pytest.approx(COAST_ACCEL - BL.BOSCH_STOPPING_DECEL_RATE * 2 * BL.DT_CTRL)
  controller = make()
  cc, cs = frame(v=6.0)
  controller.update(cc, cs, COAST_ACCEL)
  accel, _, _, braking = controller.update(cc, cs, -0.6)
  assert braking and accel == pytest.approx(-0.6)


def test_soft_start_only_follows_a_coast():
  # brake request out of the gas (no coast on the previous tick): sent in full
  controller = make()
  cc, cs = frame()
  controller.update(cc, cs, 0.3)
  assert not controller.coast_active
  accel, _, _, braking = controller.update(cc, cs, -0.6)
  assert braking and accel == pytest.approx(-0.6)
  # a request that is already braking when a new tick arrives does not restart the ramp
  accel, _, _, braking = controller.update(cc, cs, -0.7)
  assert braking and accel == pytest.approx(-0.7)


def test_soft_start_does_not_change_the_brake_request_timing():
  on, off = make(), make()
  for c in (on, off):
    c.update(*frame(), COAST_ACCEL)
  on_frames, off_frames = [], []
  for i in range(200):
    request = -0.3 - 0.01 * i
    off.soft_start_s = 0.0
    off_frames.append(off.update(*frame(), request)[3])
    on_frames.append(on.update(*frame(), request)[3])
  assert on_frames == off_frames


def _withhold(controller, a_ego_offset):
  """Drive into the coast, then into the withhold state (gas from the lookup would be > 0)."""
  request = -0.2
  cc, cs = frame(a_ego=request - a_ego_offset)  # the low-pass starts at the first sample
  controller.update(cc, cs, COAST_ACCEL)
  _, gas, _, braking = controller.update(cc, cs, request)
  assert not braking and controller.coast_withhold and controller.coast_in
  return cc, cs, request


def test_guard_hands_the_gas_back_after_a_sustained_deficit_and_blocks_the_rule():
  controller = make()
  cc, cs, request = _withhold(controller, BOSCH_A_COAST_GUARD_DEFICIT + 0.15)
  n_trip = int(round(BOSCH_A_COAST_GUARD_S / DT))
  for k in range(2, n_trip):
    controller.update(cc, cs, request)
    assert controller.coast_withhold and controller.coast_in, k
  _, gas, _, braking = controller.update(cc, cs, request)
  assert not braking and not controller.coast_withhold and not controller.coast_in and gas > 0.0
  assert controller.coast_guard_hold_s == pytest.approx(BOSCH_A_COAST_GUARD_HOLD_S)
  # blocked: the force is still inside the band, the gas follows the lookup
  n_hold = int(round(BOSCH_A_COAST_GUARD_HOLD_S / DT))
  for k in range(n_hold - 1):
    _, gas, _, braking = controller.update(cc, cs, request)
    assert not braking and not controller.coast_withhold and gas > 0.0, k
  # block ran out: the rule withholds again (the coast_in entry needs a gas-off tick, then a withheld one)
  controller.update(cc, cs, COAST_ACCEL)
  cs.out.aEgo = request
  controller.update(cc, cs, request)
  assert controller.coast_withhold and controller.coast_guard_hold_s == 0.0


def test_guard_block_ends_when_the_commanded_accel_drops_by_the_clear_margin():
  controller = make()
  cc, cs, request = _withhold(controller, 0.40)
  for _ in range(int(round(BOSCH_A_COAST_GUARD_S / DT)) - 1):
    controller.update(cc, cs, request)
  assert controller.coast_guard_hold_s > 0.0
  controller.update(cc, cs, request - BOSCH_A_COAST_GUARD_CLEAR - 0.01)
  assert controller.coast_guard_hold_s == 0.0


def test_guard_does_not_trip_on_a_small_or_short_deficit():
  controller = make()
  cc, cs, request = _withhold(controller, BOSCH_A_COAST_GUARD_DEFICIT - 0.05)
  for _ in range(200):
    controller.update(cc, cs, request)
    assert controller.coast_withhold
  assert controller.coast_guard_hold_s == 0.0
  controller = make()
  cc, cs, request = _withhold(controller, 0.40)
  for _ in range(2):
    cs.out.aEgo = request - 0.40
    for _ in range(int(round(0.4 / DT))):
      controller.update(cc, cs, request)
      assert controller.coast_withhold
    cs.out.aEgo = request
    for _ in range(100):
      controller.update(cc, cs, request)
      assert controller.coast_withhold
    assert controller.coast_guard_s == 0.0


def test_guard_never_delays_or_softens_a_brake_request_and_clears():
  on_frames = []
  for deficit in (0.40, 0.0):
    controller = make()
    cc, cs, request = _withhold(controller, deficit)
    for _ in range(40):  # past the trip time when there is a deficit
      controller.update(cc, cs, request)
    k = 0
    cs.out.aEgo = -1.5
    while not controller.update(cc, cs, -0.9)[3]:
      k += 1
      assert k < 5
    on_frames.append(k)
    assert controller.coast_guard_s == 0.0 and controller.coast_guard_hold_s == 0.0 and not controller.coast_withhold
  assert on_frames[0] == on_frames[1] == 0


def test_guard_resets_on_long_control_drop_pedal_and_leaving_the_speed_range():
  for how in ("inactive", "slow", "stopping"):
    controller = make()
    cc, cs, request = _withhold(controller, 0.40)
    for _ in range(int(round(BOSCH_A_COAST_GUARD_S / DT)) - 1):
      controller.update(cc, cs, request)
    assert controller.coast_guard_hold_s > 0.0
    if how == "inactive":
      cc, cs = frame(a_ego=-1.0, active=False)
    elif how == "slow":
      cc, cs = frame(v=5.0, a_ego=-1.0)
    else:
      cc, cs = frame(a_ego=-1.0, state="stopping")
    controller.update(cc, cs, request)
    assert controller.coast_guard_hold_s == 0.0 and controller.coast_guard_s == 0.0, how


def test_guard_hands_back_only_a_gas_the_coast_was_withholding():
  # force below the gas floor: the lookup is 0 anyway, nothing is withheld, the guard never counts
  controller = make()
  cc, cs = frame()
  cs.out.aEgo = -0.9
  for _ in range(100):
    controller.update(cc, cs, COAST_ACCEL)
  assert controller.coast_in and not controller.coast_withhold
  assert controller.coast_guard_s == 0.0 and controller.coast_guard_hold_s == 0.0


def _sequence(controller, n=600):
  rows = []
  for k in range(n):
    request = -0.30 + 0.4 * math.sin(k / 37.0) - (0.8 if 300 < k < 330 else 0.0)
    cc, cs = frame(a_ego=request - 0.4)  # a deficit that trips the guard when the coast is on
    rows.append(controller.update(cc, cs, request) + (controller.bosch_gas_factor, controller.bosch_wind_factor))
  return rows


@pytest.mark.parametrize("identity", (CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_ACCORD, CAR.HONDA_CRV_5G))
def test_coast_off_path_is_unchanged_and_never_reaches_the_new_code(identity, monkeypatch):
  """Toggle off: every output of a scripted sequence equals that of the same controller with the new methods made
  unreachable, and none of the new state moves."""
  def boom(*_a, **_k):
    raise AssertionError("coast-band code reached with the toggle off")
  reference = make(identity, coast=False)
  rows = _sequence(reference)
  monkeypatch.setattr(BoschLongitudinal, "_update_soft_start", boom)
  guarded = make(identity, coast=False)
  assert _sequence(guarded) == rows
  for c in (reference, guarded):
    assert c.coast_a_ego is None and c.coast_guard_s == 0.0 and c.coast_guard_hold_s == 0.0
    assert c.soft_start_s == 0.0 and not c.coast_active and not c.coast_in and not c.coast_withhold
  # with the toggle on the same sequence differs (the features act), so the comparison above is not vacuous
  monkeypatch.undo()
  assert _sequence(make(identity, coast=True)) != rows


def test_set_coast_off_clears_the_soft_start_and_guard_state():
  controller = make()
  cc, cs, request = _withhold(controller, 0.40)
  controller.update(cc, cs, request)
  assert controller.coast_a_ego is not None and controller.coast_guard_s > 0.0
  controller.soft_start_s, controller.coast_guard_hold_s = 0.1, 3.0
  controller.set_coast(False)
  assert (controller.soft_start_s, controller.coast_guard_s, controller.coast_guard_hold_s) == (0.0, 0.0, 0.0)
  assert controller.coast_a_ego is None and not controller.coast_active
