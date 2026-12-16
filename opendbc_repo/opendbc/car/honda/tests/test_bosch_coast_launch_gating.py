"""Gating of Coast Before Braking and Smooth Launch across cars. Static tests only; nothing here is road evidence.

- Coast Before Braking runs only on Bosch-A cars (the brake edge exists only there).
- Smooth Launch is on for every Bosch-A car with no switch, and is skipped (never stacked) while the Accord launch tune is on.
- Coast seed: the coast learner collects samples while the coast band is held off, so every Bosch-A car (Civic and Accord
  included) holds the band off until its own learner is trusted (TRUST_SAMPLES) and plausible at load (frozen for the drive). No table fallback.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.honda import bosch_longitudinal as BL
from opendbc.car.honda.bosch_a_radar import VERIFIED_BOSCH_A_CARS
from opendbc.car.honda.bosch_coast_learner import TRUST_SAMPLES
from opendbc.car.honda.bosch_longitudinal import BOSCH_A_LAUNCH_FACTOR, CLASSIC_BOSCH_CARS, bosch_a_harness, qualified
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, CarControllerParams

BOSCH_A = sorted(c for c in VERIFIED_BOSCH_A_CARS
                 if bosch_a_harness(CarInterface.get_params(c, gen_empty_fingerprint(), [], True, False, False)))


def make(identity, **kw):
  cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
  return BL.BoschLongitudinal(cp, CarControllerParams(cp), **kw), cp


def frame(state="pid", v=0.0, a=0.0, active=True, gas=False, brake=False):
  cc = structs.CarControl(longActive=active)
  cc.actuators.longControlState = state
  cs = SimpleNamespace(out=SimpleNamespace(vEgo=v, aEgo=a, gasPressed=gas, brakePressed=brake, steeringAngleDeg=0.0))
  return cc, cs


def test_the_bosch_a_list_is_not_empty_and_has_a_non_civic_car():
  assert CAR.HONDA_CIVIC_BOSCH in BOSCH_A and CAR.HONDA_ACCORD in BOSCH_A and len(BOSCH_A) > 2


def _admitted_but_not_bosch_a():
  out = []
  for identity in sorted(CLASSIC_BOSCH_CARS):
    cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
    if qualified(cp) and not bosch_a_harness(cp):
      out.append(identity)
  return out


def test_coast_is_gated_to_bosch_a_cars_only():
  others = _admitted_but_not_bosch_a()
  assert others, "need at least one admitted classic Bosch car outside the Bosch-A harness to test the gate"
  for identity in others:
    c, cp = make(identity)
    assert c.brake_edge is None  # the brake edge, which the coast band needs, exists only on Bosch-A
    c.set_coast(True)
    assert not c.coast_enabled and c.coast_learner is None and c.launch_window is None and c.launch_learner is None
    c.observe_orientation((0.0, 0.0, 0.0))
    c.update(*frame(v=0.0), 0.5)
    assert not c.launch_open


@pytest.mark.parametrize("identity", BOSCH_A)
def test_coast_switch_takes_effect_on_every_bosch_a_car(identity):
  c, cp = make(identity)
  assert c.brake_edge is not None
  c.set_coast(True)
  assert c.coast_enabled
  c.set_coast(False)
  assert not c.coast_enabled and not c.coast_in


@pytest.mark.parametrize("identity", BOSCH_A)
def test_smooth_launch_is_on_for_every_bosch_a_car_without_a_switch(identity):
  c, cp = make(identity)
  c.observe_orientation((0.0, 0.0, 0.0))
  c.update(*frame(v=0.0), 0.5)
  if c.gas_response is not None:
    assert c.launch_window is None and c.launch_learner is None and not c.launch_open
  else:
    assert c.launch_window is not None and c.launch_learner is not None and not c.launch_tune_enabled
    assert c.launch_open


def test_alt_radar_bosch_a_cars_are_in_bosch_a_and_keep_odyssey_smooth_launch_off():
  for identity in (CAR.HONDA_ODYSSEY_5G_MMR, CAR.ACURA_RDX_3G_MMR, CAR.ACURA_MDX_4G, CAR.ACURA_TLX_2G):
    assert identity in BOSCH_A
    c, _ = make(identity)
    assert c.brake_edge is not None and c.coast_learner is not None
    c.set_coast(True)
    assert c.coast_enabled
  ody, _ = make(CAR.HONDA_ODYSSEY_5G_MMR)
  assert ody.gas_response is not None and ody.launch_window is None and ody.launch_learner is None


def _launch_factors(c, monkeypatch=None):
  c.observe_orientation((0.0, 0.0, 0.0))
  c.update(*frame(v=0.0), 0.5)


def test_accord_smooth_launch_uses_the_learned_launch_gain_on_the_force_input():
  c, _ = make(CAR.HONDA_ACCORD)
  c.launch_learner.gain = 1.3
  c.observe_orientation((0.0, 0.0, 0.0))
  ref, _ = make(CAR.HONDA_ACCORD)
  ref.observe_orientation((0.0, 0.0, 0.0))
  ref.update(*frame("stopping", v=0.0), -0.5)  # a closed window and the default gain factor
  c.update(*frame(v=0.0), 0.5)
  ref.update(*frame(v=0.0), 0.5)
  assert c.launch_open and ref.launch_open
  assert c.gas > ref.gas  # 1.3 > the default 1.1 on the same force


def test_accord_launch_tune_on_skips_smooth_launch_and_never_stacks():
  c, _ = make(CAR.HONDA_ACCORD)
  c.set_launch_tune(True)
  assert c.launch_tune_enabled
  c.observe_orientation((0.0, 0.0, 0.0))
  seen_tune = False
  for _ in range(40):
    c.update(*frame("stopping", v=0.0), -0.5)
  for i in range(200):
    c.update(*frame(v=0.0 if i < 20 else 2.0), 1.0)
    assert not c.launch_open and not c.launch_window.open
    seen_tune = seen_tune or c.launch_window_open
  assert seen_tune  # the tune's own window did run
  assert c.launch_learner.launches == 0  # and the learner stayed idle


def test_accord_launch_tune_off_applies_smooth_launch_and_not_the_tune():
  c, _ = make(CAR.HONDA_ACCORD)
  c.set_launch_tune(True)
  c.set_launch_tune(False)
  assert not c.launch_tune_enabled
  c.observe_orientation((0.0, 0.0, 0.0))
  seen = False
  for _ in range(40):
    c.update(*frame("stopping", v=0.0), -0.5)
  for i in range(200):
    c.update(*frame(v=0.0 if i < 20 else 2.0), 1.0)
    assert not c.launch_window_open
    seen = seen or c.launch_open
  assert seen


def test_tune_toggled_on_mid_window_closes_smooth_launch_at_once():
  c, _ = make(CAR.HONDA_ACCORD)
  c.observe_orientation((0.0, 0.0, 0.0))
  c.update(*frame(v=0.0), 0.5)
  assert c.launch_open
  c.set_launch_tune(True)
  c.update(*frame(v=0.0), 0.5)
  assert not c.launch_open and not c.launch_window.open


def test_launch_tune_is_accord_only():
  c, _ = make(CAR.HONDA_CRV_5G)
  c.set_launch_tune(True)
  assert not c.launch_tune_enabled
  c.observe_orientation((0.0, 0.0, 0.0))
  c.update(*frame(v=0.0), 0.5)
  assert c.launch_open


def _drive_coast(c, ticks, v=20.0, a=-0.25):
  """A driver coast (longitudinal not engaged, no pedals): the coast learner takes samples whether or not the band runs."""
  c.observe_orientation((0.0, 0.0, 0.0))
  for _ in range(ticks):
    c.update(*frame(v=v, a=a, active=False), 0.0)


def test_non_civic_car_holds_the_coast_band_until_its_learner_is_trusted():
  c, _ = make(CAR.HONDA_CRV_5G)
  c.set_coast(True)
  assert c.coast_enabled and not c._coast_band_ready()
  # engaged, braking-free request in the coast zone: nothing coasts while the band is held off
  c.observe_orientation((0.0, 0.0, 0.0))
  for _ in range(100):
    c.update(*frame(v=20.0, a=-0.25), -0.3)
    assert not c.coast_in and not c.coast_withhold and not c.coast_active
  # the learner collects while the band is held (this is why a hold-until-samples gate can ever open)
  samples = c.coast_learner.samples
  _drive_coast(c, 600)
  assert 0 < c.coast_learner.samples < TRUST_SAMPLES and c.coast_learner.samples > samples
  assert not c._coast_band_ready()
  _drive_coast(c, 2200)
  # coast-before-braking fix: the plausibility decision is frozen at load()/set_coast(), so a learner that becomes trusted mid-drive
  # stays off until the next drive's load(); coverage of a speed bin is no longer part of the gate
  assert c.coast_learner.trusted
  assert not c._coast_band_ready()


def test_a_trusted_plausible_stored_learner_is_ready_without_any_covered_bin():
  c, _ = make(CAR.HONDA_CRV_5G)
  c.set_coast(True)
  c.coast_learner.load(0.21, 5.6e-05, TRUST_SAMPLES + 5)
  assert c.coast_learner.trusted and c._coast_band_ready()  # coverage dropped by the fix: the frozen plausible fit is enough


def test_a_trusted_but_implausible_stored_fit_is_not_ready():
  """Trusted by the sample count, but the stored fit is out of range (negative c2, T(32) above the decel limit): no coast band."""
  for identity in BOSCH_A:
    c, _ = make(identity)
    c.set_coast(True)
    c.coast_learner.load(0.3773, -1.9342e-4, 1584)
    c.set_coast(True)  # the decision is frozen here, from the stored fit
    ln = c.coast_learner
    assert ln.trusted and not ln.fit_plausible()
    assert not ln.active and not c._coast_band_ready() and c._coast_decel(20.0) is None


def test_stored_samples_below_trust_samples_are_not_ready():
  for identity in BOSCH_A:
    c, _ = make(identity)
    c.set_coast(True)
    c.coast_learner.load(0.21, 5.6e-05, TRUST_SAMPLES - 1)
    c.set_coast(True)
    ln = c.coast_learner
    assert not ln.trusted
    assert not ln.active and not c._coast_band_ready() and c._coast_decel(20.0) is None
    # the boundary: one more stored sample is enough
    c.coast_learner.load(0.21, 5.6e-05, TRUST_SAMPLES)
    c.set_coast(True)
    assert c.coast_learner.trusted and c._coast_band_ready() and c._coast_decel(20.0) is not None


def test_trust_reached_mid_drive_opens_the_band_at_the_next_load_or_set_coast():
  c, _ = make(CAR.HONDA_CRV_5G)
  c.set_coast(True)
  c.coast_learner.load(0.21, 5.6e-05, TRUST_SAMPLES - 3)
  c.set_coast(True)
  assert not c._coast_band_ready()
  _drive_coast(c, 2600)  # the learner collects samples with the band held off and becomes trusted mid-drive
  assert c.coast_learner.trusted and c.coast_learner.fit_plausible()
  assert not c._coast_band_ready()  # still frozen for this drive
  # the next set_coast() (the toggle re-read) re-freezes the plausibility decision and opens the band
  c.set_coast(True)
  assert c._coast_band_ready() and c._coast_decel(20.0) is not None
  # and so does the next load() (the next drive) of a stored, trusted fit
  d, _ = make(CAR.HONDA_CRV_5G)
  d.set_coast(True)
  d.coast_learner.load(*c.coast_learner.state())
  assert d.coast_learner.trusted and d._coast_band_ready()


def test_every_car_holds_the_band_until_its_own_learner_is_trusted_no_table_or_seed():
  # Owner decision 2026-12-13 (ports bob-unify-car 99e416cc44): the Civic and the Accord no longer run coast from the first tick.
  for identity in BOSCH_A:
    c, _ = make(identity)
    c.set_coast(True)
    assert not c.coast_learner.trusted and not c._coast_band_ready()
    c.observe_orientation((0.0, 0.0, 0.0))
    for _ in range(100):
      c.update(*frame(v=20.0, a=-0.25), -0.3)
      assert not c.coast_in and not c.coast_withhold and not c.coast_active


def test_the_accord_has_no_coast_table_and_no_coast_before_its_learner_is_trusted():
  assert not hasattr(BL, "BOSCH_A_ACCORD_COAST_BP") and not hasattr(BL, "BOSCH_A_ACCORD_COAST_DECEL")
  assert not hasattr(BL, "_coast_table")
  c, _ = make(CAR.HONDA_ACCORD)
  c.set_coast(True)
  assert c._coast_decel(20.0) is None and not c._coast_band_ready()
  # trusted and plausible at load: the band runs on the learner's own fit
  c.coast_learner.load(0.25, 5.6e-05, TRUST_SAMPLES)
  assert c._coast_band_ready() and c._coast_decel(20.0) is not None


def test_coast_force_reference_table_is_civic_only_and_takes_no_fingerprint():
  civic = BL.get_honda_bosch_coast_force(10.0, 0.0, None)
  assert civic == pytest.approx(-float(np.interp(10.0, BL.BOSCH_A_COAST_BP, BL.BOSCH_A_COAST_DECEL)))
  assert BL.get_honda_bosch_coast_force(10.0, 0.0, 0.3) == pytest.approx(-0.3)


def test_the_launch_factor_constant_is_unchanged():
  assert BOSCH_A_LAUNCH_FACTOR == 1.1
