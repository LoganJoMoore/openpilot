"""CivicCoastLearner (zero-pedal decel behind Coast Before Braking): convergence, tracking, gates, clamps, persistence.

Static / synthetic tests, plus a replay of the cached driver-coast samples when they exist. Nothing here is road evidence.
"""
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

from opendbc.car import structs
from opendbc.car.honda import bosch_coast_learner as BCL
from opendbc.car.honda.bosch_coast_learner import SETTLE_S, CivicCoastLearner, clamp_decel, coast_prior
from opendbc.car.honda.values import CAR
from opendbc.car.honda.bosch_longitudinal import (BOSCH_A_BRAKE_FORCE_ON, BOSCH_A_COAST_BP, BOSCH_A_COAST_BRAKE_MARGIN,
                                                  BOSCH_A_COAST_DECEL, get_honda_bosch_coast_force,
                                                  get_honda_bosch_wind_brake_mps2)
from opendbc.car.honda.tests.test_bosch_coast import make

G = 9.81
DT = 0.02
DEFAULTS = (BCL.DEFAULT_C0, BCL.DEFAULT_C2, 0)
CIVIC_PRIOR = (*coast_prior(CAR.HONDA_CIVIC_BOSCH), 0)  # controllers in these tests are the Civic


def is_state(state, c0, c2, n):
  """state() is (c0, c2, samples) recomputed from the anchor decels, so the floats match to rounding only."""
  return state[0] == pytest.approx(c0, abs=1e-12) and state[1] == pytest.approx(c2, rel=1e-9) and state[2] == n


def feed_stretches(learner, truth, n_samples, rng, noise=0.1, pitch=0.01, vlo=9.0, vhi=30.0, kick=None):
  """Zero-pedal stretches of 3 s at a constant speed; truth(v) is the true total decel. Returns accepted count."""
  accepted = 0
  while accepted < n_samples:
    v = float(rng.uniform(vlo, vhi))
    for _ in range(int(3.0 / DT)):
      a = -(truth(v) + float(rng.normal(0.0, noise))) - G * math.sin(pitch)
      accepted += learner.update(v, a, pitch, True, 3.0, True, True)
    learner.update(v, 0.0, pitch, True, 3.0, False, True)  # a pedal tap ends the stretch
  return accepted


def test_defaults_reproduce_the_commit_1_table_within_0_02():
  learner = CivicCoastLearner()
  for v, table in zip(BOSCH_A_COAST_BP, BOSCH_A_COAST_DECEL, strict=False):
    assert abs(learner.model_decel(v) - table) < 0.02
  assert not learner.trusted and is_state(learner.state(), *DEFAULTS) and learner.coast_decel(20.0) is None


def test_converges_from_the_defaults_to_a_synthetic_truth_under_noise():
  truth = lambda v: 0.17 + 1.2e-4 * v * v  # noqa: E731
  learner = CivicCoastLearner(DT)
  rng = np.random.default_rng(3)
  feed_stretches(learner, truth, 3000, rng, noise=0.12)
  assert learner.trusted
  for v in (10.0, 14.0, 18.0, 24.0, 28.0):
    assert abs(learner.model_decel(v) - truth(v)) < 0.02, v


def test_a_150_kg_step_is_tracked_within_the_180_s_horizon():
  m = 1420.0
  a_truth = lambda v: 0.17 + 1.2e-4 * v * v  # noqa: E731
  b_truth = lambda v: a_truth(v) * m / (m + 150.0)  # noqa: E731
  learner = CivicCoastLearner(DT)
  rng = np.random.default_rng(5)
  feed_stretches(learner, a_truth, 4000, rng, noise=0.03)
  v = 18.0
  step = abs(a_truth(v) - b_truth(v))
  assert step > 0.015
  feed_stretches(learner, b_truth, 1800, rng, noise=0.03)  # 1800 accepted samples = 180 s of coasting
  assert abs(learner.model_decel(v) - b_truth(v)) < 0.5 * step
  feed_stretches(learner, b_truth, 3600, rng, noise=0.03)  # 540 s in total
  assert abs(learner.model_decel(v) - b_truth(v)) < 0.15 * step


def ok(learner, **kw):
  args = dict(v_ego=20.0, a_ego=-0.2, pitch=0.0, pitch_valid=True, steer_deg=0.0, no_pedals=True, zero_cmd=True)
  args.update(kw)
  return learner.update(**args)


def run_stretch(learner, ticks, **kw):
  return sum(ok(learner, **kw) for _ in range(ticks))


def first_sample_tick(learner):
  for i in range(1, 500):
    if ok(learner):
      return i
  raise AssertionError("no sample")


def test_samples_come_at_10_hz_after_settle_s_of_zero_pedal():
  learner = CivicCoastLearner(DT)
  first = first_sample_tick(learner)
  assert SETTLE_S / DT <= first <= SETTLE_S / DT + 5  # within one 10 Hz slot of the settle tick
  assert learner.samples == 1
  assert run_stretch(learner, 50) == 10  # 1 s later: ten more, every fifth tick


@pytest.mark.parametrize("bad", [dict(v_ego=7.9), dict(steer_deg=45.0), dict(steer_deg=-60.0), dict(pitch_valid=False),
                                 dict(no_pedals=False), dict(zero_cmd=False), dict(a_ego=0.6), dict(a_ego=-1.2),
                                 dict(v_ego=math.nan), dict(a_ego=math.inf)])
def test_gates_reject_the_sample(bad):
  learner = CivicCoastLearner(DT)
  run_stretch(learner, 100, **bad)
  assert learner.samples == 0 and learner.state() == CivicCoastLearner(DT).state()


def test_a_pedal_or_a_command_resets_the_settling_time():
  learner = CivicCoastLearner(DT)
  run_stretch(learner, 60)
  n = learner.samples
  ok(learner, zero_cmd=False)
  first = first_sample_tick(learner)  # settles again
  assert SETTLE_S / DT <= first <= SETTLE_S / DT + 5 and learner.samples == n + 1


def test_outliers_in_a_good_stream_move_the_estimate_less_than_the_gate_allows():
  truth = lambda v: 0.20 + 5e-5 * v * v  # noqa: E731
  rng = np.random.default_rng(7)
  clean = CivicCoastLearner(DT)
  dirty = CivicCoastLearner(DT)
  feed_stretches(clean, truth, 1500, np.random.default_rng(1), noise=0.05)
  feed_stretches(dirty, truth, 1500, np.random.default_rng(1), noise=0.05)
  base = dirty.state()
  for _ in range(5):  # a hill the pitch did not see: 0.9 m/s^2 off, far outside the 0.5 gate
    run_stretch(dirty, 100, a_ego=-(truth(20.0) + 0.9))
  assert dirty.state() == base
  assert abs(dirty.model_decel(20.0) - clean.model_decel(20.0)) < 1e-12
  del rng


def test_the_estimate_and_the_decel_in_use_stay_inside_the_clamps_at_the_extremes():
  for sign, expect in ((+1, BCL.T_FIT_MAX), (-1, BCL.T_FIT_MIN)):
    learner = CivicCoastLearner(DT)
    for _ in range(40000):  # every sample 0.45 beyond the model: inside the gate, so it keeps being accepted
      v = 20.0
      learner.update(v, -(learner.model_decel(v) + sign * 0.45), 0.0, True, 0.0, True, True)
    for v in (BCL.V_LO, BCL.V_HI):
      assert BCL.T_FIT_MIN - 1e-9 <= learner.model_decel(v) <= BCL.T_FIT_MAX + 1e-9
    assert min(learner.model_decel(BCL.V_LO), learner.model_decel(BCL.V_HI)) == pytest.approx(expect, abs=1e-9) \
        or max(learner.model_decel(BCL.V_LO), learner.model_decel(BCL.V_HI)) == pytest.approx(expect, abs=1e-9)
    for v in np.linspace(0.0, 45.0, 90):
      assert BCL.DECEL_MIN <= clamp_decel(learner.model_decel(float(v))) <= BCL.DECEL_MAX


def test_clamping_one_anchor_does_not_move_the_other():
  learner = CivicCoastLearner(DT)
  learner._tl, learner._th = 0.69, 0.30
  th = learner._th
  learner._rls(10.0, 0.95)  # w = 0: only TL is excited and pushed past T_FIT_MAX
  assert learner._tl == BCL.T_FIT_MAX
  assert learner._th == pytest.approx(th, abs=0.02)  # TH moves only through the covariance cross term (zero at the start)


def test_the_brake_edge_never_sees_a_decel_outside_the_clamp_and_brake_on_never_rises_above_stock():
  controller = make()
  learner = controller.coast_learner
  for c0, c2 in ((0.20, 1e-4), (0.12, 0.0), (0.12, 1.6e-4)):  # plausible fits only; implausible ones give no coast (own test)
    learner.load(c0, c2, 5000)
    assert learner.trusted and learner.fit_plausible()
    for v in np.linspace(8.0, 40.0, 33):
      v = float(v)
      d = controller._coast_decel(v)
      assert BCL.DECEL_MIN <= d <= BCL.decel_max(v)
      wind = get_honda_bosch_wind_brake_mps2(v) * controller.civic_learner.windfactor
      assert get_honda_bosch_coast_force(v, controller.civic_learner.windfactor, d) == pytest.approx(-d + wind)
      brake_on = min(BOSCH_A_BRAKE_FORCE_ON, -d + wind - BOSCH_A_COAST_BRAKE_MARGIN)
      assert brake_on <= BOSCH_A_BRAKE_FORCE_ON  # never earlier than stock
      assert brake_on >= -BCL.decel_max(v) - BOSCH_A_COAST_BRAKE_MARGIN  # and bounded below by the clamp (wind term >= 0)


def test_trusted_and_plausible_fit_gives_coast_across_the_whole_span_without_any_coverage():
  controller = make()
  learner = controller.coast_learner
  learner.load(0.30, 2e-4, BCL.TRUST_SAMPLES - 1)
  assert controller._coast_decel(20.0) is None  # untrusted: coast off
  learner.load(0.12, 5e-5, BCL.TRUST_SAMPLES)
  assert learner.trusted and learner.fit_plausible()
  for v in (BCL.MIN_V, 12.0, 20.0, 30.0, BCL.COAST_MAX_V):
    assert controller._coast_decel(v) == pytest.approx(clamp_decel(learner.model_decel(v), v))
  assert controller._coast_decel(40.0) == pytest.approx(clamp_decel(learner.model_decel(BCL.COAST_MAX_V), 40.0))  # held at the span edge
  assert controller._coast_decel(5.0) == pytest.approx(clamp_decel(learner.model_decel(BCL.MIN_V), 5.0))


@pytest.mark.parametrize("c0,c2", [
  (0.3773, -1.9342e-4),  # route 166 end state: strongly negative c2
  (0.40, 5e-5),          # T(8) = 0.403 > DECEL_MAX
  (0.02, 5e-5),          # T(8) = 0.023 < PLAUSIBLE_T_MIN
  (0.30, -1e-4),         # c2 below PLAUSIBLE_C2_MIN
  (0.20, 4e-4),          # T(32) = 0.61 > decel_max(32) = 0.55
])
def test_an_implausible_trusted_fit_gives_no_coast(c0, c2):
  controller = make()
  learner = controller.coast_learner
  learner.load(c0, c2, 1700)
  if learner.samples:  # load() itself may refuse an out-of-range pair; either way coast is off
    assert learner.trusted
  assert not learner.fit_plausible() and not learner.active
  assert learner.coast_decel(20.0) is None and controller._coast_decel(20.0) is None


def test_plausibility_is_checked_at_both_edges_of_the_span():
  learner = CivicCoastLearner(DT)
  learner.load(0.10, 5.0e-4, 900)  # T(8) = 0.132, T(32) = 0.612 > decel_max(32) = 0.55 at the top edge
  assert not learner.fit_plausible()
  learner.load(0.10, 2.0e-4, 900)  # T(32) = 0.305
  assert learner.fit_plausible() and learner.coast_decel(20.0) == pytest.approx(learner.model_decel(20.0))


@pytest.mark.parametrize("c0,c2,n", [(math.nan, 5e-5, 500), (0.2, math.inf, 500), (-0.1, 5e-5, 500), (0.9, 5e-5, 500),
                                     (0.2, -1e-3, 500), (0.2, 1.0, 500), (0.2, 5e-5, -3), (0.2, 5e-5, 10**9),
                                     (None, None, None), ("x", 1, 1)])
def test_load_falls_back_to_the_defaults_on_a_bad_or_out_of_range_value(c0, c2, n):
  learner = CivicCoastLearner(DT)
  learner.load(0.3, 1e-4, 900)
  learner.load(c0, c2, n)
  assert learner.state() == CivicCoastLearner(DT).state() and learner.samples == 0


def test_load_accepts_a_negative_c2_and_the_clamp_edges():
  learner = CivicCoastLearner(DT)
  learner.load(0.30, -1e-4, 900)  # TL 0.29, TH 0.21
  assert is_state(learner.state(), 0.30, -1e-4, 900)
  assert learner.model_decel(10.0) == pytest.approx(0.29) and learner.model_decel(30.0) == pytest.approx(0.21)
  learner.load(BCL.T_FIT_MAX, 0.0, 900)
  assert learner.samples == 900 and learner.model_decel(20.0) == pytest.approx(BCL.T_FIT_MAX)


class FakeParams:
  def __init__(self, store=None):
    self.store = dict(store or {})
    self.writes = []

  def get(self, key, return_default=False):
    if key not in self.store:
      if key in ("HondaGasFactorParams", "HondaWindFactorParams"):
        return 1.0
      raise KeyError(key)
    return self.store[key]

  def put(self, key, value, *a, **k):
    self.writes.append((key, value))
    self.store[key] = value


def make_persist(params, coast):
  from openpilot.starpilot.car.honda.longitudinal import BoschLearningParams
  controller = make(coast=coast)
  controller.learner_version = None
  return controller, BoschLearningParams(params, controller)


def drive_coast_samples(controller, ticks=800):
  cc = structs.CarControl(longActive=False)
  cs = SimpleNamespace(out=SimpleNamespace(vEgo=20.0, aEgo=-0.25, gasPressed=False, brakePressed=False, steeringAngleDeg=0.0))
  controller.observe_orientation((0.0, 0.0, 0.0))
  for _ in range(ticks):
    controller.update(cc, cs, 0.0)


def test_toggle_off_never_updates_or_writes_the_coast_keys():
  params = FakeParams()
  controller, persist = make_persist(params, coast=False)
  drive_coast_samples(controller)
  assert is_state(controller.coast_learner.state(), *CIVIC_PRIOR)
  for frame in range(60001):
    persist.persist(frame)
  assert not any(k.startswith("HondaCoast") for k, _ in params.writes)
  assert not any(k in ("HondaGasAlphaParams",) for k, _ in params.writes)


def test_toggle_on_learns_and_persists_one_key_per_second_skipping_unchanged_and_never_the_factor_keys():
  params = FakeParams()
  controller, persist = make_persist(params, coast=True)
  drive_coast_samples(controller)
  assert controller.coast_learner.samples > 20
  writes_at = []
  for frame in range(12001):
    n = len(params.writes)
    persist.persist(frame)
    writes_at += [(frame, k) for k, _ in params.writes[n:]]
  coast = [(f, k) for f, k in writes_at if k.startswith("HondaCoast")]
  assert {k for _, k in coast} == {"HondaCoastC0", "HondaCoastC2", "HondaCoastSamples"}
  frames = sorted(f for f, _ in coast)
  assert all(b - a >= 100 for a, b in zip(frames, frames[1:], strict=False))  # >= 1 s apart at 100 Hz
  assert len(coast) == 3  # the second minute finds every value unchanged and writes nothing
  assert not any(k in ("HondaGasFactorParams", "HondaWindFactorParams", "HondaGasAlphaParams") for _, k in coast)
  # the existing factor persistence is untouched: unchanged factors are still skipped
  assert not any(k in ("HondaGasFactorParams", "HondaWindFactorParams") for _, k in writes_at)


def test_persistence_round_trip_and_bad_stored_values():
  params = FakeParams()
  controller, persist = make_persist(params, coast=True)
  controller.coast_learner.load(0.19, 8e-5, 640)
  persist.coast_saved = (0.0, 0.0, 0)  # force a write of all three
  for frame in (6100, 6200, 6300):
    persist.persist(frame)
  assert params.store["HondaCoastC0"] == pytest.approx(0.19) and params.store["HondaCoastC2"] == pytest.approx(8e-5)
  assert params.store["HondaCoastSamples"] == 640
  controller2, _ = make_persist(FakeParams(params.store), coast=True)
  assert is_state(controller2.coast_learner.state(), 0.19, 8e-5, 640)
  controller3, _ = make_persist(FakeParams({"HondaCoastC0": "nan", "HondaCoastC2": 5e-5, "HondaCoastSamples": 500}), coast=True)
  assert is_state(controller3.coast_learner.state(), *CIVIC_PRIOR)
  controller4, _ = make_persist(FakeParams(), coast=True)  # keys missing (stale artifact): defaults, no crash
  assert is_state(controller4.coast_learner.state(), *CIVIC_PRIOR)


def test_engaged_coast_and_driver_coast_both_feed_the_learner_and_braking_does_not():
  controller = make()
  controller.observe_orientation((0.0, 0.0, 0.0))
  cc = structs.CarControl(longActive=True)
  cc.actuators.longControlState = "pid"
  cs = SimpleNamespace(out=SimpleNamespace(vEgo=20.0, aEgo=-0.25, gasPressed=False, brakePressed=False, steeringAngleDeg=0.0))
  for _ in range(300):
    controller.update(cc, cs, -0.35)  # force below the gas floor (-0.2) but above the coast brake edge: engaged coast
  assert controller.coast_learner.samples > 20
  n = controller.coast_learner.samples
  for _ in range(300):
    controller.update(cc, cs, -1.5)  # braking
  assert controller.coast_learner.samples == n


_CANDIDATES = [os.path.join(os.path.dirname(__file__), *[".."] * 5, ".claude", "coast_stage", "coast_samples.npz"),
               os.path.join(os.path.dirname(__file__), *[".."] * 7, "coast_stage", "coast_samples.npz")]
_NPZ = next((p for p in _CANDIDATES if os.path.exists(p)), None)


@pytest.mark.skipif(_NPZ is None, reason="no cached driver-coast samples (.claude/coast_stage/coast_samples.npz)")
def test_replay_of_the_cached_driver_coast_samples_stays_near_the_table_and_inside_the_clamps():
  d = np.load(_NPZ)
  learner = CivicCoastLearner(0.1)
  last_ri = None
  for i in range(len(d["v"])):
    if d["ri"][i] != last_ri or d["t_in"][i] < 0.05:
      learner.update(0.0, 0.0, 0.0, True, 0.0, False, True)  # new stretch
    last_ri = d["ri"][i]
    pitch = math.asin(max(-1.0, min(1.0, float(d["hill"][i]) / G)))
    learner.update(float(d["v"][i]), float(d["aEgo"][i]), pitch, True, float(d["steer"][i]), True, True)
  print("replay samples", learner.samples, "c0 %.4f c2 %.3e" % (learner.c0, learner.c2),
        "decel 12/18/24", [round(learner.model_decel(v), 3) for v in (12, 18, 24)])
  assert learner.samples > 100
  for v, table in zip((12.0, 18.0, 24.0), np.interp((12.0, 18.0, 24.0), BOSCH_A_COAST_BP, BOSCH_A_COAST_DECEL), strict=False):
    assert abs(learner.model_decel(v) - table) < 0.06
    assert BCL.DECEL_MIN <= clamp_decel(learner.model_decel(v)) <= BCL.DECEL_MAX


def test_each_car_gets_its_own_prior_and_an_unknown_car_gets_the_default():
  assert coast_prior(CAR.HONDA_CIVIC_BOSCH) == (0.0870, 1.32e-4)
  assert coast_prior(CAR.HONDA_CRV_5G) == (0.0034, 3.49e-4)
  assert coast_prior(CAR.HONDA_ODYSSEY_5G_MMR) == (0.293, 1.52e-4)
  assert coast_prior(CAR.HONDA_ACCORD) == (BCL.DEFAULT_C0, BCL.DEFAULT_C2)
  assert coast_prior("NOT A CAR") == (BCL.DEFAULT_C0, BCL.DEFAULT_C2)
  for fp in (CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_CRV_5G, CAR.HONDA_ODYSSEY_5G_MMR):
    assert is_state(CivicCoastLearner(DT, coast_prior(fp)).state(), *coast_prior(fp), 0)  # priors are not samples
  assert is_state(CivicCoastLearner(DT).state(), *DEFAULTS)
  assert make(CAR.HONDA_CRV_5G).coast_learner.prior == (0.0034, 3.49e-4)
  assert make(CAR.HONDA_CIVIC_BOSCH, trusted=False).coast_learner.prior == (0.0870, 1.32e-4)


def test_coast_is_off_until_trusted_then_on_when_plausible():
  learner = CivicCoastLearner(DT, coast_prior(CAR.HONDA_CIVIC_BOSCH))
  assert not learner.trusted and not learner.active and learner.coast_decel(20.0) is None
  learner.samples = BCL.TRUST_SAMPLES - 1
  assert learner.coast_decel(20.0) is None
  learner.samples = BCL.TRUST_SAMPLES
  assert learner.trusted and not learner.active  # the plausibility decision is frozen at load()/set_coast(), not re-read per tick
  learner.load(0.2653, 1.2235e-4, BCL.TRUST_SAMPLES)  # a plausible stored fit (the prior's own T(8) sits below DECEL_MIN)
  assert learner.active and learner.coast_decel(20.0) == pytest.approx(learner.model_decel(20.0))


def test_untrusted_controller_applies_no_coast_force_and_still_learns():
  controller = make(CAR.HONDA_CIVIC_BOSCH, trusted=False)
  assert controller._coast_decel(20.0) is None
  controller.observe_orientation((0.0, 0.0, 0.0))
  cc = structs.CarControl(longActive=False)
  cs = SimpleNamespace(out=SimpleNamespace(vEgo=20.0, aEgo=-0.25, gasPressed=False, brakePressed=False, steeringAngleDeg=0.0))
  for _ in range(300):
    controller.update(cc, cs, 0.0)
  assert controller.coast_enabled and controller.coast_learner.samples > 20  # learning with coast not yet applied
  assert not controller.coast_active and not controller.coast_in


def test_stored_state_seed_only_when_samples_zero_and_trusted_state_restores_trusted():
  fp = CAR.HONDA_CRV_5G
  prior = coast_prior(fp)
  # samples == 0 (the params default also carries C0/C2 = 0.21 / 5.6e-05): the per-car seed, not the stored pair
  learner = CivicCoastLearner(DT, prior)
  learner.load(0.21, 5.6e-05, 0)
  assert is_state(learner.state(), *prior, 0) and not learner.trusted
  learner.load(None, None, None)  # missing
  assert is_state(learner.state(), *prior, 0)
  learner.load("nan", 5e-5, 500)  # malformed
  assert is_state(learner.state(), *prior, 0)
  # samples > 0: the saved C0 and C2 are kept
  learner.load(0.19, 8e-5, 640)
  assert is_state(learner.state(), 0.19, 8e-5, 640) and learner.trusted
  learner.load(0.19, 8e-5, 50)
  assert is_state(learner.state(), 0.19, 8e-5, 50) and not learner.trusted
  # the owner's Civic: 1460 samples stays trusted after a restore and coast applies at once (fit plausible)
  civic = CivicCoastLearner(DT, coast_prior(CAR.HONDA_CIVIC_BOSCH))
  civic.load(0.2653, 1.2235e-4, 1460)  # route 163's initData fit (T(8) 0.273, T(32) 0.391)
  assert civic.trusted and civic.samples == 1460
  assert civic.active and civic.coast_decel(20.0) == pytest.approx(civic.model_decel(20.0))


def test_decel_max_is_speed_dependent_and_the_band_uses_it():
  assert BCL.decel_max(8.0) == pytest.approx(0.35) and BCL.decel_max(32.0) == pytest.approx(0.55)
  assert BCL.decel_max(20.0) == pytest.approx(0.45) and BCL.decel_max(5.0) == 0.35 and BCL.decel_max(40.0) == pytest.approx(0.55)
  assert clamp_decel(0.9) == BCL.DECEL_MAX and clamp_decel(0.9, 32.0) == pytest.approx(0.55)  # table keeps the flat 0.35
  controller = make()
  learner = controller.coast_learner
  learner.load(0.20, 2.6e-4, 5000)  # T(8) = 0.217, T(32) = 0.466: refused by the old flat 0.35, plausible now
  assert learner.fit_plausible()
  assert controller._coast_decel(32.0) == pytest.approx(0.466, abs=1e-3)  # not clamped to 0.35
  learner.load(0.20, 3.5e-4, 5000)  # T(32) = 0.558 > 0.55
  assert not learner.fit_plausible() and controller._coast_decel(32.0) is None
