import dataclasses
import math
from types import SimpleNamespace

import pytest

from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, gen_empty_fingerprint, structs
from opendbc.car.honda import bosch_gas_learner as gl, bosch_longitudinal
from opendbc.car.honda.bosch_longitudinal import BoschLongitudinal
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, CarControllerParams

FLAT = gl.CIVIC_PITCH_BIAS


def owner(identity=CAR.HONDA_CIVIC_BOSCH):
  cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
  return BoschLongitudinal(cp, CarControllerParams(cp))


def inputs(speed=20.0, measured=0.0, active=True, state="pid", gas=False, brake=False):
  cc = structs.CarControl(longActive=active)
  cc.actuators.longControlState = state
  cs = SimpleNamespace(out=SimpleNamespace(vEgo=speed, aEgo=measured, gasPressed=gas, brakePressed=brake))
  return cc, cs


def drive(controller, accels, measured, pitch=FLAT, speed=20.0):
  controller.pitch = pitch
  for a in accels:
    cc, cs = inputs(speed=speed, measured=measured)
    controller.update(cc, cs, a)


def test_accord_and_insight_keep_the_shared_learner():
  assert owner().civic_learner is not None and owner().learner_version == gl.LEARN_VERSION
  for car in (CAR.HONDA_ACCORD, CAR.HONDA_INSIGHT):
    other = owner(car)
    assert other.civic_learner is None and other.learner_version is None
    other.set_factors(0.01, 5.0)  # the shared learner keeps its own range
    # the Insight's wind factor is bounded to [0.5, 1.5] (test_insight_tuning.py); its gas factor keeps the shared range
    assert (other.bosch_gas_factor, other.bosch_wind_factor) == (0.01, 1.5 if car == CAR.HONDA_INSIGHT else 5.0)


def test_crv_5g_gets_the_learner_with_its_own_calibration_and_no_launch():
  c = owner(CAR.HONDA_CRV_5G)
  assert c.civic_learner is not None and c.civic_learner.calib is gl.CRV_CALIB
  assert c.learner_version == gl.LEARN_VERSION
  assert not c.launch_tune_enabled  # target has no Smooth Launch window; launch_tune is Accord-only


def test_civic_calibration_is_unchanged():
  c = owner()
  assert c.civic_learner.calib is gl.CIVIC_CALIB
  assert gl.CIVIC_CALIB == gl.GasLearnerCalib(gl.CIVIC_PITCH_BIAS, gl.CIVIC_HILL_GAS_GAIN, gl.CIVIC_GAS_LEARN_SPEED, False)
  for force, hill, factor, min_gas in [(0.5, 0.0, 1.0, -0.2), (1.2, 0.3, 1.3, -0.2), (-0.4, -0.5, 0.7, -0.2), (1.9, 0.8, 1.6, 0.1)]:
    assert gl.gas_lookup_accel(force, hill, factor, min_gas) == gl.gas_lookup_accel(force, hill, factor, min_gas, gl.CIVIC_CALIB)


def test_crv_saved_factor_0419_is_kept_above_the_crv_floor():
  # CR-V gas floor is 0.3 (owner's call 2026-12-11), so an old shared-learner 0.419 is kept; 0.2 clamps to 0.3.
  # The Civic keeps the 0.6 floor.
  c = owner(CAR.HONDA_CRV_5G)
  c.set_factors(0.419, 1.0)
  assert c.bosch_gas_factor == 0.419
  c.set_factors(0.2, 1.0)
  assert c.bosch_gas_factor == 0.3
  civic = owner()
  civic.set_factors(0.419, 1.0)
  assert civic.bosch_gas_factor == gl.HARD_LO == 0.6


def test_crv_decay_keeps_the_crv_floor():
  # Not learning: the factor drifts toward SOFT_LO at 0.01/min and is never re-clamped to the 0.6 Civic floor.
  from opendbc.car.honda.bosch_gas_learner import CRV_CALIB, CivicGasLearner
  crv = CivicGasLearner(0.3, 1.0, calib=CRV_CALIB)
  for _ in range(50 * 60):  # 60 s at 50 Hz, disengaged
    crv.update(0.0, 0.0, 0.0, 0.0, False, False, False, 10.0, 0.0, False)
  assert abs(crv.raw_gasfactor - 0.31) < 1e-6


def _crv_under_delivery(calib, factor=1.4, accel=1.4, ticks=300):
  c = owner(CAR.HONDA_CRV_5G)
  c.civic_learner.calib = calib
  c.set_factors(factor, 1.0)
  c.pitch = calib.pitch_bias
  seen = []
  for _ in range(ticks):
    cc, cs = inputs(measured=0.5)  # delivers less than commanded: gas_error > 0
    c.update(cc, cs, accel)
    seen.append(c.civic_learner.raw_gasfactor)
  return c, seen


def test_crv_gas_factor_may_not_rise_while_the_gas_table_is_saturated(monkeypatch):
  monkeypatch.setattr(bosch_longitudinal, "STEADY_GAS_CARS", frozenset())  # the learner; with the steady map it is off
  # Force (accel + wind, ~1.5) is below BOSCH_ACCEL_MAX, but force * factor 1.4 puts the lookup past BP[-1] (the gas sits at 1600).
  c, seen = _crv_under_delivery(gl.CRV_CALIB)
  assert c.civic_learner.learning and c.civic_learner.last_gas_error > 0
  assert max(seen) <= 1.4 and seen[-1] < 1.4
  # control: the same run without the guard winds the factor up (the legacy bug)
  _, unguarded = _crv_under_delivery(dataclasses.replace(gl.CRV_CALIB, guard_lookup_saturation=False))
  assert max(unguarded) > 1.5


def test_civic_saved_factors_use_the_ns_range():
  c = owner()
  c.set_factors(3.0, 0.1)
  assert (c.bosch_gas_factor, c.bosch_wind_factor) == (gl.HARD_HI, gl.HARD_LO)
  assert c.civic_learner.gasfactor == gl.HARD_HI  # applied factor starts at the saved value, no transient
  c.set_factors(float("nan"), float("inf"))
  assert (c.bosch_gas_factor, c.bosch_wind_factor) == (1.0, 1.0)


def test_steady_under_delivery_raises_the_gas_factor():
  c = owner()
  drive(c, [0.5] * 100, measured=0.3)
  assert c.civic_learner.learning
  assert c.civic_learner.last_gas_error == pytest.approx(0.2)
  assert 1.0 < c.civic_learner.gasfactor < c.bosch_gas_factor  # applied trails learned through the filter


def test_learner_uses_the_command_from_half_a_second_ago():
  learner = gl.CivicGasLearner()
  args = dict(a_ego=0.5, gas_pedal_force=0.5, wind_brake_ms2=0.0, engaged=True, gas_pressed=False,
              brake_pressed=False, v_ego=20.0, pitch=FLAT, at_accel_max=False)
  learner.update(accel_cmd=0.3, **args)  # engagement edge fills the window with 0.3
  for _ in range(gl.LAG_TICKS - 1):
    learner.update(accel_cmd=0.3, **args)
  learner.update(accel_cmd=0.35, **args)  # newest differs, oldest is still 0.3
  assert learner.last_gas_error == pytest.approx(0.3 - 0.5)


@pytest.mark.parametrize("pitch", [FLAT + 0.03, FLAT - 0.03])
def test_no_learning_on_grades(pitch):
  c = owner()
  drive(c, [0.5] * 100, measured=0.3, pitch=pitch)
  assert not c.civic_learner.learning and c.bosch_gas_factor == 1.0


def test_no_learning_while_the_command_ramps():
  c = owner()
  drive(c, [i / 100 for i in range(100)], measured=0.0)  # 1 m/s^2 over 2 s = 0.5 m/s^3, above the 0.3 gate
  assert c.bosch_gas_factor == 1.0


def test_no_learning_with_driver_gas_or_brake_or_standstill():
  for kw in (dict(gas=True), dict(brake=True), dict(speed=0.0)):
    c = owner()
    c.pitch = FLAT
    for _ in range(100):
      cc, cs = inputs(measured=0.3, **kw)
      c.update(cc, cs, 0.5)
    assert c.bosch_gas_factor == 1.0, kw


def test_factor_decays_back_inside_the_soft_band():
  learner = gl.CivicGasLearner(1.5, 1.0)
  learner.update(0.0, 0.0, 0.0, 0.0, engaged=False, gas_pressed=False, brake_pressed=False, v_ego=0.0, pitch=FLAT,
                 at_accel_max=False)
  assert learner.raw_gasfactor == pytest.approx(1.5 - gl.DECAY_PER_TICK)
  inside = gl.CivicGasLearner(1.2, 1.0)
  inside.update(0.0, 0.0, 0.0, 0.0, engaged=False, gas_pressed=False, brake_pressed=False, v_ego=0.0, pitch=FLAT,
                at_accel_max=False)
  assert inside.raw_gasfactor == 1.2


def test_gas_lookup_is_unchanged_on_flat_road_and_gains_on_climbs():
  hill_flat = math.sin(FLAT) * ACCELERATION_DUE_TO_GRAVITY
  assert gl.gas_lookup_accel(0.5 + hill_flat, hill_flat, 1.0, -0.2) == pytest.approx(0.5 + hill_flat)
  # factor scales the offset from the gas-on threshold, not the hill term
  assert gl.gas_lookup_accel(0.5 + hill_flat, hill_flat, 1.2, -0.2) == pytest.approx((0.5 + 0.2) * 1.2 - 0.2 + hill_flat)
  hill = 0.8
  assert gl.gas_lookup_accel(hill, hill, 1.0, -0.2) == pytest.approx(hill + 0.1 * (hill - hill_flat))


def test_civic_gas_table_is_1200():
  c = owner()
  assert c.params.BOSCH_GAS_LOOKUP_BP == [-0.2, 2.0] and c.params.BOSCH_GAS_LOOKUP_V == [0, 1200]


class FakeParams:
  def __init__(self, gas, wind):
    self.values = {"HondaGasFactorParams": gas, "HondaWindFactorParams": wind}

  def get(self, key, return_default=False):
    return self.values[key]

  def put(self, key, value):
    self.values[key] = value


def test_old_saved_factors_are_reset_once(tmp_path):
  from openpilot.starpilot.car.honda.longitudinal import BoschLearningParams
  meta = str(tmp_path / "meta.json")
  saved = FakeParams(1.4, 0.7)
  first = BoschLearningParams(saved, owner(), meta_path=meta)
  assert (first.owner.bosch_gas_factor, first.owner.bosch_wind_factor) == (1.0, 1.0)
  assert saved.values == {"HondaGasFactorParams": 1.0, "HondaWindFactorParams": 1.0}
  saved.values = {"HondaGasFactorParams": 1.3, "HondaWindFactorParams": 0.9}  # learned on the new math
  second = BoschLearningParams(saved, owner(), meta_path=meta)
  assert (second.owner.bosch_gas_factor, second.owner.bosch_wind_factor) == (1.3, 0.9)


def test_other_cars_never_reset_saved_factors(tmp_path):
  from openpilot.starpilot.car.honda.longitudinal import BoschLearningParams
  meta = tmp_path / "meta.json"
  saved = FakeParams(1.4, 0.7)
  learning = BoschLearningParams(saved, owner(CAR.HONDA_ACCORD), meta_path=str(meta))
  assert (learning.owner.bosch_gas_factor, learning.owner.bosch_wind_factor) == (1.4, 0.7)
  assert not meta.exists()


def test_crv_gas_floor_and_start():
  from opendbc.car.honda.bosch_gas_learner import CIVIC_CALIB, CRV_CALIB, CivicGasLearner, HARD_LO
  assert CIVIC_CALIB.gas_hard_lo == HARD_LO == 0.6 and CIVIC_CALIB.start_gasfactor == 1.0
  assert CRV_CALIB.gas_hard_lo == 0.3 and CRV_CALIB.start_gasfactor == 0.6
  crv = CivicGasLearner(0.3, 1.0, calib=CRV_CALIB)
  assert crv.raw_gasfactor == 0.3
  crv.load(0.1, 0.1)
  assert crv.raw_gasfactor == 0.3 and crv.raw_windfactor == HARD_LO  # wind floor unchanged
  civic = CivicGasLearner(0.3, 1.0)
  assert civic.raw_gasfactor == HARD_LO


def test_odyssey_gets_the_learner_with_its_own_calibration():
  c = owner(CAR.HONDA_ODYSSEY_5G_MMR)
  assert isinstance(c.civic_learner, gl.CivicGasLearner) and c.civic_learner.calib is gl.ODYSSEY_CALIB
  assert gl.ODYSSEY_CALIB == gl.GasLearnerCalib(0.002, 1.0, 150.0, True, gas_hard_lo=0.3, start_gasfactor=0.5)
  assert c.learner_version == gl.LEARN_VERSION and c.learner_start_gas == 0.5
  assert c.bosch_gas_factor == 0.5 and not c.launch_tune_enabled


def test_crv_and_civic_calibs_and_learner_class_unchanged():
  assert gl.CRV_CALIB == gl.GasLearnerCalib(0.0, 1.0, 150.0, True, gas_hard_lo=0.3, start_gasfactor=0.6, scale_hill=True)
  assert gl.CIVIC_CALIB == gl.GasLearnerCalib(0.013, 1.1, 150.0, False)
  for car, calib in ((CAR.HONDA_CRV_5G, gl.CRV_CALIB), (CAR.HONDA_CIVIC_BOSCH, gl.CIVIC_CALIB)):
    c = owner(car)
    assert type(c.civic_learner) is gl.CivicGasLearner and c.civic_learner.calib is calib


def test_calib_cars_are_exactly_civic_crv_odyssey_and_accord_stays_shared():
  from opendbc.car.honda.bosch_longitudinal import GAS_LEARNER_CALIB
  assert set(GAS_LEARNER_CALIB) == {CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_CRV_5G, CAR.HONDA_ODYSSEY_5G_MMR}
  accord = owner(CAR.HONDA_ACCORD)
  assert accord.civic_learner is None and accord.learner_version is None and accord.learner_start_gas == 1.0


def test_crv_learns_on_level_and_both_slope_directions(monkeypatch):
  monkeypatch.setattr(bosch_longitudinal, "STEADY_GAS_CARS", frozenset())  # the learner; with the steady map it is off
  # The slope arrives with the mount tilt already removed: a level road and mild grades either way must all teach the factor.
  for grade, learns in ((0.0, True), (0.015, True), (-0.015, True), (0.03, False), (-0.03, False)):
    c = owner(CAR.HONDA_CRV_5G)
    drive(c, [0.3] * 60, 0.0, pitch=grade)
    assert c.civic_learner.learning is learns, grade


def test_crv_low_factor_does_not_cut_the_gas_on_a_descent():
  # Route 00000028 20:00: 62 mph, 3.7 % down, asked +0.27, factor 0.41. The unscaled hill term left no gas.
  g = ACCELERATION_DUE_TO_GRAVITY
  hill = -0.037 * g
  force = 0.27 + hill + 0.12
  old = dataclasses.replace(gl.CRV_CALIB, scale_hill=False)
  assert gl.gas_lookup_accel(force, hill, 0.41, -0.2, old) < -0.2  # below the gas-on threshold
  assert gl.gas_lookup_accel(force, hill, 0.41, -0.2, gl.CRV_CALIB) > -0.2
  # level road unchanged, and the hill term follows the factor uphill too
  assert gl.gas_lookup_accel(0.5, 0.0, 0.7, -0.2, gl.CRV_CALIB) == pytest.approx(gl.gas_lookup_accel(0.5, 0.0, 0.7, -0.2, old))
  up = gl.gas_lookup_accel(0.8, 0.3, 0.7, -0.2, gl.CRV_CALIB) - gl.gas_lookup_accel(0.5, 0.0, 0.7, -0.2, gl.CRV_CALIB)
  assert up == pytest.approx(0.7 * 0.3)
