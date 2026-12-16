import math
import time
from types import SimpleNamespace

import pytest

from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, gen_empty_fingerprint, structs
from opendbc.car.honda import bosch_gas_alpha
from opendbc.car.honda.bosch_longitudinal import BoschLongitudinal, bosch_a_harness, qualified
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, CarControllerParams


@pytest.fixture(autouse=True)
def isolated_gas_alpha(tmp_path, monkeypatch):
  # every BoschLongitudinal loads and saves the learned gas alpha; keep it per test, off the real /data file
  monkeypatch.setenv(bosch_gas_alpha.PATH_ENV, str(tmp_path / "alpha.json"))


def owner(identity=CAR.HONDA_ACCORD, launch_tune=None):
  cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
  assert qualified(cp)
  return BoschLongitudinal(cp, CarControllerParams(cp), launch_tune)


def inputs(speed=0.0, measured=0.0, active=True, state="pid", gas=False, brake=False):
  cc = structs.CarControl(longActive=active)
  cc.actuators.longControlState = state
  cs = SimpleNamespace(out=SimpleNamespace(vEgo=speed, aEgo=measured, gasPressed=gas, brakePressed=brake))
  return cc, cs


def test_pitch_observation_retains_odd_frame_sample_for_next_command():
  controller = owner()
  controller.observe_orientation((0.0, 0.1, 0.0))
  controller.observe_orientation(())
  cc, cs = inputs(state="off")
  result = controller.update(cc, cs, 0.0)
  assert result[2] == pytest.approx(math.sin(0.1) * ACCELERATION_DUE_TO_GRAVITY)
  controller.observe_orientation((0.0, -0.1, 0.0))
  assert controller.update(cc, cs, 0.0)[2] < 0


def test_disabled_update_preserves_original_gas_ramp_without_requesting_brakes():
  controller = owner()
  cc, cs = inputs(active=False, state="off")
  controller.observe_orientation((0.0, 0.2, 0.0))
  first = controller.update(cc, cs, 0.0)
  second = controller.update(cc, cs, 0.0)
  assert first[1] == 60.0
  assert second[1] == 120.0
  assert first[3] is second[3] is False
  assert controller.bosch_gas_factor == controller.bosch_wind_factor == 1.0


@pytest.mark.parametrize("identity,rate", ((CAR.HONDA_ACCORD, 50.0), (CAR.HONDA_INSIGHT, 150.0),
                                         (CAR.ACURA_RDX_3G, 300.0), (CAR.ACURA_RDX_3G_MMR, 300.0)))
def test_learning_uses_actual_vehicle_rate_and_driver_gas_override(identity, rate):
  controller = owner(identity)
  cc, cs = inputs(speed=5.0, measured=0.5)  # moving: at standstill the Smooth Launch window would freeze the gas learner
  force = controller.update(cc, cs, 1.0)[2]  # at 5 m/s the wind term is part of the force the error is scaled by
  assert controller.bosch_gas_factor == pytest.approx(1.0 + 0.5 / rate * force)
  previous = controller.bosch_gas_factor
  cs.out.gasPressed = True
  controller.update(cc, cs, 1.0)
  assert controller.bosch_gas_factor == previous


def test_braking_hysteresis_stopping_and_inactive_release():
  # Civic 2022 is not a Bosch-A harness car, so this checks the plain hysteresis without the brake fixes.
  controller = owner(CAR.HONDA_CIVIC_2022)
  cc, cs = inputs(state="off")
  assert controller.update(cc, cs, -0.13)[3]
  assert controller.update(cc, cs, -0.03)[3]
  assert not controller.update(cc, cs, -0.01)[3]
  cc.actuators.longControlState = "stopping"
  assert controller.update(cc, cs, 0.0)[3]  # stopping needs accel <= 0 (MVL 770d31735)
  cc.longActive = False
  assert not controller.update(cc, cs, 0.0)[3]


def test_saved_factors_keep_shared_learner_range_and_reject_invalid_values():
  controller = owner()
  controller.set_factors(0.01, 5.0)
  assert (controller.bosch_gas_factor, controller.bosch_wind_factor) == (0.01, 5.0)
  controller.set_factors(float("nan"), float("inf"))
  assert (controller.bosch_gas_factor, controller.bosch_wind_factor) == (1.0, 1.0)


def test_actual_controller_captures_pitch_on_non_transmit_frame():
  cp = CarInterface.get_params(CAR.HONDA_ACCORD, gen_empty_fingerprint(), [], True, False, False)
  ci = CarInterface(cp)
  ci.update([])
  command = structs.CarControl()
  command.actuators.longControlState = "off"
  ci.apply(command.as_reader(), 1_000_000_000)
  command.orientationNED = [0.0, 0.1, 0.0]
  ci.apply(command.as_reader(), 1_010_000_000)
  command.orientationNED = []
  ci.apply(command.as_reader(), 1_020_000_000)
  assert ci.CC.bosch_longitudinal.pitch == pytest.approx(0.1)
  assert ci.CC.bosch_longitudinal.bosch_last_gas > 0.0


def test_actual_configure_loads_typed_factors_without_startup_rewrite():
  from openpilot.common.params import Params
  from openpilot.common.prefix import OpenpilotPrefix
  from openpilot.starpilot.controller_extensions import configure_controller

  with OpenpilotPrefix():
    saved = Params()
    saved.put("HondaGasFactorParams", 1.25, block=True)
    saved.put("HondaWindFactorParams", 0.85, block=True)
    cp = CarInterface.get_params(CAR.HONDA_ACCORD, gen_empty_fingerprint(), [], True, False, False)
    ci = CarInterface(cp)
    configure_controller(ci, saved)
    learning = ci.CC.bosch_learning_params
    assert learning.owner is ci.CC.bosch_longitudinal
    assert (learning.owner.bosch_gas_factor, learning.owner.bosch_wind_factor) == (1.25, 0.85)
    learning.owner.set_factors(1.1, 0.9)
    learning.persist(0)
    learning.persist(5999)
    assert saved.get("HondaGasFactorParams") == 1.25
    assert saved.get("HondaWindFactorParams") == 0.85
    learning.persist(6000)
    deadline = time.monotonic() + 2.0
    while saved.get("HondaWindFactorParams") != 0.9 and time.monotonic() < deadline:
      time.sleep(0.01)
    assert saved.get("HondaGasFactorParams") == pytest.approx(1.1)
    assert saved.get("HondaWindFactorParams") == pytest.approx(0.9)
    writes = []
    learning.params = SimpleNamespace(put=lambda *args: writes.append(args))
    learning.persist(12000)
    assert writes == []
    learning.owner.set_factors(1.2, 0.9)
    learning.persist(18000)
    assert writes == [("HondaGasFactorParams", 1.2), ("HondaWindFactorParams", 0.9)]


def test_civic_brake_request_starts_deeper_and_coasts_the_band_above():
  controller = owner(CAR.HONDA_CIVIC_BOSCH)
  cc, cs = inputs(speed=3.0)
  assert not controller.update(cc, cs, -0.15)[3]
  assert controller.update(cc, cs, -0.30)[3]


def test_civic_brake_request_holds_at_least_its_minimum_unless_accel_is_asked():
  from opendbc.car.honda.bosch_longitudinal import BOSCH_A_BRAKE_MIN_HOLD_S
  controller = owner(CAR.HONDA_CIVIC_BOSCH)
  cc, cs = inputs(speed=3.0)
  assert controller.update(cc, cs, -0.4)[3]
  frames = 0
  while controller.update(cc, cs, 0.05)[3]:
    frames += 1
  assert frames * controller.brake_edge.dt == pytest.approx(BOSCH_A_BRAKE_MIN_HOLD_S, abs=0.03)
  assert controller.update(cc, cs, -0.4)[3]
  assert not controller.update(cc, cs, 0.5)[3]  # a clear accel request ends the hold at once


def test_civic_gas_after_release_ramps_from_35_instead_of_jumping_to_the_cap():
  from opendbc.car.honda.bosch_longitudinal import BOSCH_A_RELEASE_GAS_RAMP_S, BOSCH_A_RELEASE_GAS_START
  controller = owner(CAR.HONDA_CIVIC_BOSCH)
  cc, cs = inputs(speed=3.0)
  for _ in range(100):
    controller.update(cc, cs, -0.4)
  controller.gas_alpha = 0.0  # this fixture holds aEgo at 0, which would otherwise teach the zero-gas offset
  gases = []
  for _ in range(int(BOSCH_A_RELEASE_GAS_RAMP_S / controller.brake_edge.dt) + 20):
    _, gas, _, braking = controller.update(cc, cs, 0.3)
    assert not braking
    gases.append(gas)
  assert gases[0] <= BOSCH_A_RELEASE_GAS_START
  assert all(b >= a - 1e-6 for a, b in zip(gases, gases[1:], strict=False))
  # 1 s ramp; the per-frame step scales with the Civic cap (~9.3 at 750, ~15 at 1200 since 2026-12-13)
  assert max(b - a for a, b in zip(gases, gases[1:], strict=False)) < 20.0
  free = owner(CAR.HONDA_CIVIC_BOSCH)
  for _ in range(100):
    target = free.update(cc, cs, 0.3)[1]
  assert gases[-1] == pytest.approx(target, rel=0.05)


def test_civic_brake_edge_keeps_stopping_and_long_drop_behavior():
  controller = owner(CAR.HONDA_CIVIC_BOSCH)
  cc, cs = inputs(speed=1.0, state="stopping")
  assert controller.update(cc, cs, 0.0)[3]  # stopping needs accel <= 0 (MVL 770d31735)
  cc.longActive = False
  assert not controller.update(cc, cs, -1.0)[3]


def test_brake_fixes_run_on_bosch_a_harness_cars_only():
  for identity in (CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_CRV_5G, CAR.HONDA_ACCORD,
                   CAR.HONDA_ODYSSEY_5G_MMR, CAR.ACURA_RDX_3G_MMR, CAR.ACURA_MDX_4G, CAR.ACURA_TLX_2G):
    controller = owner(identity)
    assert controller.brake_edge is not None and controller.brake_onset is not None
  for identity in CAR:
    cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
    if qualified(cp):
      controller = BoschLongitudinal(cp, CarControllerParams(cp))
      assert (controller.brake_edge is not None) == (controller.brake_onset is not None) == bosch_a_harness(cp), identity
  civic_2022 = owner(CAR.HONDA_CIVIC_2022)
  assert civic_2022.brake_edge is None and civic_2022.brake_onset is None
  cp = CarInterface.get_params(CAR.HONDA_CIVIC_BOSCH, gen_empty_fingerprint(), [], True, False, False)
  cp.radarUnavailable = True
  no_radar = BoschLongitudinal(cp, CarControllerParams(cp))
  assert no_radar.brake_edge is None and no_radar.brake_onset is None


def test_crv_brake_edge_holds_the_request_and_ramps_gas_after_release():
  from opendbc.car.honda.bosch_longitudinal import BOSCH_A_RELEASE_GAS_RAMP_S, BOSCH_A_RELEASE_GAS_START
  controller = owner(CAR.HONDA_CRV_5G)
  cc, cs = inputs(speed=3.0)
  assert not controller.update(cc, cs, -0.15)[3]
  for _ in range(100):
    assert controller.update(cc, cs, -0.4)[3]
  gases = []
  for _ in range(int(BOSCH_A_RELEASE_GAS_RAMP_S / controller.brake_edge.dt) + 20):
    _, gas, _, braking = controller.update(cc, cs, 0.3)
    gases.append(gas)
  assert not braking and gases[0] <= BOSCH_A_RELEASE_GAS_START
  assert all(b >= a - 1e-6 for a, b in zip(gases, gases[1:], strict=False))


def test_brake_edge_launch_from_stopping_ramps_gas_faster_than_a_brake_cycle_release():
  from opendbc.car.honda.bosch_longitudinal import (BOSCH_A_LAUNCH_GAS_RAMP_S, BOSCH_A_RELEASE_GAS_RAMP_S,
                                                    BOSCH_A_RELEASE_GAS_START, BoschABrakeEdge)
  assert BOSCH_A_LAUNCH_GAS_RAMP_S < BOSCH_A_RELEASE_GAS_RAMP_S

  def gas_after_release(stopping_before):
    edge = BoschABrakeEdge(0.02)
    for _ in range(100):  # 2 s of braking: past the minimum hold
      assert edge.update(-0.5, stopping_before, True)
    gases = []
    for _ in range(int(BOSCH_A_RELEASE_GAS_RAMP_S / edge.dt) + 5):
      assert not edge.update(0.5, False, True)
      gases.append(edge.limit_gas(500.))
    return gases

  launch, cycle = gas_after_release(True), gas_after_release(False)
  assert launch[0] == cycle[0] == BOSCH_A_RELEASE_GAS_START
  n_launch = int(round(BOSCH_A_LAUNCH_GAS_RAMP_S / 0.02))
  assert launch[n_launch] == 500. and cycle[n_launch] < 500.
  assert all(a >= b for a, b in zip(launch, cycle, strict=True))
  assert cycle[-1] == 500.

def test_configure_applies_the_saved_launch_tune_preference(tmp_path):
  from openpilot.common.params import Params
  from openpilot.starpilot.controller_extensions import configure_controller

  def configured(identity):
    cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
    ci = CarInterface(cp)
    configure_controller(ci, params)
    return ci

  params = Params(str(tmp_path))
  params.put_bool("HondaBoschLaunchTune", True, block=True)
  ci = configured(CAR.HONDA_ACCORD)
  assert ci.CC.bosch_launch_tune.enabled is True
  assert ci.CC.bosch_longitudinal.launch_tune_enabled
  ci.CC.bosch_learning_params.persist(0)   # the factor saver next to it keeps its own method
  params.put_bool("HondaBoschLaunchTune", False, block=True)
  ci = configured(CAR.HONDA_ACCORD)
  assert ci.CC.bosch_launch_tune.enabled is False
  assert not ci.CC.bosch_longitudinal.launch_tune_enabled
  # The saved preference is stored on; the Accord-only gate stays inside BoschLongitudinal.
  params.put_bool("HondaBoschLaunchTune", True, block=True)
  from openpilot.starpilot.car.honda.longitudinal import BoschLaunchTunePreference
  civic = owner(CAR.HONDA_CIVIC_BOSCH)
  assert BoschLaunchTunePreference(params, civic).enabled is True
  assert not civic.launch_tune_enabled

def test_launch_tune_off_is_bit_identical_over_two_launches():
  # 60 s of a synthetic sequence containing two launches: the switch-off controller must give, frame for
  # frame, the accel, gas, brake request and factors of the current update() gas path (the reference below
  # inlines that path).
  import numpy as np
  from opendbc.car import DT_CTRL
  from opendbc.car.honda.bosch_longitudinal import (BoschABrakeEdge, get_honda_bosch_wind_brake_mps2)
  from opendbc.car.honda.brake_onset import BrakeOnsetCompensation
  from opendbc.car.honda.bosch_low_speed_brake import LowSpeedBrakeAssist

  class Before:
    def __init__(self, params):
      self.params = params
      self.bosch_gas_factor = self.bosch_wind_factor = 1.0
      self.bosch_wind_factor_before_brake = 1.0
      self.bosch_gas_factor_before_gasmax = 1.0
      self.bosch_wind_factor_before_gasmax = 1.0
      self.bosch_last_gas = 0.0
      self.accel = 0.0
      self.brake_edge = BoschABrakeEdge(2 * DT_CTRL)
      self.brake_onset = BrakeOnsetCompensation(2 * DT_CTRL)
      self.low_speed_brake = LowSpeedBrakeAssist(2 * DT_CTRL)

    def update(self, accel, v_ego, a_ego, stopping, long_active, gas_pressed, brake_pressed):
      wind_brake_mps2 = get_honda_bosch_wind_brake_mps2(v_ego)
      min_gas = self.params.BOSCH_GAS_LOOKUP_BP[0]
      self.accel = float(np.clip(accel, self.params.BOSCH_ACCEL_MIN, self.params.BOSCH_ACCEL_MAX))
      target = self.accel
      active = long_active and not gas_pressed and not brake_pressed
      self.accel = self.brake_onset.update(self.accel, active=active and not stopping)
      self.accel = self.low_speed_brake.update(target, self.accel, a_ego, v_ego, active=active, stopping=stopping)
      self.accel = float(np.clip(self.accel, self.params.BOSCH_ACCEL_MIN, self.params.BOSCH_ACCEL_MAX))
      gas_pedal_force = self.accel
      gas_pedal_force += wind_brake_mps2 * self.bosch_wind_factor
      if not stopping and not gas_pressed:
        gas_error = self.accel - a_ego
        if gas_error != 0.0 and gas_pedal_force > min_gas:
          self.bosch_gas_factor = float(np.clip(self.bosch_gas_factor + gas_error / 50.0 * gas_pedal_force, 0.1, 3.0))
        if gas_error != 0.0 and not brake_pressed and v_ego > 0.0:
          wind_adjust = 1.0 + wind_brake_mps2 / 1000.0
          if gas_error > 0.0:
            self.bosch_wind_factor = float(np.clip(self.bosch_wind_factor * wind_adjust, 0.1, 3.0))
          else:
            self.bosch_wind_factor = float(np.clip(self.bosch_wind_factor / wind_adjust, 0.1, 3.0))
        if gas_pedal_force <= 0.0:
          self.bosch_wind_factor = max(self.bosch_wind_factor, self.bosch_wind_factor_before_brake)
        else:
          self.bosch_wind_factor_before_brake = self.bosch_wind_factor
        if gas_pedal_force >= self.params.BOSCH_ACCEL_MAX:
          self.bosch_gas_factor = min(self.bosch_gas_factor, self.bosch_gas_factor_before_gasmax)
          self.bosch_wind_factor = min(self.bosch_wind_factor, self.bosch_wind_factor_before_gasmax)
        else:
          self.bosch_gas_factor_before_gasmax = self.bosch_gas_factor
          self.bosch_wind_factor_before_gasmax = self.bosch_wind_factor
      gas = float(np.interp(gas_pedal_force * self.bosch_gas_factor,
                            self.params.BOSCH_GAS_LOOKUP_BP, self.params.BOSCH_GAS_LOOKUP_V))
      gas = min(gas, max(60.0, self.bosch_last_gas + 60.0))
      braking = self.brake_edge.update(gas_pedal_force, stopping, long_active)
      gas = self.brake_edge.limit_gas(gas)
      self.bosch_last_gas = gas
      return self.accel, gas, gas_pedal_force, braking

  dt = 0.02
  n = int(60.0 / dt)
  accel = np.zeros(n)
  state = ["pid"] * n
  long_active = np.ones(n, dtype=bool)
  gas_pressed = np.zeros(n, dtype=bool)
  brake_pressed = np.zeros(n, dtype=bool)
  accel[0:60] = -0.3
  state[0:60] = ["stopping"] * 60
  accel[60:210] = 0.3 + 0.9 * np.arange(150) / 150.0          # launch 1
  accel[210:600] = 0.15
  accel[600:750] = -0.95
  accel[750:870] = -0.3
  state[750:870] = ["stopping"] * 120
  accel[870:1020] = 1.3                                        # launch 2
  accel[1020:] = 0.2
  v = np.clip(np.concatenate([[0.0], np.cumsum(accel[:-1]) * dt]), 0.0, None)
  a_ego = np.zeros(n)
  a_ego[40:] = (v[25:-15] - v[:-40]) / 0.5
  a_ego[v < 0.05] = 0.0
  long_active[1500:1520] = False
  gas_pressed[2000:2020] = True
  brake_pressed[2500:2520] = True

  cp = CarInterface.get_params(CAR.HONDA_ACCORD, gen_empty_fingerprint(), [], True, False, False)
  params = CarControllerParams(cp)
  controller = BoschLongitudinal(cp, params)
  # Smooth Launch is always on and changes the launch gas by design (see test_bosch_launch.py); this test pins the rest of the
  # path, so the Smooth Launch window is removed here.
  controller.launch_window = controller.launch_learner = None
  ref = Before(params)
  assert not controller.launch_tune_enabled
  controller._learn_gas_alpha = lambda *args: None  # the reference has no zero-gas offset learner
  for k in range(n):
    cc = structs.CarControl(longActive=bool(long_active[k]))
    cc.actuators.longControlState = str(state[k])
    cs = SimpleNamespace(out=SimpleNamespace(vEgo=float(v[k]), aEgo=float(a_ego[k]),
                                             gasPressed=bool(gas_pressed[k]), brakePressed=bool(brake_pressed[k])))
    got = controller.update(cc, cs, float(accel[k]))
    want = ref.update(accel[k], v[k], a_ego[k], state[k] == "stopping", bool(long_active[k]),
                      bool(gas_pressed[k]), bool(brake_pressed[k]))
    assert got == want
    assert (controller.bosch_gas_factor, controller.bosch_wind_factor) == (
      ref.bosch_gas_factor, ref.bosch_wind_factor)
  assert not controller.launch_window_open


def test_launch_tune_freezes_the_learner_in_the_window_and_resumes_after():
  from opendbc.car.honda.bosch_longitudinal import BOSCH_A_LAUNCH_FACTOR
  controller = owner(launch_tune=True)
  controller.set_factors(0.8, 1.1)
  cc, cs = inputs(state="stopping")
  controller.update(cc, cs, -0.2)
  assert controller.launch_window_open
  cc.actuators.longControlState = "pid"
  for _ in range(20):
    # a 1.0 request against zero measured accel: the unfrozen learner would wind the factors up hard
    controller.update(cc, cs, 1.0)
  assert controller.bosch_gas_factor == pytest.approx(0.8)
  assert controller.bosch_wind_factor == pytest.approx(1.1)
  for _ in range(80):  # past the 1.0 s freeze after vEgo exceeds 0.3 m/s
    cs.out.vEgo = 0.5
    cs.out.aEgo = 1.0  # zero gas error, so the hand-over frame adds no learning step
    controller.update(cc, cs, 1.0)
    if not controller.launch_window_open:
      break
  assert controller.bosch_gas_factor == pytest.approx(BOSCH_A_LAUNCH_FACTOR)  # the normal-end hand-over
  before = controller.bosch_gas_factor
  for _ in range(10):
    cs.out.aEgo = 0.0
    controller.update(cc, cs, 1.0)
  assert controller.bosch_gas_factor > before


def test_launch_window_aborts_leave_the_factors_unchanged():
  # An abort (driver gas, driver brake, long-control drop) ends the window at once and must leave the learned
  # factors exactly as they were when the window opened -- no hand-over on an abort.
  for abort in ("gas", "brake", "long_drop"):
    controller = owner(launch_tune=True)
    controller.set_factors(0.8, 1.1)
    cc, cs = inputs(state="stopping")
    controller.update(cc, cs, 0.0)
    assert controller.launch_window_open
    if abort == "gas":
      cs.out.gasPressed = True
    elif abort == "brake":
      cs.out.brakePressed = True
    else:
      cc.longActive = False
    controller.update(cc, cs, 0.0)
    assert not controller.launch_window_open
    assert controller.bosch_gas_factor == pytest.approx(0.8)
    assert controller.bosch_wind_factor == pytest.approx(1.1)


def test_launch_tune_hands_over_on_a_normal_end_without_a_gas_step():
  from opendbc.car.honda.bosch_longitudinal import BOSCH_A_LAUNCH_FACTOR
  assert BOSCH_A_LAUNCH_FACTOR == 1.1
  controller = owner(launch_tune=True)
  controller.set_factors(0.8, 1.0)
  cc, cs = inputs(state="stopping")
  controller.update(cc, cs, 0.0)
  cc.actuators.longControlState = "pid"
  cs.out.vEgo = 0.5
  cs.out.aEgo = 1.0  # zero gas error, so the hand-over is the only factor change
  prev = controller.update(cc, cs, 1.0)[1]
  for _ in range(60):
    prev = controller.update(cc, cs, 1.0)[1]
  gas = controller.update(cc, cs, 1.0)[1]
  assert not controller.launch_window_open
  assert controller.bosch_gas_factor == pytest.approx(1.1)
  assert gas == prev  # the lookup input is unchanged at the hand-over, so the gas has no step


def test_launch_window_rolling_to_a_stop_is_not_a_launch():
  controller = owner(launch_tune=True)
  controller.set_factors(0.8, 1.0)
  cc, cs = inputs(state="stopping")
  cs.out.vEgo = 0.6  # the stopping state starts while the car still rolls
  for _ in range(120):
    controller.update(cc, cs, -0.5)
  assert controller.launch_window_open and controller.launch_move_s is None
  assert controller.bosch_gas_factor == pytest.approx(0.8)  # no hand-over while rolling to the stop
  cs.out.vEgo = 0.0
  controller.update(cc, cs, -0.5)
  cc.actuators.longControlState = "pid"
  cs.out.vEgo = 0.5
  controller.update(cc, cs, 1.0)
  assert controller.launch_move_s == 0.0  # the timer starts with the pull-away


def test_launch_window_never_opens_for_non_accord_or_switch_off():
  for identity in (CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_CRV_5G, CAR.HONDA_CIVIC_2022):
    controller = owner(identity, launch_tune=True)
    assert not controller.launch_tune_enabled
    cc, cs = inputs(state="stopping")
    for _ in range(10):
      controller.update(cc, cs, 0.0)
    assert not controller.launch_window_open, identity
  controller = owner()
  cc, cs = inputs(state="stopping")
  for _ in range(10):
    controller.update(cc, cs, 0.0)
  assert not controller.launch_tune_enabled and not controller.launch_window_open


def test_set_launch_tune_applies_the_preference():
  controller = owner()
  assert not controller.launch_tune_enabled
  controller.set_launch_tune(True)
  assert controller.launch_tune_enabled
  cc, cs = inputs(state="stopping")
  controller.update(cc, cs, 0.0)
  assert controller.launch_window_open
  controller.set_launch_tune(False)
  assert not controller.launch_tune_enabled and not controller.launch_window_open
  civic = owner(CAR.HONDA_CIVIC_BOSCH)
  civic.set_launch_tune(True)
  assert not civic.launch_tune_enabled


def test_brake_edge_needs_a_slowing_request():
  """Downhill: a gas request (accel > 0) plus a negative hill term can put the force under the on threshold; no brake then.
  Ported from bob-unify-car 336bf04370."""
  from opendbc.car.honda.bosch_longitudinal import BoschABrakeEdge, BOSCH_A_BRAKE_FORCE_ON, BOSCH_A_BRAKE_MIN_HOLD_S
  edge = BoschABrakeEdge(0.02)
  low = BOSCH_A_BRAKE_FORCE_ON - 0.5
  assert not edge.update(low, False, True, accel=0.05)
  assert edge.update(low, False, True, accel=0.0)
  # past the minimum hold, a gas request releases even with the force still low
  for _ in range(int(BOSCH_A_BRAKE_MIN_HOLD_S / 0.02) + 2):
    edge.update(low, False, True, accel=-0.1)
  assert not edge.update(low, False, True, accel=0.05)
  # stopping always brakes
  assert edge.update(low, True, True, accel=0.05)
