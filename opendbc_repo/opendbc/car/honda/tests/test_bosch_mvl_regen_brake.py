"""Learned zero-gas offset, low-speed brake PID and stopping ramp ported from MVL (741ecc6bf, 87cbbd552, 770d31735,
c5138a28a, 34ff44694). Static/unit evidence only; nothing here depends on the aarch64 binaries."""
import json
import math
import os

import numpy as np
import pytest

from opendbc.car import ACCEL_MAX_TAKEOFF, ACCELERATION_DUE_TO_GRAVITY, structs
from opendbc.car.honda import bosch_gas_alpha
from opendbc.car.honda.bosch_gas_alpha import GasAlphaStore
from opendbc.car.honda.bosch_gas_learner import gas_lookup_accel
from opendbc.car.honda import bosch_longitudinal
from opendbc.car.honda.bosch_longitudinal import get_honda_bosch_wind_brake_mps2, HONDA_BOSCH_RADARLESS
from opendbc.car.honda.tests.test_bosch_longitudinal import inputs, owner
from opendbc.car.honda.values import CAR

LongCtrlState = structs.CarControl.Actuators.LongControlState


@pytest.fixture(autouse=True)
def alpha_file(tmp_path, monkeypatch):
  path = tmp_path / "alpha.json"
  monkeypatch.setenv(bosch_gas_alpha.PATH_ENV, str(path))
  return path


class FakeClock:
  def __init__(self):
    self.t = 1000.0

  def __call__(self):
    return self.t


def settle(store):
  if store.thread is not None:
    store.thread.join(5)


# ---- gas_alpha == 0 identity -------------------------------------------------------------------------------------

@pytest.mark.parametrize("identity", (CAR.HONDA_ACCORD, CAR.HONDA_CIVIC_2022, CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_CRV_5G,
                                      CAR.HONDA_INSIGHT, CAR.ACURA_RDX_3G))
def test_alpha_zero_is_identical_to_the_pre_port_gas_path(identity, monkeypatch):
  """With alpha == 0 (learning held off) accel, force and gas equal the formulas the code used before the port, for
  every input. The reference below is the pre-port arithmetic; vEgo >= 3 and state pid keep the PID/ramp out."""
  monkeypatch.setattr(bosch_longitudinal, "STEADY_GAS_CARS", frozenset())  # CR-V 5G: the learned path, not the steady map
  controller = owner(identity)
  controller._learn_gas_alpha = lambda *args: None
  min_gas = controller.params.BOSCH_GAS_LOOKUP_BP[0]
  radarless = identity in HONDA_BOSCH_RADARLESS
  for pitch in (0.0, 0.08, -0.08):
    controller.observe_orientation((0.0, pitch, 0.0))
    hill = math.sin(pitch) * ACCELERATION_DUE_TO_GRAVITY
    for v in (3.0, 7.5, 30.0):
      for a_ego in (-1.0, 0.0, 0.7):
        for accel in np.linspace(-4.0, 2.5, 66):
          cc, cs = inputs(speed=v, measured=a_ego)
          last_gas = controller.bosch_last_gas
          wind_before = (controller.civic_learner.windfactor if controller.civic_learner is not None
                         else controller.bosch_wind_factor)
          got_accel, got_gas, got_force, _ = controller.update(cc, cs, float(accel))
          assert controller.gas_alpha == 0.0
          # the upper clip is the panda's 3.5 (StarPilot 7.1.0 Faster Takeoffs); the planner keeps 2.0 unless that toggle asks
          clipped = float(np.clip(accel, controller.params.BOSCH_ACCEL_MIN, ACCEL_MAX_TAKEOFF))
          if controller.brake_onset is None:
            assert got_accel == clipped
          if controller.civic_learner is not None:
            wind = get_honda_bosch_wind_brake_mps2(v) * wind_before
            assert got_force == pytest.approx(got_accel + hill + wind, abs=1e-12)
            lookup = gas_lookup_accel(got_force, hill, controller.civic_learner.gasfactor, min_gas, controller.civic_learner.calib)
          else:
            wind = 0.0 if radarless else get_honda_bosch_wind_brake_mps2(v) * wind_before
            assert got_force == pytest.approx(got_accel + hill + wind, abs=1e-12)
            lookup = got_force * controller.bosch_gas_factor
          want = float(np.interp(lookup, controller.params.BOSCH_GAS_LOOKUP_BP, controller.params.BOSCH_GAS_LOOKUP_V))
          want = min(want, max(60.0, last_gas + 60.0))
          assert got_gas <= want + 1e-9  # the Bosch-A gas ramp after a release only ever lowers gas
          if controller.brake_edge is None:
            assert got_gas == want


def test_nonzero_alpha_shifts_the_lookup_up_and_down():
  base = owner(CAR.HONDA_CIVIC_2022)
  up = owner(CAR.HONDA_CIVIC_2022)
  down = owner(CAR.HONDA_CIVIC_2022)
  for c in (base, up, down):
    c._learn_gas_alpha = lambda *args: None
  up.gas_alpha, down.gas_alpha = 0.1, -0.1
  cc, cs = inputs(speed=10.0)
  for _ in range(10):  # past the 60-unit first-frame cap
    g0, g1, g2 = (c.update(cc, cs, 0.5)[1] for c in (base, up, down))
  assert g2 < g0 < g1
  # the braking decision and the reported force do not include alpha
  assert base.update(cc, cs, -0.05)[2] == up.update(cc, cs, -0.05)[2] == down.update(cc, cs, -0.05)[2]


# ---- learner -----------------------------------------------------------------------------------------------------

def test_alpha_learns_up_when_the_car_decelerates_more_than_asked_and_down_otherwise():
  # force is in the window (BP[0]-0.5, BP[0]+0.1) = (-0.7, -0.1) for accel -0.3; rate 1/50/10 per unit error
  c = owner(CAR.HONDA_ACCORD)
  cc, cs = inputs(speed=5.0, measured=-0.5)  # asked -0.3, got -0.5: error +0.2
  c.update(cc, cs, -0.3)
  assert c.gas_alpha == pytest.approx(0.2 / 50.0 / 10.0)
  settle(c.gas_alpha_store)  # c saves on a background thread; d must not load the file while that write is in flight
  path = bosch_gas_alpha.GasAlphaStore().path
  if os.path.exists(path):
    os.remove(path)  # d starts from a fresh car, not from c's learned value
  d = owner(CAR.HONDA_ACCORD)
  cc, cs = inputs(speed=5.0, measured=0.0)  # error -0.3
  d.update(cc, cs, -0.3)
  assert d.gas_alpha == pytest.approx(-0.3 / 50.0 / 10.0)


@pytest.mark.parametrize("identity,rate", ((CAR.HONDA_ACCORD, 50.0), (CAR.HONDA_CIVIC_BOSCH, 150.0), (CAR.HONDA_INSIGHT, 150.0),
                                         (CAR.ACURA_RDX_3G, 300.0), (CAR.HONDA_CIVIC_2022, 50.0)))
def test_alpha_learn_rate_per_car(identity, rate):
  c = owner(identity)
  cc, cs = inputs(speed=5.0, measured=-0.5)
  c.update(cc, cs, -0.3)
  assert c.gas_alpha == pytest.approx(0.2 / rate / 10.0)


def test_alpha_is_clipped_to_plus_minus_point_two():
  up, down = owner(CAR.HONDA_CIVIC_2022), owner(CAR.HONDA_CIVIC_2022)
  cc, cs = inputs(speed=5.0, measured=-3.0)
  for _ in range(3000):
    up.update(cc, cs, -0.3)
  assert up.gas_alpha == 0.2
  cc, cs = inputs(speed=5.0, measured=3.0)
  for _ in range(3000):
    down.update(cc, cs, -0.3)
  assert down.gas_alpha == -0.2


@pytest.mark.parametrize("kwargs,accel", (
  (dict(speed=1.0), -0.3),              # vEgo must exceed 1 m/s
  (dict(speed=5.0, gas=True), -0.3),    # driver gas
  (dict(speed=5.0, brake=True), -0.3),  # driver brake
  (dict(speed=5.0, active=False), -0.3),
  (dict(speed=5.0, state="off"), -0.3),
  (dict(speed=5.0, state="stopping"), -0.3),
  (dict(speed=5.0), 1.0),               # force above the window (> BP[0]+0.1)
  (dict(speed=5.0), -2.0),              # force below the window (< BP[0]-0.5)
))
def test_alpha_does_not_learn_outside_its_gates(kwargs, accel):
  c = owner(CAR.HONDA_CIVIC_2022)
  cc, cs = inputs(measured=-0.5, **kwargs)
  c.update(cc, cs, accel)
  assert c.gas_alpha == 0.0


def test_alpha_window_follows_the_gas_on_threshold():
  c = owner(CAR.HONDA_CIVIC_2022)
  assert c.params.BOSCH_GAS_LOOKUP_BP[0] == -0.2
  cc, cs = inputs(speed=5.0, measured=-0.8)
  c.update(cc, cs, -0.6)  # force about -0.55: inside (-0.7, -0.1), outside MVL's unshifted (-0.5, 0.1)
  assert c.gas_alpha > 0.0


# ---- persistence -------------------------------------------------------------------------------------------------

def test_store_round_trip_and_atomic_file(alpha_file):
  clock = FakeClock()
  s = GasAlphaStore(clock=clock)
  assert s.path == str(alpha_file) and s.last_saved == 0.0
  assert s.maybe_save(0.123)
  settle(s)
  assert json.loads(alpha_file.read_text()) == {"gas_alpha": 0.123}
  assert os.listdir(alpha_file.parent) == [alpha_file.name]  # no temp file left behind
  assert GasAlphaStore().load() == 0.123
  assert owner(CAR.HONDA_CIVIC_2022).gas_alpha == 0.123


@pytest.mark.parametrize("text", ("", "not json", "[1]", "{}", '{"gas_alpha": "x"}', '{"gas_alpha": null}',
                                  '{"gas_alpha": NaN}', '{"gas_alpha": Infinity}', '{"gas_alpha": 0.5}',
                                  '{"gas_alpha": -0.21}', '{"gas_alpha": true}'))
def test_store_bad_file_loads_zero(alpha_file, text):
  alpha_file.write_text(text)
  assert GasAlphaStore().load() == 0.0
  assert owner(CAR.HONDA_CIVIC_2022).gas_alpha == 0.0


def test_store_missing_file_and_missing_directory(tmp_path, monkeypatch):
  monkeypatch.setenv(bosch_gas_alpha.PATH_ENV, str(tmp_path / "nodir" / "alpha.json"))
  s = GasAlphaStore(clock=FakeClock())
  assert s.last_saved == 0.0
  assert s.maybe_save(0.1)  # attempted without raising ...
  settle(s)
  assert not (tmp_path / "nodir").exists()  # ... and nothing was created
  c = owner(CAR.HONDA_CIVIC_2022)
  c.gas_alpha = 0.15
  c.gas_alpha_store.clock = FakeClock()
  c.gas_alpha_store.maybe_save(c.gas_alpha)
  settle(c.gas_alpha_store)
  assert not (tmp_path / "nodir").exists()


def test_store_default_path_when_env_unset(monkeypatch):
  monkeypatch.delenv(bosch_gas_alpha.PATH_ENV)
  assert GasAlphaStore().path == "/data/honda_bosch_gas_alpha.json"


def test_store_rate_limit_and_unchanged_skip(alpha_file):
  clock = FakeClock()
  s = GasAlphaStore(clock=clock)
  assert not s.maybe_save(0.0)      # equal to the loaded 0.0: skipped
  assert not alpha_file.exists()
  assert s.maybe_save(0.05)
  settle(s)
  clock.t += 0.9
  assert not s.maybe_save(0.15)     # changed, but under 1 s since the last write
  settle(s)
  assert json.loads(alpha_file.read_text())["gas_alpha"] == 0.05
  clock.t += 0.2
  assert not s.maybe_save(0.05)     # 1 s passed, value unchanged
  assert s.maybe_save(0.0501)       # any change is saved
  settle(s)
  assert json.loads(alpha_file.read_text())["gas_alpha"] == 0.0501
  clock.t += 1.0
  assert not s.maybe_save(float("nan")) and not s.maybe_save(0.5)


def test_controller_saves_learned_alpha_without_blocking(alpha_file):
  c = owner(CAR.HONDA_CIVIC_2022)
  cc, cs = inputs(speed=5.0, measured=-3.0)
  for _ in range(300):
    c.update(cc, cs, -0.3)
  settle(c.gas_alpha_store)
  assert c.gas_alpha > 0.002
  assert json.loads(alpha_file.read_text())["gas_alpha"] == pytest.approx(c.gas_alpha_store.last_saved)


# ---- low-speed brake PID -----------------------------------------------------------------------------------------

def test_brake_pid_adds_bounded_extra_brake_below_3_mps():
  c = owner(CAR.HONDA_CIVIC_2022)
  assert c.brake_pid is not None
  cc, cs = inputs(speed=2.0, measured=0.0)  # asked -0.3, car not decelerating: error -0.3
  last = -0.3
  for _ in range(2000):
    accel = c.update(cc, cs, -0.3)[0]
    assert -0.3 - 2.0 - 1e-9 <= accel <= -0.3 + 1e-9
    assert -2.0 <= c.brake_pid.i <= 0.0
    assert accel <= last + 1e-12  # never relaxes while the error persists
    last = accel
  assert last < -0.3 - 1.0
  # k_i 1.0 at 50 Hz and the error uses the accel before the PID: first frame adds error * 1/50
  d = owner(CAR.HONDA_CIVIC_2022)
  assert d.update(cc, cs, -0.3)[0] == pytest.approx(-0.3 - 0.3 / 50.0)
  # never adds gas even for a positive error
  e = owner(CAR.HONDA_CIVIC_2022)
  cc2, cs2 = inputs(speed=2.0, measured=-1.0)
  assert e.update(cc2, cs2, -0.3)[0] == pytest.approx(-0.3)


@pytest.mark.parametrize("speed", (3.0, 3.5, 10.0))
def test_brake_pid_inactive_at_3_mps_and_above(speed):
  c = owner(CAR.HONDA_CIVIC_2022)
  cc, cs = inputs(speed=speed, measured=0.0)
  for _ in range(200):
    assert c.update(cc, cs, -0.3)[0] == -0.3
  assert c.brake_pid.i == 0.0


@pytest.mark.parametrize("accel,speed,kw", ((0.4, 2.0, {}), (-0.3, 0.0, {}), (-0.3, 5e-4, {}), (-0.3, 2.0, dict(active=False)),
                                           (-0.3, 2.0, dict(gas=True))))
def test_brake_pid_inactive_outside_its_window(accel, speed, kw):
  c = owner(CAR.HONDA_CIVIC_2022)
  cc, cs = inputs(speed=speed, measured=0.0, **kw)
  for _ in range(100):
    c.update(cc, cs, accel)
  assert c.brake_pid.i == 0.0


def test_brake_pid_engages_at_zero_accel_but_not_at_standstill():
  c = owner(CAR.HONDA_CIVIC_2022)
  cc, cs = inputs(speed=2.0, measured=0.5)  # asked 0.0, car accelerating: error -0.5
  for _ in range(10):
    c.update(cc, cs, 0.0)
  assert c.brake_pid.i < 0.0
  d = owner(CAR.HONDA_CIVIC_2022)
  cc, cs = inputs(speed=0.0, measured=0.5)
  for _ in range(10):
    d.update(cc, cs, 0.0)
  assert d.brake_pid.i == 0.0


def test_brake_pid_releases_at_point_zero_two_per_frame():
  c = owner(CAR.HONDA_CIVIC_2022)
  cc, cs = inputs(speed=2.0, measured=0.0)
  for _ in range(400):
    c.update(cc, cs, -0.3)
  wound = c.brake_pid.i
  assert wound < -0.5
  cc, cs = inputs(speed=5.0, measured=0.0)
  c.update(cc, cs, -0.3)
  assert c.brake_pid.i == pytest.approx(wound + 0.02)
  for _ in range(200):
    c.update(cc, cs, -0.3)
  assert c.brake_pid.i == 0.0


@pytest.mark.parametrize("identity", (CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_CRV_5G, CAR.HONDA_ACCORD))
def test_brake_pid_is_never_on_bosch_a_cars(identity):
  c = owner(identity)
  assert c.brake_onset is not None and c.low_speed_brake is not None
  assert c.brake_pid is None
  cc, cs = inputs(speed=2.0, measured=0.0)
  c.update(cc, cs, -0.3)  # runs without a PID


# ---- stopping ramp -----------------------------------------------------------------------------------------------

def test_stopping_ramp_limits_how_fast_the_brake_request_drops():
  c = owner(CAR.HONDA_CIVIC_2022)
  cc, cs = inputs(speed=5.0, measured=0.0, state="stopping")
  prev = c.update(cc, cs, -0.1)[0]
  for _ in range(50):
    cur = c.update(cc, cs, -2.0)[0]
    assert cur == pytest.approx(prev - 0.002)  # 0.1 m/s^2 per s at 50 Hz
    prev = cur
  # a shallower request passes at once, and outside stopping nothing is ramped
  assert c.update(cc, cs, -0.01)[0] == -0.01
  cc.actuators.longControlState = "pid"
  assert c.update(cc, cs, -2.0)[0] == -2.0


def test_stopping_is_false_when_accel_is_positive():
  c = owner(CAR.HONDA_CIVIC_2022)
  cc, cs = inputs(speed=5.0, state="stopping")
  assert c.update(cc, cs, 0.5)[3] is False  # the old code forced the brake request on here
  c = owner(CAR.HONDA_CIVIC_2022)
  assert c.update(cc, cs, 0.0)[3] is True
  assert c.update(cc, cs, -0.5)[3] is True
  assert c.stopping_flag(LongCtrlState.pid) is False
  c.accel = 0.01
  assert c.stopping_flag(LongCtrlState.stopping) is False
  c.accel = 0.0
  assert c.stopping_flag(LongCtrlState.stopping) is True


def test_stopping_ramp_is_left_to_low_speed_brake_assist_on_bosch_a_cars():
  c = owner(CAR.HONDA_CRV_5G)
  assert c.low_speed_brake is not None
  cc, cs = inputs(speed=5.0, measured=0.0, state="stopping")
  c.update(cc, cs, -0.1)
  # the MVL ramp would hold this at about -0.102; the assist alone lets a planner command through
  assert c.update(cc, cs, -2.0)[0] == pytest.approx(-2.0, abs=1e-6)
