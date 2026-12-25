"""Static and replay tests for the Odyssey gas-response loop (odyssey_gas_response.py).

Not road-validated on this fork; these prove the arithmetic and the wiring only."""
from types import SimpleNamespace

import numpy as np
import pytest

from opendbc.can import CANParser
from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.honda import bosch_gas_alpha, odyssey_gas_response as og
from opendbc.car.honda.bosch_gas_learner import ODYSSEY_CALIB
from opendbc.car.honda.bosch_longitudinal import BoschLongitudinal
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, CarControllerParams

WIDE = (-5000.0, 5000.0)
ACC_CONTROL = 0x1DF


@pytest.fixture(autouse=True)
def isolated_gas_alpha(tmp_path, monkeypatch):
  monkeypatch.setenv(bosch_gas_alpha.PATH_ENV, str(tmp_path / "alpha.json"))


def run(response, n, request, aego, limits=WIDE):
  return [response.update(request, aego, True, limits) for _ in range(n)]


def test_delay_buffer_is_25_frames():
  assert og.ODYSSEY_RESPONSE_DELAY_FRAMES == 25
  r = og.OdysseyGasResponse()
  outs = [r.update(0.01 * i, -1.0, True, WIDE) for i in range(25)]
  assert outs == [0.0] * 25  # warmup: nothing positive before the delayed sample exists
  assert len(r.requests) == 25
  out = r.update(0.25, -1.0, True, WIDE)  # the 26th update is the first one with a delayed request
  assert len(r.requests) == 26 and r.requests[0] == 0.0 and out > 0.0
  r.update(0.26, -1.0, True, WIDE)
  assert len(r.requests) == 26 and r.requests[0] == 0.01  # request from exactly 25 updates earlier


def test_error_filter_tau_and_dt():
  r = og.OdysseyGasResponse()
  assert r.error._rc == 0.3 and r.error._dt == pytest.approx(0.02)


def test_p_and_i_response_to_a_constant_error():
  # constant error 0.5 m/s^2: P = 200*0.5 = 100 counts; I adds 200*0.5*0.02 = 2 counts per update
  r = og.OdysseyGasResponse()
  run(r, 25, 0.5, 0.0)
  assert r.correction == 0.0 and r.integral == 0.0
  for k in range(1, 20):
    out = r.update(0.5, 0.0, True, WIDE)
    assert r.integral == pytest.approx(2.0 * k)
    assert out == pytest.approx(min(10.0 * k, 100.0 + 2.0 * k))  # slew-limited until it meets P + I


def test_slew_limit_is_10_counts_per_frame():
  assert og.ODYSSEY_RESPONSE_SLEW_COUNTS == 10.0
  rng = np.random.default_rng(1)
  r = og.OdysseyGasResponse()
  last = 0.0
  for _ in range(600):
    out = r.update(float(rng.uniform(-2, 3)), float(rng.uniform(-2, 3)), True, WIDE)
    assert abs(out - last) <= 10.0 + 1e-9
    last = out
  r = og.OdysseyGasResponse()  # a huge step is still limited
  outs = run(r, 40, 3.0, -3.0)
  assert max(abs(b - a) for a, b in zip([0.0] + outs, outs, strict=False)) <= 10.0 + 1e-9


def primed(base=500.0, gas_max=2000.0, n=60):
  r = og.OdysseyGasResponse()
  gas = [og.apply_gas_response(r, base, 1.0, 0.0, True, False, False, gas_max) for _ in range(n)]
  assert gas[-1] > base and r.correction > 0.0 and r.integral > 0.0 and len(r.requests) > 0
  return r


@pytest.mark.parametrize("kw", ({"long_active": False}, {"braking": True}, {"gas_pressed": True}))
def test_reset_on_inactive_braking_and_gas_pressed(kw):
  r = primed()
  args = dict(long_active=True, braking=False, gas_pressed=False)
  args.update(kw)
  out = og.apply_gas_response(r, 500.0, 1.0, 0.0, args["long_active"], args["braking"], args["gas_pressed"], 2000.0)
  assert out == 500.0  # the base gas, untouched
  assert r.correction == 0.0 and r.integral == 0.0 and len(r.requests) == 0


def test_reset_on_non_finite_input():
  r = primed()
  assert r.update(float("nan"), 0.0, True) == 0.0
  assert r.correction == 0.0 and len(r.requests) == 0


def test_output_is_clipped_to_zero_and_gas_max():
  r = og.OdysseyGasResponse()
  top = [og.apply_gas_response(r, 1995.0, 3.0, -3.0, True, False, False, 2000.0) for _ in range(200)]
  assert max(top) == 2000.0 and min(top) >= 0.0
  r = og.OdysseyGasResponse()
  low = [og.apply_gas_response(r, 30.0, -1.0, 3.0, True, False, False, 2000.0) for _ in range(200)]
  assert min(low) == 0.0 and max(low) <= 30.0


def test_no_trim_when_base_gas_is_zero_or_braking():
  r = og.OdysseyGasResponse()
  for _ in range(200):
    assert og.apply_gas_response(r, 0.0, 3.0, -3.0, True, False, False, 2000.0) == 0.0
    assert og.apply_gas_response(r, 0.0, 3.0, -3.0, True, True, False, 2000.0) == 0.0
  for _ in range(200):  # braking with a positive base gas: no trim either
    assert og.apply_gas_response(r, 400.0, 3.0, -3.0, True, True, False, 2000.0) == 400.0
  assert r.correction == 0.0


def odyssey(enabled=True, monkeypatch=None):
  if monkeypatch is not None:
    monkeypatch.setattr(og, "ODYSSEY_GAS_RESPONSE_ENABLED", enabled)
  cp = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
  return BoschLongitudinal(cp, CarControllerParams(cp))


def long_inputs(measured):
  cc = structs.CarControl(longActive=True)
  cc.actuators.longControlState = "pid"
  cs = SimpleNamespace(out=SimpleNamespace(vEgo=20.0, aEgo=measured, gasPressed=False, brakePressed=False))
  return cc, cs


def test_odyssey_learner_is_frozen_while_enabled(monkeypatch):
  c = odyssey(True, monkeypatch)
  assert c.gas_response is not None and c.civic_learner.calib is ODYSSEY_CALIB and not c.civic_learner.learn_enabled
  before = (c.civic_learner.gasfactor, c.civic_learner.raw_gasfactor, c.civic_learner.windfactor, c.civic_learner.raw_windfactor)
  assert before[0] == before[1] == ODYSSEY_CALIB.start_gasfactor == 0.5 and before[2] == before[3] == 1.0
  c.pitch = ODYSSEY_CALIB.pitch_bias
  for _ in range(400):
    cc, cs = long_inputs(measured=-1.0)
    c.update(cc, cs, 1.0)
  l = c.civic_learner
  assert (l.gasfactor, l.raw_gasfactor, l.windfactor, l.raw_windfactor) == before
  assert not l.learning and l.calib.gas_hard_lo == 0.3
  assert c.bosch_gas_factor == l.raw_gasfactor


def test_odyssey_learner_still_learns_when_disabled(monkeypatch):
  c = odyssey(False, monkeypatch)
  assert c.gas_response is None and c.civic_learner.learn_enabled
  start = c.civic_learner.raw_gasfactor
  c.pitch = ODYSSEY_CALIB.pitch_bias
  for _ in range(400):
    cc, cs = long_inputs(measured=-1.0)
    c.update(cc, cs, 1.0)
  assert c.civic_learner.raw_gasfactor != start


@pytest.mark.parametrize("car", (CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_CRV_5G, CAR.HONDA_ACCORD))
def test_other_cars_have_no_loop_and_keep_learning(car):
  cp = CarInterface.get_params(car, gen_empty_fingerprint(), [], True, False, False)
  c = BoschLongitudinal(cp, CarControllerParams(cp))
  assert c.gas_response is None
  # the CR-V 5G has a steady gas map in place of the learner (bosch_steady_gas.py)
  assert c.civic_learner is None or c.civic_learner.learn_enabled == (car != CAR.HONDA_CRV_5G)


def acc_frames(car, enabled, monkeypatch, frames=120):
  """Drive the real CarInterface.apply and return the ACC_CONTROL frames and every other frame, per step."""
  monkeypatch.setattr(og, "ODYSSEY_GAS_RESPONSE_ENABLED", enabled)
  cp = CarInterface.get_params(car, gen_empty_fingerprint(), [], True, False, False)
  ci = CarInterface(cp)
  ci.update([])
  ci.CS.out.vEgo = 20.0
  ci.CS.out.aEgo = 0.0
  steps = []
  for i in range(frames):
    cc = structs.CarControl()
    cc.enabled = cc.latActive = cc.longActive = True
    cc.actuators.longControlState = "pid"
    cc.actuators.accel = 1.0 if i < 100 else 0.0
    ci.CS.out.aEgo = 0.0
    _, sends = ci.apply(cc.as_reader(), 1_000_000_000 + i * 10_000_000)
    steps.append([(int(a), bytes(d), int(b)) for a, d, b in sends])
  return cp, steps


@pytest.mark.parametrize("car", (CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_CRV_5G, CAR.HONDA_ACCORD))
def test_can_output_is_byte_identical_for_other_cars(car, monkeypatch):
  _, on = acc_frames(car, True, monkeypatch)
  _, off = acc_frames(car, False, monkeypatch)
  assert len(on) == len(off) >= 48
  assert on == off
  assert any(any(a == ACC_CONTROL for a, _, _ in s) for s in on)  # the stream really carries ACC_CONTROL


def decode(cp, sends):
  dbc = "acura_rdx_2020_can_generated"
  out = {}
  for a, d, b in sends:
    if a == ACC_CONTROL:
      parser = CANParser(dbc, [("ACC_CONTROL", b)], b)
      parser.update([(0, [(a, d, b)])])
      out = dict(parser.vl["ACC_CONTROL"])
  return out


def test_odyssey_can_output_differs_only_in_the_gas_command(monkeypatch):
  cp, on = acc_frames(CAR.HONDA_ODYSSEY_5G_MMR, True, monkeypatch)
  _, off = acc_frames(CAR.HONDA_ODYSSEY_5G_MMR, False, monkeypatch)
  assert len(on) == len(off) >= 48
  differing = set()
  gas_changed = False
  for s_on, s_off in zip(on, off, strict=True):
    assert [(a, b) for a, _, b in s_on] == [(a, b) for a, _, b in s_off]  # same messages, same buses
    for (a, d_on, b), (_, d_off, _) in zip(s_on, s_off, strict=True):
      if d_on != d_off:
        assert a == ACC_CONTROL
        v_on, v_off = decode(cp, [(a, d_on, b)]), decode(cp, [(a, d_off, b)])
        diff = {k for k in v_on if v_on[k] != v_off[k]}
        differing |= diff
        gas_changed |= "GAS_COMMAND" in diff
  assert gas_changed
  assert differing <= {"GAS_COMMAND", "CHECKSUM"}


def alpha_run(c, steps=200):
  c.pitch = 0.0
  for _ in range(steps):
    cc, cs = long_inputs(measured=0.5)  # request -0.3 m/s^2 sits inside the gas_alpha window; the error is -0.8
    c.update(cc, cs, -0.3)
  return c.gas_alpha


def test_odyssey_gas_alpha_is_frozen_while_the_loop_is_on(monkeypatch):
  c = odyssey(True, monkeypatch)
  c.gas_alpha = 0.05
  assert alpha_run(c) == 0.05


def test_gas_alpha_still_learns_on_civic_and_odyssey_without_the_loop(monkeypatch):
  monkeypatch.setattr(og, "ODYSSEY_GAS_RESPONSE_ENABLED", True)
  cp = CarInterface.get_params(CAR.HONDA_CIVIC_BOSCH, gen_empty_fingerprint(), [], True, False, False)
  civic = BoschLongitudinal(cp, CarControllerParams(cp))
  civic.gas_alpha = 0.05
  assert alpha_run(civic) != 0.05
  off = odyssey(False, monkeypatch)
  off.gas_alpha = 0.05
  assert alpha_run(off) != 0.05


def test_gas_bridge_unit_gates():
  # Activates at road speed (>= 5 m/s) in [-0.101, 0.0) when coming from non-positive gas.
  assert og.update_gas_bridge(-0.05, 10.0, 0.05, -0.2, True, False, False, False, False, False) == (True, -60.0)
  # Stays active while accel remains in [-0.101, 0.0) even if previous tick was bridged.
  assert og.update_gas_bridge(-0.10, 10.0, 0.05, -0.2, True, False, False, False, False, True) == (True, -60.0)
  # Does not activate when already on positive gas, below 5 m/s, braking, coast_withhold, below -0.101, or force <= min_gas.
  assert og.update_gas_bridge(-0.05, 10.0, 0.05, -0.2, True, False, False, False, True, False) == (False, None)
  assert og.update_gas_bridge(-0.05, 4.9, 0.05, -0.2, True, False, False, False, False, False) == (False, None)
  assert og.update_gas_bridge(-0.05, 10.0, 0.05, -0.2, True, True, False, False, False, False) == (False, None)
  assert og.update_gas_bridge(-0.05, 10.0, 0.05, -0.2, True, False, True, False, False, False) == (False, None)
  assert og.update_gas_bridge(-0.12, 10.0, 0.05, -0.2, True, False, False, False, False, False) == (False, None)
  assert og.update_gas_bridge(-0.05, 10.0, -0.25, -0.2, True, False, False, False, False, False) == (False, None)


def test_odyssey_gas_bridge_packs_minus_60_on_can(monkeypatch):
  monkeypatch.setattr(og, "ODYSSEY_GAS_RESPONSE_ENABLED", True)
  cp = CarInterface.get_params(CAR.HONDA_ODYSSEY_5G_MMR, gen_empty_fingerprint(), [], True, False, False)
  ci = CarInterface(cp)
  ci.update([])
  ci.CS.out.vEgo = 20.0
  ci.CS.out.aEgo = 0.0

  # Frame 0: not active -> _prev_gas_positive False; Frame 2: active at -0.05 -> sends -60 GAS_COMMAND.
  cc0 = structs.CarControl(enabled=True, latActive=True, longActive=False)
  cc0.actuators.longControlState = "off"
  ci.apply(cc0.as_reader(), 1_000_000_000)

  cmds = []
  for i in range(1, 5):
    cc = structs.CarControl(enabled=True, latActive=True, longActive=True)
    cc.actuators.longControlState = "pid"
    cc.actuators.accel = -0.05
    _, sends = ci.apply(cc.as_reader(), 1_000_000_000 + i * 10_000_000)
    vals = decode(cp, sends)
    if vals:
      cmds.append(vals["GAS_COMMAND"])
  assert -60 in cmds

  # Other cars never pack -60 on the same sequence.
  civic_cp = CarInterface.get_params(CAR.HONDA_CIVIC_BOSCH, gen_empty_fingerprint(), [], True, False, False)
  civic_ci = CarInterface(civic_cp)
  civic_ci.update([])
  civic_ci.CS.out.vEgo = 20.0
  civic_ci.apply(cc0.as_reader(), 1_000_000_000)
  civic_cmds = []
  for i in range(1, 5):
    cc = structs.CarControl(enabled=True, latActive=True, longActive=True)
    cc.actuators.longControlState = "pid"
    cc.actuators.accel = -0.05
    _, sends = civic_ci.apply(cc.as_reader(), 1_000_000_000 + i * 10_000_000)
    vals = decode(civic_cp, sends)
    if vals:
      civic_cmds.append(vals["GAS_COMMAND"])
  assert -60 not in civic_cmds
