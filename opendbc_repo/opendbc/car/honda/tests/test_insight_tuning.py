"""Insight-only wind-learner bound (3x slower learn speed, clip [0.5, 1.5]) (replay-based proposal from one drive).

Static and unit evidence only. Every other car must keep its behavior: the tuning tables are keyed on HONDA_INSIGHT.
"""
import math
from types import SimpleNamespace

import pytest

from opendbc.can import CANParser
from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.honda import bosch_gas_alpha
from opendbc.car.honda import bosch_longitudinal as bl
from opendbc.car.honda.bosch_longitudinal import BoschLongitudinal
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, DBC, CarControllerParams

OTHERS = (CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_CRV_5G, CAR.HONDA_ACCORD, CAR.HONDA_ODYSSEY_5G_MMR)
INSIGHT_GAS_BRAKE_SIGNALS = {"GAS_COMMAND", "BRAKE_LIGHTS", "BRAKE_REQUEST"}
STEPS = 96


@pytest.fixture(autouse=True)
def isolated_gas_alpha(tmp_path, monkeypatch):
  monkeypatch.setenv(bosch_gas_alpha.PATH_ENV, str(tmp_path / "alpha.json"))


def owner(identity):
  cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
  return BoschLongitudinal(cp, CarControllerParams(cp))


def tick(c, accel, measured, speed=20.0, pitch=0.0):
  c.pitch = pitch
  cc = structs.CarControl(longActive=True)
  cc.actuators.longControlState = "pid"
  cs = SimpleNamespace(out=SimpleNamespace(vEgo=speed, aEgo=measured, gasPressed=False, brakePressed=False))
  return c.update(cc, cs, accel)


def test_tables_name_only_the_insight():
  assert set(bl.WIND_LEARN_TUNE) == {CAR.HONDA_INSIGHT}
  assert bl.WIND_LEARN_TUNE[CAR.HONDA_INSIGHT] == (3000.0, 0.5, 1.5)


@pytest.mark.parametrize("identity", OTHERS)
def test_other_cars_get_no_wind_bounds(identity):
  c = owner(identity)
  assert c.wind_bounds is None
  assert c.wind_learn_speed == 1000.0


def test_insight_wind_learn_speed_is_three_times_slower():
  insight, accord = owner(CAR.HONDA_INSIGHT), owner(CAR.HONDA_ACCORD)
  assert (insight.wind_learn_speed, accord.wind_learn_speed) == (3000.0, 1000.0)
  for _ in range(150):  # accel above measured: the wind factor rises; far from every clip
    for c in (insight, accord):
      tick(c, 0.6, 0.0, speed=25.0)
  rise_insight, rise_accord = math.log(insight.bosch_wind_factor), math.log(accord.bosch_wind_factor)
  assert rise_accord > 0.0 and rise_insight > 0.0
  assert rise_accord / rise_insight == pytest.approx(3.0, rel=0.02)


def test_insight_wind_factor_clips_at_1_5_and_0_5():
  up = owner(CAR.HONDA_INSIGHT)
  for _ in range(12000):
    tick(up, 0.6, 0.0, speed=30.0)
    assert up.bosch_wind_factor <= 1.5
  assert up.bosch_wind_factor == pytest.approx(1.5)
  down = owner(CAR.HONDA_INSIGHT)
  for _ in range(20000):
    tick(down, 0.2, 1.0, speed=30.0)
    assert down.bosch_wind_factor >= 0.5
  assert down.bosch_wind_factor == pytest.approx(0.5)


def test_other_cars_wind_factor_still_passes_1_5():
  accord = owner(CAR.HONDA_ACCORD)
  accord.set_factors(1.0, 1.9)
  assert accord.bosch_wind_factor == 1.9
  for _ in range(5):
    tick(accord, 0.6, 0.0, speed=30.0)
  assert accord.bosch_wind_factor > 1.5


def test_insight_saved_factor_is_clipped_at_load_and_the_brake_ratchet_cannot_restore_it():
  c = owner(CAR.HONDA_INSIGHT)
  c.set_factors(0.01, 2.36)  # the wind factor the Insight user's drive ended at; gas factor keeps its own range
  assert (c.bosch_gas_factor, c.bosch_wind_factor) == (0.01, 1.5)
  c.set_factors(1.0, 0.2)
  assert c.bosch_wind_factor == 0.5
  c.set_factors(1.0, 2.36)
  for _ in range(20):  # braking: the ratchet keeps the factor at or above the pre-brake value, which is 1.5, not 2.36
    tick(c, -1.0, -0.5, speed=20.0)
  assert c.bosch_wind_factor == 1.5


# ---- CAN output -----------------------------------------------------------------------------------------------------
def drive_can(identity, tuned, monkeypatch, tmp_path, steps=STEPS):
  """CarInterface.apply over a scripted drive (accelerate, hill, coast, brake); returns (time, frames) per step."""
  monkeypatch.setenv(bosch_gas_alpha.PATH_ENV, str(tmp_path / f"alpha-{identity.name}-{tuned}.json"))  # no state shared between runs
  if not tuned:
    monkeypatch.setattr(bl, "WIND_LEARN_TUNE", {})
  cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
  ci = CarInterface(cp)
  ci.update([])
  ci.CC.bosch_longitudinal.set_factors(1.0, 2.0)  # a saved wind factor above the Insight bound, as after the drift drive
  out, t = [], 10_000_000_000
  for i in range(steps):
    ci.CS.out = structs.CarState(vEgo=18.0 + 0.05 * i, aEgo=0.2 * math.sin(i / 7.0))
    cc = structs.CarControl(enabled=True, longActive=True)
    cc.actuators.longControlState = "pid"
    cc.actuators.accel = [0.6, 0.9, -0.05, -0.3, 0.1, -1.2][(i // 8) % 6]
    cc.orientationNED = [0.0, 0.03 * math.sin(i / 11.0), 0.0]
    _, frames = ci.apply(cc.as_reader(), t)
    out.append((t, [(a, bytes(d), bus) for a, d, bus in frames]))
    t += 10_000_000
  return out, cp


@pytest.mark.parametrize("identity", OTHERS)
def test_other_cars_can_output_is_byte_identical_to_the_tuning_removed(identity, monkeypatch, tmp_path):
  tuned, cp = drive_can(identity, True, monkeypatch, tmp_path)
  assert cp.openpilotLongitudinalControl
  plain, _ = drive_can(identity, False, monkeypatch, tmp_path)
  assert len(tuned) == len(plain) >= 48
  assert tuned == plain
  assert any(frames for _, frames in tuned)


def decode_acc_control(identity, steps):
  cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
  ci = CarInterface(cp)
  parser = CANParser(DBC[identity][Bus.pt], [("ACC_CONTROL", 0)], ci.CC.CAN.pt)
  rows = []
  for t, frames in steps:
    parser.update([(t, [(a, d, b) for a, d, b in frames])])
    rows.append(dict(parser.vl["ACC_CONTROL"]))
  return rows


def test_insight_can_output_differs_only_in_the_gas_and_brake_commands(monkeypatch, tmp_path):
  tuned, cp = drive_can(CAR.HONDA_INSIGHT, True, monkeypatch, tmp_path)
  assert cp.openpilotLongitudinalControl
  plain, _ = drive_can(CAR.HONDA_INSIGHT, False, monkeypatch, tmp_path)
  assert len(tuned) == len(plain) >= 48
  changed = set()
  differing_frames = 0
  parser = CANParser(DBC[CAR.HONDA_INSIGHT][Bus.pt], [("ACC_CONTROL", 0)], 0)
  acc_control = parser.dbc.name_to_msg["ACC_CONTROL"]
  for (_, a_frames), (_, b_frames) in zip(tuned, plain, strict=True):
    assert len(a_frames) == len(b_frames)
    for fa, fb in zip(a_frames, b_frames, strict=True):
      assert fa[0] == fb[0] and fa[2] == fb[2]
      if fa[1] == fb[1]:
        continue
      assert fa[0] == acc_control.address, f"only ACC_CONTROL may change, saw {fa[0]:#x}"
      differing_frames += 1
      for sig in acc_control.sigs.values():
        if sig.get_raw_value(fa[1]) != sig.get_raw_value(fb[1]):
          changed.add(sig.name)
  assert differing_frames > 0, "the wind bound must change something"
  assert changed <= INSIGHT_GAS_BRAKE_SIGNALS | {"CHECKSUM", "COUNTER"}, changed
  assert "GAS_COMMAND" in changed
