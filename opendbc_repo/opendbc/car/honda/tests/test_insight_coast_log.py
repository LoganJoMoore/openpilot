import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.honda import bosch_gas_alpha
from opendbc.car.honda import carcontroller
from opendbc.car.honda.carcontroller import CarController
from opendbc.car.honda.insight_long import InsightCoastLog
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, DBC

MIN_GAS = -0.2
ARGS = dict(accel=-0.05, wind=0.1, hill=-0.2, v_ego=20.0, a_ego=-0.1, pitch=-0.02, set_speed=25.0)


def step(log, frame, active=True, braking=False, force=-0.1, gas_cmd=0.0, **kw):
  return log.update(frame, active, braking, force, **{**ARGS, "gas_cmd": gas_cmd, **kw})


def test_enter_logs_once_with_fields():
  log = InsightCoastLog(MIN_GAS)
  assert step(log, 0, gas_cmd=200.0) is None  # positive gas sent
  msg = step(log, 2, force=-0.1)
  assert msg.startswith("INSIGHT_COAST enter")
  for field in ("force=-0.100", "accel=-0.050", "wind=0.100", "hill=-0.200", "vEgo=20.00", "aEgo=-0.100", "pitch=-0.0200", "set=25.00"):
    assert field in msg
  assert step(log, 4, force=-0.15) is None  # still coasting: no per-frame log
  assert step(log, 6, force=-0.12) is None


@pytest.mark.parametrize("kw,reason", [(dict(gas_cmd=200.0), "gas"), (dict(braking=True), "brake"),
                                       (dict(active=False), "inactive"), (dict(active=False, braking=True), "inactive")])
def test_exit_reason_duration_min_force(kw, reason):
  log = InsightCoastLog(MIN_GAS)
  step(log, 10)
  step(log, 12, force=-0.19)
  step(log, 14, force=-0.1)
  msg = step(log, 60, **kw)  # 50 frames at 100 Hz = 0.50 s
  assert f"exit reason={reason}" in msg and "dur=0.50s" in msg and "min_force=-0.190" in msg
  assert step(log, 62, **kw) is None  # not coasting any more: no repeat


def test_force_at_or_below_min_gas_is_coast_even_with_stale_gas_value():
  # hondacan sends no gas at force <= min_gas whatever the lookup value is
  assert step(InsightCoastLog(MIN_GAS), 0, force=MIN_GAS, gas_cmd=50.0).startswith("INSIGHT_COAST enter")


def test_non_coast_states_never_log():
  log = InsightCoastLog(MIN_GAS)
  for frame, kw in enumerate([dict(gas_cmd=300.0), dict(braking=True), dict(active=False), dict(force=MIN_GAS + 0.01, gas_cmd=5.0)]):
    assert step(log, frame, **kw) is None


class Stub:
  """Any attribute not set is 0.0: stands in for the many CarState fields the controller reads."""
  def __init__(self, **kw):
    self.__dict__.update(kw)

  def __getattr__(self, name):
    return 0.0


def run_controller(candidate, with_logger, monkeypatch, tmp_path):
  tmp_path.mkdir(exist_ok=True)  # each run learns from a clean slate: the gas-alpha file persists between controllers
  monkeypatch.setenv(bosch_gas_alpha.PATH_ENV, str(tmp_path / "alpha.json"))
  cp = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], True, False, False)
  controller = CarController(DBC[candidate], cp)
  if controller.bosch_longitudinal is not None:
    controller.bosch_longitudinal.gas_alpha = -0.2  # lookup input <= -0.2 with force > -0.12: zero gas, no brake = coast
  assert (controller.insight_coast_log is not None) == (candidate == CAR.HONDA_INSIGHT)
  if not with_logger:
    controller.insight_coast_log = None
  sent = []
  for i, accel in enumerate([0.5, 0.0, -0.05, -0.1, -0.3, -0.6, -0.1, 0.4] * 6):
    cc = structs.CarControl(enabled=True, longActive=True, latActive=False)
    cc.actuators.accel = accel
    cc.actuators.longControlState = structs.CarControl.Actuators.LongControlState.pid
    cc.hudControl.setSpeed = 25.0
    out = structs.CarState(vEgo=20.0, aEgo=-0.1)
    cs = Stub(out=out, v_cruise_factor=1.0, is_metric=True, dynamic_v_cruise_units=True, stock_brake=Stub(), stock_acc_alive=False)
    _, can_sends = controller.update(cc.as_reader(), cs, i * 10_000_000)
    sent.append([tuple(m) if isinstance(m, (tuple, list)) else m for m in can_sends])
  return sent


@pytest.mark.parametrize("candidate", [CAR.HONDA_INSIGHT, CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_ACCORD])
def test_can_output_identical_with_and_without_logger(candidate, monkeypatch, tmp_path):
  with_log = run_controller(candidate, True, monkeypatch, tmp_path / "with")
  without = run_controller(candidate, False, monkeypatch, tmp_path / "without")
  assert with_log == without
  assert any(with_log)


@pytest.mark.parametrize("candidate,expect_log", [(CAR.HONDA_INSIGHT, True), (CAR.HONDA_CIVIC_BOSCH, False)])
def test_only_insight_logs(candidate, expect_log, monkeypatch, tmp_path):
  lines = []
  monkeypatch.setattr(carcontroller.carlog, "info", lines.append)
  run_controller(candidate, True, monkeypatch, tmp_path)
  assert bool(lines) == expect_log
  assert all(line.startswith("INSIGHT_COAST ") for line in lines)
  if expect_log:
    assert any(line.startswith("INSIGHT_COAST enter") for line in lines)
