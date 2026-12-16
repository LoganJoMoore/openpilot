"""Honda steering auto-learner (opendbc/car/honda/lateral_model.py, by mvl-boston) behind the HondaSteerLearner toggle.

Active only on a torque-tune Honda that is not in MEPS angle mode, toggle on; there the default controller is STANDARD
(the upstream feedforward the learner assumes). Off, PID cars and angle cars: nothing changes.
"""
import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, HondaFlags
from openpilot.starpilot.car.honda import steer_learner
from openpilot.starpilot.controller_extensions import configure_controller
from openpilot.starpilot.lateral import controller_selection as cs
from openpilot.starpilot.lateral.controller_selection import ControllerMode

ANGLE = structs.CarParams.SteerControlType.angle


class FakeParams:
  def __init__(self, **values):
    self.values = values
    self.puts = {}

  def get_param_path(self, key):
    return "/nonexistent/" + key   # no saved controller selection

  def get(self, key, block=False, return_default=False):
    return self.values.get(key)

  def put(self, key, value, block=False):
    self.puts[key] = value
    self.values[key] = value


def cp_for(identity):
  return CarInterface.get_params(identity, gen_empty_fingerprint(), [], False, False, False)


def meps_angle_cp():
  cp = cp_for(CAR.HONDA_CITY_7G)   # torque tune, then apply_angle_mode's result: flag + angle control
  cp.flags |= HondaFlags.MEPS_ANGLE_MODE.value
  cp.steerControlType = ANGLE
  return cp


@pytest.fixture
def toggle(monkeypatch):
  state = {"on": True}
  monkeypatch.setattr(steer_learner, "enabled", lambda params=None: state["on"])
  return state


def learner_of(cp, on=True):
  ci = CarInterface(cp)
  configure_controller(ci, FakeParams(HondaSteerLearner=on))
  return ci


def test_toggle_on_torque_tune_honda_is_standard_and_gets_the_learner(toggle):
  cp = cp_for(CAR.HONDA_CITY_7G)
  assert cp.lateralTuning.which() == "torque" and cs.generic_torque_supported(cp)
  assert cs._default_selection(cp).mode == ControllerMode.STARPILOT   # what it was without the learner
  assert cs.default_selection(cp).mode == ControllerMode.STANDARD
  assert cs.selection_from_bytes(cp, None).mode == ControllerMode.STANDARD
  ci = learner_of(cp)
  assert ci.CC.lat_model is not None and ci.CC.lat_model_store is not None


def test_toggle_on_wins_over_a_saved_starpilot_entry(toggle):
  cp = cp_for(CAR.HONDA_CITY_7G)
  raw = cs.replace_mode(None, cp, ControllerMode.STARPILOT)
  toggle["on"] = False
  assert cs.selection_from_bytes(cp, raw).mode == ControllerMode.STARPILOT   # off: the saved choice, exactly
  assert cs.selection_from_bytes(cp, raw).source == "saved"
  toggle["on"] = True
  assert cs.selection_from_bytes(cp, raw).mode == ControllerMode.STANDARD
  assert cs.selection_from_bytes(cp, raw).source == "saved"


def test_toggle_off_is_unchanged_and_has_no_learner(toggle):
  toggle["on"] = False
  cp = cp_for(CAR.HONDA_CITY_7G)
  assert cs.default_selection(cp) == cs._default_selection(cp)
  assert cs.default_selection(cp).mode == ControllerMode.STARPILOT
  ci = learner_of(cp, on=False)
  assert ci.CC.lat_model is None and ci.CC.lat_model_store is None


@pytest.mark.parametrize("on", (True, False))
def test_pid_honda_is_untouched(toggle, on):
  toggle["on"] = on
  cp = cp_for(CAR.HONDA_CIVIC)
  assert cp.lateralTuning.which() == "pid"
  assert not steer_learner.supported(cp)
  assert cs.default_selection(cp) == cs._default_selection(cp)
  assert learner_of(cp, on).CC.lat_model is None


@pytest.mark.parametrize("on", (True, False))
def test_meps_angle_honda_is_untouched(toggle, on):
  toggle["on"] = on
  cp = meps_angle_cp()
  assert not steer_learner.supported(cp)
  assert cs.default_selection(cp) == cs._default_selection(cp)
  assert learner_of(cp, on).CC.lat_model is None
  flag_only = cp_for(CAR.HONDA_CITY_7G)
  flag_only.flags |= HondaFlags.MEPS_ANGLE_MODE.value   # the flag alone is enough to keep it out
  assert not steer_learner.supported(flag_only)


def test_other_brands_are_never_touched(toggle):
  from opendbc.car.toyota.interface import CarInterface as ToyotaInterface
  from opendbc.car.toyota.values import CAR as TOYOTA
  cp = ToyotaInterface.get_params(TOYOTA.TOYOTA_COROLLA_TSS2, gen_empty_fingerprint(), [], False, False, False)
  assert not steer_learner.supported(cp)
  assert cs.default_selection(cp) == cs._default_selection(cp)


def test_carcontroller_applies_the_learner_and_reports_effective_torque(toggle):
  cp = cp_for(CAR.HONDA_CITY_7G)
  with_learner = learner_of(cp)
  without = CarInterface(cp)
  cc = structs.CarControl(enabled=True, latActive=True)
  cc.actuators.torque = 0.3
  cc.actuators.curvature = 0.01
  out = []
  for ci in (with_learner, without):
    ci.update([])
    ci.CS.out = structs.CarState(vEgo=20.0)
    for i in range(50):
      actuators, _ = ci.apply(cc.as_reader(), (10 + i) * 10_000_000)
    out.append(actuators)
  assert without.CC.lat_model is None
  assert out[1].torque == pytest.approx(without.CC.last_torque)
  assert abs(out[0].torque) <= 1.0
  assert with_learner.CC.steer_torque != 0.0 and with_learner.CC.last_torque != 0.0   # the learner path ran
  assert with_learner.CC.lat_model.learned_values()   # the state to persist is non-empty


def test_store_round_trips_one_json_key_and_survives_a_missing_key():
  params = FakeParams()
  store = steer_learner.SteerLearnerStore(params, threaded=False)
  store.put({"HondaLatGain10Params": 1.25})
  assert params.puts[steer_learner.STATE_KEY] == {"HondaLatGain10Params": 1.25}
  assert steer_learner.SteerLearnerStore(params, threaded=False).get("HondaLatGain10Params") == 1.25
  assert steer_learner.SteerLearnerStore(FakeParams(), threaded=False).get("HondaLatGain10Params") is None

  class Broken(FakeParams):
    def get(self, *args, **kwargs):
      raise KeyError("unknown key")

    def put(self, *args, **kwargs):
      raise KeyError("unknown key")

  store = steer_learner.SteerLearnerStore(Broken(), threaded=False)
  assert store.get("x") is None
  store.put({"x": 1.0})   # must not raise
  assert steer_learner.enabled(Broken()) is True


def test_pid_honda_forced_to_torque_gets_no_learner(toggle, tmp_path):
  from openpilot.starpilot.vehicle_preferences import VehicleStartupPreferences
  cp = cp_for(CAR.HONDA_CIVIC)
  raw = cs.replace_mode(None, cp, ControllerMode.STARPILOT, force_torque=True)
  prepared = VehicleStartupPreferences(controller_selection=raw).prepare(cp)
  assert prepared.lateralTuning.which() == "torque"   # the user's conversion made it look like a torque tune
  assert cs.selection_from_bytes(prepared, raw).mode == ControllerMode.STARPILOT   # their choice stands
  saved = tmp_path / "doc"
  saved.write_bytes(raw)
  params = FakeParams(HondaSteerLearner=True)
  params.get_param_path = lambda key: str(saved)
  ci = CarInterface(prepared)
  configure_controller(ci, params)
  assert ci.CC.lat_model is None
