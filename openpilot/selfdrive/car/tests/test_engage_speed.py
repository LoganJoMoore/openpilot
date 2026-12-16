from types import SimpleNamespace

from openpilot.common.constants import CV
from openpilot.common.params import Params, UnknownKeyName
from openpilot.selfdrive.car.cruise import (E2E_ENGAGE_SPEED_KPH, ENGAGE_AT_SET_SPEED_KEY, ENGAGE_SPEED_KEY, SET_SPEED_ASSIST_KEY,
                                            VCruiseHelper, engage_initial_speed, engage_keeps_speed, read_engage_at_set_speed,
                                            read_set_speed_assist, read_engage_speed_mph)
from opendbc.car.structs import car


def _engage(v_ego_mph, initial_speed, keep_speed=False):
  helper = VCruiseHelper(car.CarParams(pcmCruise=False, openpilotLongitudinalControl=True))
  cs = SimpleNamespace(vEgo=v_ego_mph * CV.MPH_TO_MS, buttonEvents=[])
  helper.initialize_v_cruise(cs, True, resume=False, initial_speed=initial_speed, keep_speed=keep_speed)
  return helper.v_cruise_kph * CV.KPH_TO_MPH


def _stock_experimental(v_ego_mph, at_set_speed, engage_mph=66, assist=False):
  """A fresh engage with the stock planner in Experimental, the way card_hooks.engage_speed wires it."""
  return _engage(v_ego_mph, engage_initial_speed(40, True, True, at_set_speed, assist, engage_mph=engage_mph),
                 keep_speed=engage_keeps_speed(True, True, assist, at_set_speed))


def test_experimental_keeps_the_current_speed_by_default():
  # Owner's call (2026-12-11): Engage at set speed is off by default, and Experimental keeps the current speed like Chill.
  assert engage_initial_speed(40, True, True) == 40
  assert engage_keeps_speed(True, True)
  for speed in (13, 30, 75):
    assert round(_stock_experimental(speed, at_set_speed=False)) == speed
  assert round(_stock_experimental(2, at_set_speed=False)) == 25  # near standstill falls back to the saved speed


def test_engage_at_set_speed_sets_the_slider_or_the_current_speed_if_faster():
  assert engage_initial_speed(40, True, True, True) == E2E_ENGAGE_SPEED_KPH
  assert not engage_keeps_speed(True, True, at_set_speed=True)
  assert round(E2E_ENGAGE_SPEED_KPH * CV.KPH_TO_MPH) == 66
  assert round(_stock_experimental(30, at_set_speed=True)) == 66
  assert round(_stock_experimental(75, at_set_speed=True)) == 75
  assert round(_stock_experimental(30, at_set_speed=True, engage_mph=45)) == 45
  assert round(_stock_experimental(60, at_set_speed=True, engage_mph=45)) == 60


def test_only_the_stock_planner_in_experimental_uses_the_slider():
  assert engage_initial_speed(40, False, True, True) == 40  # Chill
  assert engage_initial_speed(40, True, False, True) == 40  # StarPilot planner
  assert engage_keeps_speed(False, True, at_set_speed=True)  # Chill still keeps the speed
  assert not engage_keeps_speed(False, False)  # StarPilot planner unchanged
  assert not engage_keeps_speed(True, False, at_set_speed=False)


def test_chill_engage_below_25_mph_keeps_current_speed():
  assert round(_engage(13, 40, keep_speed=True)) == 13
  assert round(_engage(30, 40, keep_speed=True)) == 30
  assert round(_engage(13, 40)) == 25  # without it, the 40 kph floor applies
  assert round(_engage(2, 40, keep_speed=True)) == 25  # near standstill falls back to the saved speed


def test_read_engage_at_set_speed_default_off_and_saved_on(tmp_path):
  params = Params(str(tmp_path))
  assert not read_engage_at_set_speed(params)  # unset: off, matching the params_keys.h default
  params.put_bool(ENGAGE_AT_SET_SPEED_KEY, True, block=True)
  assert read_engage_at_set_speed(params)
  params.put_bool(ENGAGE_AT_SET_SPEED_KEY, False, block=True)
  assert not read_engage_at_set_speed(params)


def test_read_engage_at_set_speed_is_off_with_a_params_library_that_lacks_the_key():
  class OldParams:
    def get(self, key, return_default=False):
      raise UnknownKeyName(key)
  assert not read_engage_at_set_speed(OldParams())


def test_engage_at_set_speed_applies_with_set_speed_assist_on():
  # Owner's call (2026-12-13): the toggle wins over Set Speed Assist's keep-current-speed on a fresh engage.
  assert engage_initial_speed(40, True, True, True, set_speed_assist=True) == E2E_ENGAGE_SPEED_KPH
  assert not engage_keeps_speed(True, True, True, True)
  assert round(_stock_experimental(30, True, assist=True)) == 66
  assert round(_stock_experimental(75, True, assist=True)) == 75
  assert round(_stock_experimental(30, True, engage_mph=45, assist=True)) == 45
  # Toggle off: assist still keeps the current speed.
  assert engage_initial_speed(40, True, True, False, set_speed_assist=True) == 40
  assert engage_keeps_speed(True, True, True, False)
  for speed in (13, 30, 75):
    assert round(_stock_experimental(speed, False, assist=True)) == speed
  # Chill and the StarPilot planner do not change with the setting.
  assert engage_keeps_speed(False, True, set_speed_assist=True)
  assert not engage_keeps_speed(True, False, set_speed_assist=True)
  assert not engage_keeps_speed(False, False, set_speed_assist=True)
  assert engage_initial_speed(40, True, False, True, True) == 40


def test_set_speed_assist_resume_returns_to_the_last_set_speed():
  helper = VCruiseHelper(car.CarParams(pcmCruise=False, openpilotLongitudinalControl=True))
  cs = SimpleNamespace(vEgo=45 * CV.MPH_TO_MS, buttonEvents=[])
  helper.initialize_v_cruise(cs, True, resume=False, initial_speed=40, keep_speed=True)
  assert round(helper.v_cruise_kph * CV.KPH_TO_MPH) == 45
  helper.v_cruise_kph_last = helper.v_cruise_kph
  cs.vEgo = 20 * CV.MPH_TO_MS
  helper.initialize_v_cruise(cs, True, resume=True, initial_speed=40, keep_speed=True)
  assert round(helper.v_cruise_kph * CV.KPH_TO_MPH) == 45


def test_read_set_speed_assist_default_off_and_saved_on(tmp_path):
  from openpilot.starpilot.longitudinal.set_speed_assist.controller import PARAM
  assert SET_SPEED_ASSIST_KEY == PARAM
  params = Params(str(tmp_path))
  assert not read_set_speed_assist(params)
  params.put_bool(SET_SPEED_ASSIST_KEY, True, block=True)
  assert read_set_speed_assist(params)

  class OldParams:
    def get(self, key, return_default=False):
      raise UnknownKeyName(key)
  assert not read_set_speed_assist(OldParams())


def test_engage_speed_uses_the_slider_value():
  assert engage_initial_speed(40, True, True, True, engage_mph=45) == int(round(45 * CV.MPH_TO_KPH))
  assert engage_initial_speed(40, True, True, True, engage_mph=30) == int(round(30 * CV.MPH_TO_KPH))
  assert engage_initial_speed(40, True, True, True, engage_mph=66) == E2E_ENGAGE_SPEED_KPH
  assert engage_initial_speed(40, True, True, False, engage_mph=45) == 40  # toggle off: the current speed is kept instead
  assert engage_initial_speed(40, False, True, True, engage_mph=45) == 40  # Chill
  assert engage_initial_speed(40, True, False, True, engage_mph=45) == 40  # StarPilot planner


def test_read_engage_speed_mph_bounds_and_fallbacks(tmp_path):
  params = Params(str(tmp_path))
  assert read_engage_speed_mph(params) == 66  # unset
  for value in (30, 45, 66):
    params.put(ENGAGE_SPEED_KEY, value, block=True)
    assert read_engage_speed_mph(params) == value
  for value in (29, 67, 0, -5, 1000):
    params.put(ENGAGE_SPEED_KEY, value, block=True)
    assert read_engage_speed_mph(params) == 66  # out of range falls back, not clamped


def test_read_engage_speed_mph_rejects_wrong_types_and_old_libraries():
  class Fake:
    def __init__(self, value):
      self.value = value

    def get(self, key, return_default=False):
      return self.value

  for value in ("45", 45.0, True, None, b"45"):
    assert read_engage_speed_mph(Fake(value)) == 66
  assert read_engage_speed_mph(Fake(30)) == 30
  assert read_engage_speed_mph(Fake(66)) == 66

  class Raising:
    def get(self, key, return_default=False):
      raise UnknownKeyName(key)
  assert read_engage_speed_mph(Raising()) == 66
