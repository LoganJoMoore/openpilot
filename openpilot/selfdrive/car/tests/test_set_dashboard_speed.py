"""Match Dashboard Speed: SET takes the number on the dashboard (routes 22/23: dash 40/41/56 saved 38.5/39.8/54.7 mph)."""
import math
from types import SimpleNamespace

import pytest

from opendbc.car.structs import car
from openpilot.common.constants import CV
from openpilot.selfdrive.car.cruise import ButtonType, VCruiseHelper
from openpilot.starpilot.car.card_hooks import read_match_dash

MPH = CV.MPH_TO_MS


def helper(match=True):
  result = VCruiseHelper(car.CarParams(pcmCruise=False, openpilotLongitudinalControl=True))
  result.match_dash = match
  return result


def press_set(wheel, dash, match=True, metric=False, unit=MPH, **kwargs):
  owner = helper(match)
  cs = SimpleNamespace(vEgo=wheel * unit, vEgoCluster=dash * unit, buttonEvents=[])
  owner.initialize_v_cruise(cs, True, resume=False, **{'keep_speed': True, 'is_metric': metric, **kwargs})
  assert owner.v_cruise_cluster_kph == owner.v_cruise_kph
  return owner.v_cruise_kph * (1. if metric else CV.KPH_TO_MPH)


@pytest.mark.parametrize(('wheel', 'dash'), [(38.6, 40), (39.9, 41), (54.4, 56), (27.6, 26), (67.9, 70)])
def test_set_takes_the_dashboard_number(wheel, dash):
  assert press_set(wheel, dash) == pytest.approx(dash, abs=.05)
  assert press_set(wheel, dash, match=False) == pytest.approx(wheel, abs=.35)  # off: the old wheel speed


def test_metric_takes_whole_kph():
  assert press_set(97.1, 100, metric=True, unit=CV.KPH_TO_MS) == 100


@pytest.mark.parametrize('dash', [0., math.nan, math.inf, 30., 60.])
def test_implausible_dashboard_speed_falls_back_to_wheel_speed(dash):
  assert press_set(40., dash) == pytest.approx(40., abs=.35)


def test_floor_speed_limit_and_resume_are_unchanged():
  assert press_set(13., 13.4, keep_speed=False, initial_speed=40) == pytest.approx(40 * CV.KPH_TO_MPH, abs=.01)
  assert press_set(38.6, 40, slc_target_mps=45 * MPH) == pytest.approx(45, abs=.05)
  owner = helper()
  owner.v_cruise_kph = owner.v_cruise_kph_last = 88.5
  owner.initialize_v_cruise(SimpleNamespace(vEgo=38.6 * MPH, vEgoCluster=40 * MPH, buttonEvents=[]), True, resume=True)
  assert owner.v_cruise_kph == 88.5


def test_set_while_pressing_the_gas_takes_the_dashboard_number():
  owner = helper()
  owner.v_cruise_kph = owner.v_cruise_cluster_kph = 56.3
  event = car.CarState.ButtonEvent(type=ButtonType.decelCruise, pressed=True)
  cs = SimpleNamespace(vEgo=48.5 * MPH, vEgoCluster=50 * MPH, gasPressed=True, buttonEvents=[event],
                       cruiseState=SimpleNamespace(available=True, standstill=False, speed=0., speedCluster=0.))
  owner.update_v_cruise(cs, True, False)
  event.pressed = False
  owner.update_v_cruise(cs, True, False)
  assert owner.v_cruise_kph * CV.KPH_TO_MPH == pytest.approx(50, abs=.05)


@pytest.mark.parametrize(('planner', 'long', 'pcm', 'saved', 'expected'), [
  (True, True, False, None, True), (True, True, False, b'0', False), (False, True, False, None, False),
  (True, False, False, None, False), (True, True, True, None, False)])
def test_only_where_the_planner_also_matches_the_dashboard(tmp_path, planner, long, pcm, saved, expected):
  if saved is not None:
    (tmp_path / 'MatchDashSpeed').write_bytes(saved)
  card = SimpleNamespace(stock_planner=planner, CP=SimpleNamespace(openpilotLongitudinalControl=long, pcmCruise=pcm),
                         params=SimpleNamespace(get_param_path=lambda key: tmp_path / key))
  assert read_match_dash(card) is expected
