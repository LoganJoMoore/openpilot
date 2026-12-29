"""Smoother Stops: earlier, even braking for a stop the driving model already expects."""
import math
from types import SimpleNamespace

import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.starpilot.longitudinal.smooth_stop import (
  AWAY, BUILD_JERK, CLEAR_S, CONFIRM_S, EASE_JERK, KEY, MAX_BRAKE, MAX_LEVEL, SHARE, SmoothStop, read_level, stop_share)


def params(tmp_path, **values):
  for key, value in values.items():
    (tmp_path / key).write_bytes(value)
  return SimpleNamespace(get_param_path=lambda key: str(tmp_path / key))


def stopper(level=5.0):
  rule = SmoothStop()
  rule.level = level
  return rule


def ask(rule, target=-0.3, path_end=120.0, end_speed=2.0, path_lat=0.0, v_ego=17.0, lead=False, allowed=True):
  return rule.limit(target, path_end=path_end, end_speed=end_speed, path_lat=path_lat, v_ego=v_ego, lead=lead, allowed=allowed)


def approach(level, v=17.0, stop=120.0, late=lambda room: 0.0, model=lambda v, room: 0.0):
  """Drive up to a stop the model sees `late(room)` meters too far; returns the braking and the room left."""
  rule, accel, asked = stopper(level), 0.0, []
  while v > 0.3 and stop > -20.0:
    target = ask(rule, target=model(v, stop), path_end=max(stop + late(stop), 0.0), end_speed=0.0, v_ego=v)
    accel += min(max(target - accel, -0.25), 0.15)
    v, stop = max(v + accel * DT_MDL, 0.0), stop - v * DT_MDL
    asked.append(target)
    if v < 3.0:  # the model finishes the stop
      break
  return asked, v, stop


@pytest.mark.parametrize('raw,level', [(None, 1.0), (b'0', 0.0), (b'5', 5.0), (b'10.0', 10.0), (b'11', 0.0), (b'-1', 0.0), (b'nan', 0.0), (b'x', 0.0)])
def test_saved_level(raw, level, tmp_path):
  assert read_level(params(tmp_path, **({} if raw is None else {KEY: raw}))) == level


def test_safe_mode_is_off(tmp_path):
  assert read_level(params(tmp_path, **{KEY: b'5', 'SafeMode': b'1'})) == 0.0


def test_slider_goes_from_careful_to_early():
  shares = [stop_share(level) for level in range(1, int(MAX_LEVEL) + 1)]
  assert shares[0] == SHARE[0] and shares[-1] == pytest.approx(SHARE[1]) and shares == sorted(shares)


def test_off_changes_nothing():
  rule = stopper(0.0)
  assert all(ask(rule, target=t) == t for t in (-3.0, -0.3, 0.0, 1.5) for _ in range(40))


def test_even_and_gentle_for_an_expected_stop():
  asked, v, room = approach(5.0)
  assert min(asked) > -1.6  # 17 m/s in 120 m needs 1.2
  assert v < 3.5 and 0.0 < room < 12.0


def late_model(v, room):
  """Like route 43 30:01: light at first, then hard for the real stop."""
  return -min(v ** 2 / (2.0 * max(room - 1.0, 0.5)), 3.5) if room < 45.0 else -0.2


@pytest.mark.parametrize('level', [1.0, 5.0, 10.0])
@pytest.mark.parametrize('shift', [0.0, 5.0, 15.0])
def test_softer_and_no_farther_than_the_model_alone(level, shift):
  # close to the stop the model's path ends `shift` meters too far
  late = lambda room: shift if room < 60.0 else 0.0  # noqa: E731
  alone, _, alone_room = approach(0.0, late=late, model=late_model)
  asked, _, room = approach(level, late=late, model=late_model)
  assert min(asked) > min(alone) + 0.8 and min(asked) > -2.0
  assert room >= alone_room - 0.05


def test_a_found_stop_moves_away_only_slowly():
  rule = stopper()
  for _ in range(40):
    ask(rule, path_end=60.0)
  before = rule.room
  for _ in range(20):
    ask(rule, path_end=90.0)
  driven = 20 * 17.0 * DT_MDL
  assert rule.room == pytest.approx(before - driven * (1.0 - AWAY))


def test_never_brakes_less_than_the_model():
  rule = stopper(10.0)
  for step in range(200):
    target = -3.5 + step * 0.02
    assert ask(rule, target=target) <= target


def test_waits_until_the_model_is_sure():
  rule = stopper()
  n = 0
  while ask(rule) == -0.3:
    n += 1
    ask(rule, end_speed=12.0) if n == 5 else None  # one frame without the stop starts over
  assert (n + 1) * DT_MDL >= CONFIRM_S + 5 * DT_MDL - 1e-6


def test_builds_gently_and_is_capped():
  rule, last = stopper(), -0.3
  for _ in range(200):
    now = ask(rule, path_end=20.0)
    assert last - now <= BUILD_JERK * DT_MDL + 1e-9 and now >= -MAX_BRAKE
    last = now
  assert last == -MAX_BRAKE


def test_lets_go_gently_when_the_light_turns_green():
  rule = stopper()
  for _ in range(80):
    last = ask(rule)
  assert last < -0.8
  green = []
  for _ in range(60):
    green.append(ask(rule, target=0.5, end_speed=17.0, path_end=170.0))
  assert green[int(CLEAR_S / DT_MDL) + 1] > last
  assert all(b - a <= EASE_JERK * DT_MDL + 1e-9 for a, b in zip([last, *green], green, strict=False) if b < 0.0)
  assert green[-1] == 0.5


@pytest.mark.parametrize('change', [{'lead': True}, {'path_lat': 2.0}, {'v_ego': 5.0}, {'end_speed': 16.0}])
def test_does_not_start(change):
  rule = stopper()
  assert all(ask(rule, **change) == -0.3 for _ in range(60))


def test_a_lead_takes_over():
  rule = stopper()
  for _ in range(80):
    ask(rule)
  for _ in range(60):
    last = ask(rule, lead=True)
  assert last == -0.3


@pytest.mark.parametrize('change', [{'allowed': False}, {'path_end': math.nan}, {'end_speed': math.nan}, {'v_ego': math.inf}])
def test_stops_at_once(change):
  rule = stopper()
  for _ in range(80):
    ask(rule)
  assert rule.brake > 0.5
  assert ask(rule, **change) == -0.3 and rule.brake == 0.0


def test_turned_off_while_braking_eases_out():
  rule = stopper()
  for _ in range(80):
    before = ask(rule)
  rule.level = 0.0
  assert before < ask(rule) < -0.3
  for _ in range(60):
    last = ask(rule)
  assert last == -0.3
