from types import SimpleNamespace

import pytest

from openpilot.starpilot.longitudinal import lead_comfort as lc
from openpilot.starpilot.longitudinal.cruise_trim import MAX_TRIM, CruiseTrim


def lead(d, v, a=0.0, radar=True, present=True):
  return SimpleNamespace(present=present, radar=radar, dRel=d, vLead=v, aLeadK=a)


def test_far_moving_lead_brakes_only_as_much_as_needed():
  # route 27 30:19: 69 mph, lead 84 m ahead and 11 mph slower, the plan asked -0.74
  out = lc.far_lead_floor((lead(84.2, 25.7, -0.1), None), -0.74, 30.5, 1.1)
  assert -0.4 < out < -0.2


@pytest.mark.parametrize('leads,v_ego,camera_v', [
  ((lead(84., 25.7, -1.5),), 30.5, None),                    # braking hard
  ((lead(84., 25.7), lead(30., 5.)), 30.5, None),            # a second, slow lead
  ((lead(84., 25.7, radar=False),), 30.5, None),             # camera only
  ((lead(84., 3.),), 30.5, None),                            # nearly stopped
  ((lead(84., 25.7),), 30.5, 12.0),                          # the camera sees it much slower
  ((lead(34., 30.0),), 30.5, None),                          # at the following gap
  ((lead(40., 24.0),), 30.5, None),                          # closing fast
  ((lead(20., 9.0),), 12.0, None),                           # low speed
  ((lead(float('nan'), 25.7),), 30.5, None),
  ((), 30.5, None),
])
def test_far_floor_leaves_every_other_case_to_the_mpc(leads, v_ego, camera_v):
  assert lc.far_lead_floor(leads, -0.9, v_ego, 1.1, camera_v) == pytest.approx(-0.9)


def test_far_floor_only_lets_off_and_never_adds_gas():
  for target in (-3.5, -1.0, -0.2, 0.0, 0.5):
    for d in range(10, 130, 5):
      for v_lead in range(0, 36, 3):
        out = lc.far_lead_floor((lead(d, v_lead),), target, 30., 1.1)
        assert target <= out <= max(target, 0.0)


def test_far_floor_deepens_as_a_closing_lead_gets_nearer():
  out = [lc.far_lead_floor((lead(d, 25.7),), -3.5, 30.5, 1.1) for d in range(110, 34, -4)]
  assert out == sorted(out, reverse=True)


def test_no_gas_when_already_too_close_at_low_speed():
  # route 27 14:19: 6.8 m behind at 16 mph and matched, the plan asked +0.34
  assert lc.near_lead_cap((lead(6.8, 7.1), None), 0.34, 7.15) <= -0.4
  assert lc.near_lead_cap((lead(6.8, 7.1), None), -2.0, 7.15) == -2.0  # never weakens a brake
  assert lc.near_lead_cap((lead(3.0, 2.0), None), 0.34, 7.15) == lc.NEAR_MIN


def test_creeping_close_behind_a_lead_gives_no_gas():
  """Route 37 37:11: 6.8 mph, radar 7.2 m, camera 5.2 m, matched speed, the plan asked +0.37."""
  close = (lead(7.2, 3.0), None)
  assert lc.near_lead_cap(close, 0.37, 3.0) < 0.0
  assert lc.near_lead_cap(close, 0.37, 3.0, 5.2) < lc.near_lead_cap(close, 0.37, 3.0)
  assert lc.near_lead_cap(close, 0.37, 3.0, 9.0) == lc.near_lead_cap(close, 0.37, 3.0)   # the camera never lengthens it
  assert lc.near_lead_cap((lead(30.0, 3.0), None), 0.37, 3.0, 5.2) == 0.37               # another car
  assert lc.near_lead_cap((lead(7.2, 6.0), None), 1.2, 3.0) == 1.2                       # a lead that pulls away
  assert lc.near_lead_cap((lead(11.5, 9.0), None), 0.5, 9.0) == 0.5                      # faster: as before


@pytest.mark.parametrize('leads,v_ego', [
  ((lead(7.0, 4.0),), 1.5),                 # pulling away from a stop
  ((lead(15.0, 7.1),), 7.15),               # normal following gap
  ((lead(6.8, 7.1, radar=False),), 7.15),
  ((lead(18.0, 20.0),), 20.0),              # highway
  ((), 7.0),
])
def test_near_cap_leaves_normal_driving_alone(leads, v_ego):
  assert lc.near_lead_cap(leads, 1.2, v_ego) == 1.2


def settle(trim, seconds, shortfall, v=29.3, target=29.6):
  x, a = v, 0.0
  for _ in range(int(seconds / .05)):
    add = trim.update(target, v, a, allowed=True, cruising=True) if trim else 0.0
    x += .05 / 2.0 * (v - x)
    ask = min(.6, max(-1.2, target + add - x))
    x += .05 * ask
    a += .05 / .4 * (ask - shortfall - a)
    v += .05 * a
  return target - v


def test_cruise_trim_removes_the_lasting_shortfall():
  assert settle(None, 60, .2) > .5
  assert abs(settle(CruiseTrim(.05), 60, .2)) < .05


def test_cruise_trim_is_bounded_and_resets():
  trim = CruiseTrim(.05)
  for _ in range(4000):
    assert 0.0 <= trim.update(30., 28.8, 0., allowed=True, cruising=True) <= MAX_TRIM
  assert trim.trim == MAX_TRIM
  held = trim.trim
  assert trim.update(30., 28.8, 0., allowed=True, cruising=False) < held   # another source is in charge
  assert trim.update(32., 28.8, 0., allowed=True, cruising=True) == 0.0    # a new set speed
  trim.trim = .5
  assert trim.update(32., 28.8, 0., allowed=False, cruising=True) == 0.0   # disengaged, pedal, or a speed limit in charge
  assert trim.update(32., 10.0, 0., allowed=True, cruising=True) == 0.0    # low speed


# --- CameraCheck ---

DT = 0.05
V = 21.5  # 48 mph


def check(radar_v, camera_v, *, d=42.0, a=0.0, camera_a=0.0, moves=False, target=-2.3, model=0.0, prob=0.98, v_ego=V, radar=True, camera_d=None, n=30):
  """1.5 s of agreement, then n frames of the given radar and camera speeds; moves: the radar's distance follows its speed."""
  c, out = lc.CameraCheck(DT), []
  for _ in range(30):
    c.update((lead(d, v_ego), None), 0.0, 0.0, v_ego, (prob, d, v_ego, 0.0))
  cam_d = d
  for i in range(n):
    vr, vc = radar_v(i) if callable(radar_v) else radar_v, camera_v(i) if callable(camera_v) else camera_v
    d += ((vr if moves else vc) - v_ego) * DT
    cam_d += (vc - v_ego) * DT
    out.append(c.update((lead(d, vr, a, radar), None), target, model, v_ego, (prob, camera_d or cam_d, vc, camera_a)))
  return out


def test_radar_misread_of_a_steady_lead_brakes_little():
  out = check(17.0, V)
  assert min(out) == pytest.approx(-lc.CHECK_EXTRA, abs=0.02)


def test_the_models_own_braking_is_kept():
  assert min(check(17.0, V, model=-1.0)) == pytest.approx(-1.0 - lc.CHECK_EXTRA, abs=0.02)


def test_a_lasting_disagreement_gets_the_full_brake():
  out = check(17.0, V, n=80)
  assert out[-1] == -2.3 and min(out[:round(lc.CHECK_S / DT) - 1]) > -0.5


def test_distance_that_shrinks_as_the_radar_speed_says_is_a_real_slowdown():
  out = check(lambda i: V - 0.25 * i, V, a=-5.0, moves=True, n=40)  # the camera misses a hard stop
  assert out[20:] == [-2.3] * 20  # within 1 s


@pytest.mark.parametrize('kw', [
  {'camera_a': -1.0},                 # the camera sees it brake too
  {'prob': 0.8},                      # not sure of the car
  {'d': 18.0},                        # close
  {'radar': False},
  {'v_ego': 7.0, 'camera_v': 7.0, 'radar_v': 3.0},  # low speed
  {'camera_d': 70.0},                 # another car
  {'camera_v': float('nan')},
  {'radar_v': V - 1.0},               # no disagreement
])
def test_every_other_case_keeps_the_brake(kw):
  assert check(**{'radar_v': 17.0, 'camera_v': V, **kw}) == [-2.3] * 30


def test_camera_that_sees_the_lead_slow_gives_the_full_brake():
  out = check(17.0, lambda i: V - 0.2 * i)  # 4 m/s^2, its accel output still at 0
  assert out[7:] == [-2.3] * 23  # within 0.35 s


def test_second_radar_lead_elsewhere_and_reset_keep_the_brake():
  c = lc.CameraCheck(DT)
  for _ in range(30):
    c.update((lead(42.0, V), None), 0.0, 0.0, V, (0.98, 42.0, V, 0.0))
  assert c.update((lead(42.0, 17.0), lead(25.0, 17.0)), -2.3, 0.0, V, (0.98, 42.0, V, 0.0)) == -2.3
  assert c.update((lead(42.0, 17.0), None), -2.3, 0.0, V, (0.98, 42.0, V, 0.0)) > -0.5
  assert c.update((lead(42.0, 17.0), None), -2.3, 0.0, V, (0.98, 42.0, V, 0.0), reset=True) == -2.3
  assert c.update((lead(42.0, 17.0), None), -2.3, 0.0, V, None) == -2.3


def slide(*, camera_follows=0.0, share=1.0, jump=0.0, n=40):
  """Route 3b 20:58: at 60 mph the radar's distance falls 61 -> 45 m in 1.8 s and its speed by 4 m/s, far less than that explains."""
  c, out, v, d, cam_d = lc.CameraCheck(DT), [], 26.8, 61.0, 61.0
  for _ in range(40):
    c.update((lead(d, v), None), 0.0, 0.0, v, (0.98, cam_d, v, 0.0))
  for i in range(n):
    vr = v - min(4.0, 0.4 * i)
    step = 9.0 * DT * share if i < 36 else 0.0
    d -= step + (jump if i == 10 else 0.0)
    cam_d -= step * camera_follows
    out.append(c.update((lead(d, vr, -2.5), None), -1.5, 0.0, v, (0.98, cam_d, v, 0.0)))
  return out


def test_radar_distance_that_slides_away_from_the_camera_brakes_little():
  out = slide()
  assert out[16:] == pytest.approx([-lc.CHECK_EXTRA] * 24, abs=0.02)


@pytest.mark.parametrize('kw', [
  {'camera_follows': 1.0},   # the camera sees it get closer too
  {'camera_follows': 0.6},
  {'jump': 8.0},             # another car
])
def test_a_distance_the_camera_confirms_or_another_car_keeps_the_brake(kw):
  assert slide(**kw)[-15:] == [-1.5] * 15


def test_a_lasting_slide_gets_the_full_brake():
  assert slide(n=110)[-1] == -1.5


def test_camera_check_never_brakes_harder_and_never_adds_gas():
  for target in (-3.5, -1.0, -0.2, 0.0, 0.5):
    for model in (-3.0, 0.0, 1.5):
      for out in (check(vr, V, target=target, model=model, d=d) for vr in (5.0, 15.0, 19.0) for d in (15.0, 40.0, 90.0)):
        assert all(target <= x <= max(target, 0.0) for x in out)


def test_far_lead_let_off_is_eased_and_steady():
  rule = lc.FarLead(0.05)
  out = [rule.update((lead(84.2, 25.7 + (.4 if i % 10 < 5 else -.4), -0.1),), -0.74, 30.5, 1.1) for i in range(200)]
  raw = [lc.far_lead_floor((lead(84.2, 25.7 + (.4 if i % 10 < 5 else -.4), -0.1),), -0.74, 30.5, 1.1) for i in range(200)]
  assert out[0] < -0.7 and out[-1] > -0.6
  assert max(out[100:]) - min(out[100:]) < 0.4 * (max(raw[100:]) - min(raw[100:]))
  assert all(-0.74 <= x <= 0.0 for x in out)


@pytest.mark.parametrize('urgent', [(84.2, 25.7, -1.5), (84.2, 6.0, 0.0), (30.0, 25.0, 0.0)])
def test_far_lead_let_off_ends_at_once_when_it_counts(urgent):
  rule = lc.FarLead(0.05)
  for _ in range(100):
    eased = rule.update((lead(84.2, 25.7, -0.1),), -0.74, 30.5, 1.1)
  assert eased > -0.6
  assert rule.update((lead(*urgent),), -0.74, 30.5, 1.1) == -0.74
  assert rule.update((lead(84.2, 25.7, -0.1),), -0.74, 30.5, 1.1, active=False) == -0.74
