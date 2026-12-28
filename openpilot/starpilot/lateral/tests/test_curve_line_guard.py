import math
from types import SimpleNamespace as N

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.starpilot.lateral.curve_line_guard import MAX_ACCEL, MAX_JERK, MAX_RETURN_ACCEL, CurveLineGuard

X = np.array([192 * (i / 32) ** 2 for i in range(33)])
V = 20.0


def model(curvature=2.5 / V ** 2, inner=0.5, width=3.6, side=1, path=None, prob=(0.9, 0.9), std=(0.1, 0.1),
          state=log.LaneChangeState.off):
  """A lane bending with this curvature, the inside line this far from the camera and the model path parallel to it."""
  bend = curvature * X ** 2 / 2
  lines = {inner_i: N(x=X, y=side * (inner + bend)) for inner_i in (2 if side > 0 else 1,)}
  lines[1 if side > 0 else 2] = N(x=X, y=side * (inner - width + bend))
  p, s = [0.0, 0.0, 0.0, 0.0], [1.0] * 4
  for i, near in ((2 if side > 0 else 1, 0), (1 if side > 0 else 2, 1)):
    p[i], s[i] = prob[near], std[near]
  y = side * (curvature if path is None else path) * X ** 2 / 2
  return N(laneLines=[lines[1], lines[1], lines[2], lines[2]], laneLineProbs=p, laneLineStds=s, position=N(x=X, y=y),
           meta=N(laneChangeState=state))


def run(guard, m, curvature, frames=40, v=V, start=0, **kw):
  out = []
  for i in range(start, start + frames):
    for _ in range(5):
      out.append(guard.update(m, i, curvature, v, 0.01, active=kw.get('active', True), paused=kw.get('paused', False),
                              centering=kw.get('centering', 0.0)))
  return out


@pytest.mark.parametrize('side', (1, -1))
def test_a_path_on_the_inside_line_turns_in_less(side):
  k = side * 2.5 / V ** 2
  out = run(CurveLineGuard(), model(side=side), k)
  added = [(c - k) * side * V ** 2 for c in out]
  assert -MAX_ACCEL <= added[-1] < -0.5
  assert max(abs(np.diff([0.0, *added]))) <= MAX_JERK * 0.01 + 1e-9
  assert all(c * side >= 0.0 for c in out)


@pytest.mark.parametrize('m, k', [
  (model(inner=1.8), 2.5 / V ** 2),                                    # in the middle
  (model(curvature=0.0, inner=0.5), 2.0 / V ** 2),                     # swerve on a straight road
  (model(prob=(0.3, 0.9)), 2.5 / V ** 2),                              # no clear inside line
  (model(std=(0.5, 0.1)), 2.5 / V ** 2),
  (model(state=log.LaneChangeState.laneChangeStarting), 2.5 / V ** 2),
  (model(inner=-0.9), 2.5 / V ** 2),                                   # already in the next lane
  (model(curvature=0.3 / V ** 2), 0.3 / V ** 2),                       # nearly straight
])
def test_leaves_the_model_alone(m, k):
  assert run(CurveLineGuard(), m, k) == [k] * 200


def test_low_speed_is_left_alone():
  assert run(CurveLineGuard(), model(curvature=0.05), 0.05, v=8.0) == [0.05] * 200


def test_asks_for_less_room_when_the_outside_line_is_not_clear():
  k = 2.5 / V ** 2
  both, one = (run(CurveLineGuard(), model(inner=0.9, prob=p), k)[-1] for p in ((0.9, 0.9), (0.9, 0.1)))
  assert both < one < k


def test_never_wants_more_than_the_middle_of_a_narrow_lane():
  k = 2.5 / V ** 2
  assert run(CurveLineGuard(), model(inner=1.35, width=2.7), k)[-1] == k


@pytest.mark.parametrize('lost', (False, True))
def test_fades_out_when_the_driver_steers_or_the_lines_are_lost(lost):
  guard, k = CurveLineGuard(), 2.5 / V ** 2
  before = run(guard, model(), k)[-1]
  out = run(guard, model(prob=(0.0, 0.0)) if lost else model(), k, frames=160 if lost else 40, start=40, paused=not lost)
  assert max(abs(np.diff([before, *out]))) * V ** 2 <= MAX_JERK * 0.01 + 1e-9
  assert out[-1] == pytest.approx(k, abs=1e-5)


@pytest.mark.parametrize('flicker', ({'std': (0.4, 0.1)}, {'prob': (0.35, 0.9)}))
def test_a_flickering_line_does_not_shake_the_wheel(flicker):
  """Route 3a 12:41: the inside line jumped around the limit, the push went on and off by up to 1 m/s^2 each time."""
  guard, k, out = CurveLineGuard(), 2.5 / V ** 2, []
  for i in range(0, 200, 8):
    out += run(guard, model(), k, frames=4, start=i) + run(guard, model(**flicker), k, frames=4, start=i + 4)
  added = [(c - k) * V ** 2 for c in out[500:]]
  assert max(added) < -0.2
  assert max(added) - min(added) < 0.25


def test_a_line_that_shows_up_is_not_trusted_at_once():
  guard, k = CurveLineGuard(), 2.5 / V ** 2
  run(guard, model(prob=(0.1, 0.9)), k)
  added = [(k - c) * V ** 2 for c in run(guard, model(inner=0.0), k, start=40)]
  assert added[49] < 0.4 < 0.8 < added[-1]


def test_the_push_is_let_go_slowly_while_the_line_is_clear():
  guard, k = CurveLineGuard(), 2.5 / V ** 2
  before = run(guard, model(inner=1.0), k)[-1] - k
  assert before < 0.0
  assert (run(guard, model(inner=1.4), k, frames=10, start=40)[-1] - k) / before > 0.6


def test_disengaging_resets():
  guard, k = CurveLineGuard(), 2.5 / V ** 2
  run(guard, model(), k)
  assert guard.update(model(), 99, k, V, 0.01, active=False) == k
  assert guard.accel == 0.0


def test_steers_back_in_near_the_outside_line_but_only_after_a_push():
  k = 0.2 / V ** 2
  wide = model(curvature=k, inner=3.0)     # 0.6 m from the outside line
  assert run(CurveLineGuard(), wide, k) == [k] * 200
  guard = CurveLineGuard()
  run(guard, model(), 2.5 / V ** 2)
  run(guard, model(inner=1.8), 2.5 / V ** 2, start=40, frames=20)
  out = run(guard, wide, k, start=60)
  assert 0.1 < (out[-1] - k) * V ** 2 <= MAX_RETURN_ACCEL
  assert run(guard, wide, k, start=100, frames=400)[-1] == pytest.approx(k, abs=1e-6)


def test_never_steers_past_straight():
  guard = CurveLineGuard()
  run(guard, model(inner=0.0), 2.5 / V ** 2, frames=80)
  assert guard.accel < -1.0
  assert guard.update(model(inner=0.0), 80, 0.5 / V ** 2, V, 0.01, active=True) == 0.0


def test_does_not_add_up_with_lane_centering():
  k = 2.5 / V ** 2
  alone = run(CurveLineGuard(), model(inner=1.0), k, frames=120)[-1]
  shared = run(CurveLineGuard(), model(inner=1.0), k, frames=120, centering=-0.1 / V ** 2)[-1]
  assert shared - alone == pytest.approx(0.1 / V ** 2, abs=1e-6)


def test_another_line_or_broken_values_do_nothing_sudden():
  guard, k = CurveLineGuard(), 2.5 / V ** 2
  run(guard, model(inner=1.8), k)
  assert guard.update(model(inner=0.5), 40, k, V, 0.01, active=True) == k   # jumped 1.3 m: another line
  broken = model()
  broken.laneLines[2].y = np.full(33, math.nan)
  assert all(math.isfinite(c) for c in run(guard, broken, k, start=41))
