"""CR-V 5G steady gas map (bosch_steady_gas.py): only that car, blended in above LOW_SPEED, trim limited and only learned from gas."""
import math

import pytest

from opendbc.car.honda import bosch_steady_gas as sg
from opendbc.car.honda.bosch_longitudinal import get_honda_bosch_wind_brake_mps2
from opendbc.car.honda.tests.test_bosch_coast_softstart import frame, make
from opendbc.car.honda.values import CAR

V = 27.0
GAS_MAX = 1600.0


def crv(coast=True):
  c = make(CAR.HONDA_CRV_5G)
  c.set_coast(coast)
  c.pitch = 0.0
  return c


def run(c, request, seconds, v=V, a_ego=None, **kw):
  """a_ego None: a car that does exactly what is asked."""
  cc, cs = frame(**kw)
  cs.out.vEgo = v
  for _ in range(round(seconds * 50)):
    cs.out.aEgo = request if a_ego is None else a_ego
    out = c.update(cc, cs, request)
  return out


def expected(request, v=V):
  return (request + sg.coast_decel(v)) * sg.GAS_PER_ACCEL


@pytest.mark.parametrize("identity", (CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_ACCORD))
def test_other_cars_do_not_get_it(identity):
  assert make(identity).steady_gas is None


@pytest.mark.parametrize("v", (13.0, 20.0, 27.0, 35.0))
@pytest.mark.parametrize("request_accel", (-0.1, 0.0, 0.3, 0.8))
def test_gas_is_the_map(v, request_accel):
  _, gas, force, braking = run(crv(), request_accel, 3.0, v)
  assert gas == pytest.approx(expected(request_accel, v), rel=0.02)
  assert not braking and force > -0.2


def test_learned_factors_do_not_change_the_gas_and_are_not_changed():
  gases = []
  for gas_factor, wind_factor in ((0.6, 1.5), (1.2, 0.7)):
    c = crv()
    c.set_factors(gas_factor, wind_factor)
    gases.append(run(c, 0.2, 20.0, a_ego=0.05)[1])
    assert (c.bosch_gas_factor, c.bosch_wind_factor) == (gas_factor, wind_factor)
  assert gases[0] == gases[1]


def test_hill_adds_gas_up_and_removes_it_down():
  c = crv()
  flat = run(c, 0.1, 3.0)[1]
  c.pitch = 0.02
  assert run(c, 0.1, 3.0)[1] - flat == pytest.approx(9.81 * math.sin(0.02) * sg.GAS_PER_ACCEL, rel=0.03)


@pytest.mark.parametrize("miss", (0.1, -0.1))
def test_trim_corrects_a_steady_miss_slowly_and_within_its_limit(miss):
  c = crv()
  run(c, 0.2, 1.0)
  run(c, 0.2, 2.0, a_ego=0.2 - miss)
  assert 0.0 < c.steady_gas.trim * math.copysign(1.0, miss) < 0.03
  run(c, 0.2, 60.0, a_ego=0.2 - miss)
  assert c.steady_gas.trim == pytest.approx(math.copysign(sg.TRIM_MAX, miss))


def test_trim_does_not_learn_while_braking_coasting_or_with_a_driver_pedal():
  c = crv()
  assert run(c, -1.0, 5.0, a_ego=-0.5)[3]
  assert c.steady_gas.trim == 0.0
  c = crv()
  out = run(c, -0.42, 5.0, a_ego=-0.2)
  assert out[1] == 0.0 and not out[3]
  assert abs(c.steady_gas.trim) < 2e-3
  for pedal in ("gas", "brake"):
    c = crv()
    cc, cs = frame()
    cs.out.vEgo, cs.out.aEgo = V, 1.0
    setattr(cs.out, pedal + "Pressed", True)
    for _ in range(200):
      c.update(cc, cs, 0.0)
    assert c.steady_gas.trim == 0.0


def test_a_change_of_request_is_not_a_miss():
  """The car follows with its normal delay and lag: the trim must stay put."""
  c = crv()
  cc, cs = frame()
  cs.out.vEgo, delayed, a = V, [0.0] * (sg.CAR_DELAY_TICKS + 1), 0.0
  for i in range(3000):
    request = 0.4 * math.sin(i / 50.0) + 0.1
    delayed = delayed[1:] + [request]
    a += sg.DT / (sg.CAR_LAG_S + sg.DT) * (delayed[0] - a)
    cs.out.aEgo = a
    c.update(cc, cs, request)
  assert abs(c.steady_gas.trim) < 0.005


def test_a_light_request_coasts_and_a_real_one_brakes():
  c = crv()
  assert not run(c, -0.15, 3.0)[3]
  _, gas, force, braking = run(c, -0.40, 3.0)
  assert not braking and gas == 0.0 and force <= -0.2  # gas off, the car rolls down on its own
  _, gas, _, braking = run(c, -0.8, 0.1)
  assert braking
  assert not run(c, 0.1, 2.0)[3]  # and it lets go again


def test_without_the_coast_setting_the_brake_comes_on_as_the_gas_ends():
  c = crv(coast=False)
  assert not run(c, -0.35, 3.0)[3]
  assert run(c, -0.45, 1.0)[3]


def test_hard_brake_request_is_sent_in_full_and_at_once():
  c = crv()
  run(c, 0.3, 3.0)
  accel, _, _, braking = run(c, -3.5, 0.02)
  assert braking and accel == pytest.approx(-3.5)


@pytest.mark.parametrize("v", (0.5, 2.0, 5.0))
def test_low_speed_is_the_old_lookup_with_a_fixed_factor(v):
  c = crv()
  c.set_factors(0.4, 1.5)  # whatever was saved
  c.launch_window = None
  _, gas, _, braking = run(c, 0.5, 30.0, v, a_ego=0.1)
  wind = get_honda_bosch_wind_brake_mps2(v)
  assert gas == pytest.approx((0.5 + wind + 0.2) * sg.LOW_GAS_FACTOR * GAS_MAX / 2.2, rel=1e-3)
  assert not braking and c.steady_gas.trim == 0.0 and c.gas_alpha == 0.0
  assert (c.bosch_gas_factor, c.bosch_wind_factor) == (0.4, 1.5)


def test_a_launch_uses_the_launch_gain():
  c = crv()
  cc, cs = frame(v=0.0, state="stopping")
  c.update(cc, cs, -0.5)
  assert c.launch_open
  c.launch_learner.gain = 1.3
  assert run(c, 0.8, 0.8, v=0.2, a_ego=0.0)[1] == pytest.approx(1.0 * 1.3 * GAS_MAX / 2.2, rel=1e-2)


def test_no_gas_step_while_speeding_up_through_the_blend():
  c = crv()
  cc, cs = frame()
  last = None
  for i in range(1000):
    cs.out.vEgo, cs.out.aEgo = 3.0 + i * 0.01, 0.4
    gas = c.update(cc, cs, 0.4)[1]
    if i > 60:
      assert abs(gas - last) < 5.0
    last = gas


def test_gas_stays_inside_the_table():
  c = crv()
  c.pitch = 0.2
  assert run(c, 2.0, 5.0)[1] == GAS_MAX
  assert c.steady_gas.gas(-5.0, V, GAS_MAX) == 0.0


def test_bad_numbers_do_not_reach_the_trim():
  s = sg.SteadyGas()
  for _ in range(20):
    s.update(0.2, 0.1, True, True)
  before = s.trim
  s.update(math.nan, 0.1, True, True)
  s.update(0.2, math.inf, True, True)
  assert s.trim == before
