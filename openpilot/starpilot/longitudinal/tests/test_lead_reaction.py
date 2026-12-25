"""Gas cap behind a lead (lead_reaction.py): eases the gas in time, never brakes, never changes a braking request."""
from types import SimpleNamespace

import pytest

from openpilot.starpilot.longitudinal.lead_reaction import GAS_FLOOR, gas_cap

T_FOLLOW = 1.25
V = 20.0
ON_TIME = T_FOLLOW * V + 6.0  # m, the following distance at V


def lead(d, v, present=True):
  return SimpleNamespace(present=present, dRel=d, vLead=v)


NONE = lead(0.0, 0.0, present=False)


def cap(target, leads, v_ego=V, signal=False):
  return gas_cap(leads, target, v_ego, T_FOLLOW, signal)


def test_no_gas_at_the_leads_speed_and_distance():
  assert cap(0.6, (lead(ON_TIME, V), NONE)) == pytest.approx(0.0)


def test_faster_than_the_lead_only_coasts():
  assert cap(0.6, (lead(ON_TIME, V - 3.0), NONE)) == pytest.approx(GAS_FLOOR)


def test_lead_pulling_away_or_far_keeps_gas():
  assert cap(0.6, (lead(ON_TIME, V + 5.0), NONE)) == pytest.approx(0.6)
  assert cap(0.6, (lead(ON_TIME + 60.0, V), NONE)) == pytest.approx(0.6)


@pytest.mark.parametrize("target", [-3.5, -1.0, -0.3, GAS_FLOOR])
@pytest.mark.parametrize("v_lead", [0.0, 15.0, 30.0])
def test_braking_requests_are_untouched(target, v_lead):
  assert cap(target, (lead(15.0, v_lead), NONE)) == target


def test_never_raises_the_target():
  for d in (5.0, 30.0, 90.0):
    for v_lead in (0.0, 10.0, 20.0, 35.0):
      for target in (-1.0, 0.0, 0.3, 1.5):
        assert cap(target, (lead(d, v_lead), NONE)) <= target


def test_most_limiting_lead_wins():
  assert cap(0.6, (lead(ON_TIME, V + 5.0), lead(ON_TIME, V))) == pytest.approx(0.0)


def test_off_without_a_lead_in_stop_and_go_and_while_signaling():
  slow = (lead(ON_TIME, V - 3.0), NONE)
  assert cap(0.6, (NONE, NONE)) == 0.6
  assert cap(0.6, slow, signal=True) == 0.6
  assert gas_cap((lead(10.0, 5.0), NONE), 0.6, 8.0, T_FOLLOW) == 0.6


def test_fades_in_with_speed():
  got = [gas_cap((lead(5.0, v), NONE), 0.6, v, T_FOLLOW) for v in (8.0, 9.0, 10.0, 11.0, 12.0)]
  assert got == sorted(got, reverse=True) and got[0] == 0.6 and got[-1] <= 0.0


def test_bad_readings_are_ignored():
  assert cap(0.6, (lead(float("nan"), V), lead(30.0, float("inf")))) == 0.6
