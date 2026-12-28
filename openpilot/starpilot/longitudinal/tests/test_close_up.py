"""CloseUp (lead_reaction.py): the driving model's target is lifted behind a steady lead with spare gap, and only then."""
import math
from types import SimpleNamespace as NS

import pytest

from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.starpilot.longitudinal.lead_reaction import UP_MAX, UP_RATE, CloseUp

V = 28.0
TF = 0.75 - 6.0 / V  # 0.75 s of real gap
D = 1.5 * V
T = [i * 0.3 for i in range(33)]


def lead(d=D, v=V, a=0.0, present=True, radar=True):
  return NS(present=present, radar=radar, dRel=d, vLead=v, aLeadK=a)


def model(d=D, a=0.0, prob=0.99, slows=0.0, v=V):
  return NS(leadsV3=[NS(prob=prob, x=[d + RADAR_TO_CAMERA], a=[a])], velocity=NS(x=[v + slows * t / 4.0 for t in T], t=T))


def run(target=0.0, lead_accel=0.4, model_accel=None, ld=None, md=None, v=V, tf=TF, lat=0.1, allowed=True, seconds=4.0, rule=None):
  rule = rule or CloseUp()
  for _ in range(round(seconds / rule.dt)):
    out = rule.update(target, lead_accel, target if model_accel is None else model_accel, ld or lead(), md or model(), v, tf, lat, allowed=allowed)
  return out


def test_closes_up_behind_a_steady_lead():
  assert run() == pytest.approx(0.4)
  assert run(-0.05) == pytest.approx(0.4)


def test_never_above_the_lead_plan_or_the_limit_and_never_lower():
  assert run(lead_accel=2.0) == pytest.approx(UP_MAX)
  assert run(0.3, lead_accel=0.1) == 0.3
  assert run(1.2, lead_accel=2.0) == 1.2


@pytest.mark.parametrize("wish", [-0.25, -0.5, -3.0])
def test_the_model_brakes_at_once(wish):
  rule = CloseUp()
  assert run(rule=rule) == pytest.approx(0.4)
  assert run(wish, seconds=rule.dt, rule=rule) == wish


@pytest.mark.parametrize("change", [
  {"ld": lead(present=False)}, {"ld": lead(radar=False)}, {"ld": lead(a=-0.6)}, {"ld": lead(v=V - 2.5)}, {"ld": lead(d=0.7 * V), "md": model(d=0.7 * V)},
  {"ld": lead(d=3.6 * V), "md": model(d=3.6 * V)}, {"md": model(a=-0.6)}, {"md": model(prob=0.8)}, {"md": model(d=D - 12.0)}, {"md": model(slows=-2.5)},
  {"md": NS(leadsV3=[], velocity=NS(x=[], t=[]))}, {"md": NS(leadsV3=model().leadsV3, velocity=NS(x=[V], t=[]))},
  {"v": 20.0}, {"lat": 2.1}, {"lat": math.inf}, {"lat": math.nan}, {"ld": lead(d=math.nan)}, {"ld": lead(a=math.nan)}, {"allowed": False},
])
def test_off_in_every_other_case(change):
  assert run(**change) == 0.0


def test_comes_in_slowly_and_starts_over_when_not_allowed():
  rule = CloseUp()
  assert run(seconds=1.0, rule=rule) == pytest.approx(0.4 * UP_RATE[0])
  run(allowed=False, seconds=rule.dt, rule=rule)
  assert rule.weight == 0.0
