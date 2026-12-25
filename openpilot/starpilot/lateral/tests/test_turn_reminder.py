"""TurnReminder: one more turn pulse when pulling away from a rolling stop."""
import math

import pytest

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.starpilot.lateral.turn_reminder import TurnReminder

NONE, LEFT, RIGHT = log.Desire.none, log.Desire.turnLeft, log.Desire.turnRight


def drive(speeds, *, desire=LEFT, angle=0., seconds=1.):
  """Each speed (m/s) for `seconds`; returns the frames on which the desire was dropped for a new pulse."""
  owner, out = TurnReminder(), []
  for v in speeds:
    out += [owner.update(desire, angle, v) for _ in range(round(seconds / DT_MDL))]
  return [i for i, d in enumerate(out) if d != desire]


@pytest.mark.parametrize('desire', [LEFT, RIGHT])
def test_reminds_once_after_a_rolling_stop(desire):
  drops = drive([6., 4., 2., .5, 1.5, 3., 5., 6., 6., 6.], desire=desire)
  assert drops == [round(4. / DT_MDL)]  # the first frame of speeding up again


@pytest.mark.parametrize('speeds', [[6.] * 20, [4., 3., 2.5, 3., 4., 5.], [6., 4., 1.5] + [1.5] * 20, [.2, .5, 1., 2., 3., 5.]])
def test_no_reminder_without_slowing_to_a_roll_and_pulling_away(speeds):
  assert drive(speeds) == []


@pytest.mark.parametrize('desire,angle', [(LEFT, 90.), (RIGHT, -90.), (LEFT, math.nan)])
def test_never_once_the_turn_has_begun(desire, angle):
  assert drive([6., 4., 2., .5, 1.5, 3., 5.], desire=desire, angle=angle) == []


def test_wheel_the_other_way_is_not_the_turn():
  assert len(drive([6., 4., 2., .5, 1.5, 3., 5.], desire=LEFT, angle=-90.)) == 1


@pytest.mark.parametrize('desire', [NONE, log.Desire.laneChangeLeft, log.Desire.keepRight])
def test_other_desires_pass_through(desire):
  assert drive([6., 4., 2., .5, 1.5, 3., 5.], desire=desire) == []


def test_a_new_desire_starts_over():
  owner = TurnReminder()
  for v in (6., 4., .5):
    for _ in range(20):
      owner.update(LEFT, 0., v)
  assert owner.update(RIGHT, 0., 3.) == RIGHT
  assert [owner.update(RIGHT, 0., 3.) for _ in range(100)] == [RIGHT] * 100
