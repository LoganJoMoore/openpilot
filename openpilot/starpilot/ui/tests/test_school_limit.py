"""SCH under a limit that comes from a school sign."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from openpilot.cereal import custom
from openpilot.starpilot.ui.onroad_state import ObservationKind, OnroadState, SpeedLimitObservation
from openpilot.starpilot.ui.speed_limit_pulse import SIGN_SERVICE, school_limit
from openpilot.starpilot.ui.speed_limit_widget import under_number

MPH = .44704


def message(status='valid', school=True, speed=25 * MPH):
  event = custom.StarPilotModelDataV2.VisionObservation.new_message(status=status, speedMps=speed, observedMonoTime=5, schoolZone=school)

  class Messages(dict):
    seen = {SIGN_SERVICE: True}
    recv_frame = {SIGN_SERVICE: 10}
  return Messages({SIGN_SERVICE: SimpleNamespace(vision=event)})


def test_only_a_known_school_limit_of_this_drive_counts():
  assert school_limit(message(), 1) == pytest.approx(25 * MPH)
  assert school_limit(message(school=False), 1) == 0.
  assert school_limit(message(status='unknown'), 1) == 0.
  assert school_limit(message(), 10) == 0.


@pytest.mark.parametrize('school,shown,offset,expected', [
  (25, 25, None, 'SCH'), (25, 25, '+5', 'SCH +5'), (0, 25, None, None), (0, 25, '+5', '+5'), (25, 40, '+5', '+5')])
def test_sch_only_while_that_limit_is_on_the_screen(school, shown, offset, expected):
  observation = SpeedLimitObservation(ObservationKind.VALID, 'vision', shown * MPH)
  state = replace(OnroadState(True, False, 10., 80., observation, drive_frame=1), school_limit_mps=school * MPH)
  assert under_number(state, offset) == expected
