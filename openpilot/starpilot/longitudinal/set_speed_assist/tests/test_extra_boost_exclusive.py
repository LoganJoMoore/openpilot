"""Set Speed Assist and Add Extra Boost (ConvergeToSetSpeed) never run together: each reads as off while the other is on."""
import pytest

from openpilot.starpilot.longitudinal import encouragement
from openpilot.starpilot.longitudinal.set_speed_assist import controller as c
from openpilot.starpilot.longitudinal.set_speed_assist.tests.helpers import FakeParams


class FileParams:
  """Params backed by files, for read_saved (NudgePreferences reads the saved bytes)."""
  def __init__(self, root, **values):
    self.root = root
    for key, value in values.items():
      (root / key).write_bytes(b"1" if value else b"0")

  def get_param_path(self, key):
    return str(self.root / key)

  def get_default_value(self, key):
    return b"100"


@pytest.mark.parametrize("assist, boost", [(False, False), (True, False), (False, True), (True, True)])
def test_set_speed_assist_is_off_while_extra_boost_is_on(assist, boost):
  ctl = c.SetSpeedAssistController(params=FakeParams(SetSpeedAssist=assist, ConvergeToSetSpeed=boost))
  assert ctl._read_enabled() is (assist and not boost)


@pytest.mark.parametrize("assist, boost", [(False, False), (True, False), (False, True), (True, True)])
def test_extra_boost_is_off_while_set_speed_assist_is_on(tmp_path, assist, boost):
  nudge = encouragement.NudgePreferences(FileParams(tmp_path, SetSpeedAssist=assist, ConvergeToSetSpeed=boost))
  nudge.sample(1)
  assert nudge.enabled is (boost and not assist)


def test_the_two_keys_name_each_other():
  assert c.EXTRA_BOOST_PARAM == encouragement.KEY
  assert encouragement.SET_SPEED_ASSIST_KEY == c.PARAM
