from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest

from openpilot.starpilot.ui import sign_check as ui
from openpilot.starpilot.ui.raylib import rl

SCREEN = rl.Rectangle(0, 0, 536, 240)


def drawn(phase, left_s, *, onroad, started=True, alert='none'):
  fonts = Mock()
  fonts.measure.return_value = NS(width=80)
  state = NS(started=started, sm={'selfdriveState': NS(alertSize=alert)})
  with patch.object(ui, 'ui_state', state), patch.object(ui.rl, 'draw_rectangle_rec'), \
       patch.object(ui.sign_check, 'heard', return_value=(phase, left_s)):
    ui.SignCheckBanner(fonts).render(SCREEN, onroad=onroad)
  return [call.args[0] for call in fonts.draw.call_args_list]


def test_counts_down_in_park():
  assert drawn('testing', 64.2, onroad=True) == ['Stay in Park', 'Sign check running', '1:05']
  assert drawn('waiting', 0, onroad=True)[0] == 'Stay in Park'
  assert drawn('passed', 0, onroad=True)[1] == 'OK to drive'


def test_alerts_come_first():
  assert drawn('testing', 64.2, onroad=True, alert='mid') == []


def test_home_says_when_to_leave_the_car_off():
  assert '9 min' in drawn('building', 8.5 * 60, onroad=False, started=False)[0]
  assert 'almost done' in drawn('building', 0, onroad=False, started=False)[0]
  assert 'Park' in drawn('needed', 0, onroad=False, started=False)[0]


@pytest.mark.parametrize('phase', ('', 'building', 'needed'))
def test_nothing_of_it_while_driving(phase):
  assert drawn(phase, 60, onroad=True) == []
  assert drawn(phase, 60, onroad=False, started=True) == []
