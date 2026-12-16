"""Static: the shared longitudinal-state and MAX-box functions (no raylib needed)."""
from types import SimpleNamespace

import pytest

from openpilot.starpilot.ui.long_state import (ICBM_SET_SPEED_SCALE, LONG_LABELS, SET_SPEED_PERSISTENCE, icbm_on,
                                               long_state, max_box_mode, set_speed_scale)


def cp(olc):
  return SimpleNamespace(openpilotLongitudinalControl=olc)


@pytest.mark.parametrize('olc, engaged, icbm, want', [
  (True, True, False, 'alpha'), (True, True, True, 'alpha'),
  (False, True, True, 'icbm'), (False, True, False, 'stock'),
  (True, False, False, None), (False, False, True, None),
])
def test_long_state_truth_table(olc, engaged, icbm, want):
  assert long_state(cp(olc), engaged, icbm) == want
  assert long_state(cp(olc), SimpleNamespace(enabled=engaged), icbm) == want  # selfdriveState form


def test_labels_and_unreadable_cp():
  assert LONG_LABELS == {'alpha': 'Alpha Long', 'icbm': 'Stock Long + ICBM', 'stock': 'Stock Long'}
  assert long_state(object(), True, False) is None


class Params:
  def __init__(self, value=None, raises=False):
    self.value, self.raises = value, raises

  def get_bool(self, key):
    if self.raises:
      raise KeyError(key)  # stands in for UnknownKeyName
    return self.value


def honda_cp(**over):
  from opendbc.car.honda.values import HondaFlags
  base = {'brand': 'honda', 'flags': int(HondaFlags.BOSCH), 'pcmCruise': True, 'openpilotLongitudinalControl': False}
  return SimpleNamespace(**{**base, **over})


def test_icbm_on_needs_the_toggle_and_an_eligible_car_and_unknown_key_reads_off():
  assert icbm_on(honda_cp(), Params(True)) is True
  assert icbm_on(honda_cp(), Params(False)) is False
  assert icbm_on(honda_cp(), Params(raises=True)) is False          # UnknownKeyName -> off
  assert icbm_on(honda_cp(openpilotLongitudinalControl=True), Params(True)) is False
  assert icbm_on(honda_cp(brand='toyota'), Params(True)) is False


def test_set_speed_scale_and_max_box_modes():
  assert (ICBM_SET_SPEED_SCALE, SET_SPEED_PERSISTENCE) == (0.55, 2.5)
  assert set_speed_scale(True, False) == 0.55 and set_speed_scale(True, True) == 1.0 and set_speed_scale(False, False) == 1.0
  # (holds, engaged, sign, recently_changed) -> mode
  assert max_box_mode(True, True, False, False) == 'box'       # persistent, 55% size
  assert max_box_mode(True, True, False, True) == 'box'        # stock-size pop-up after a change
  assert max_box_mode(True, True, True, False) == 'folded'     # into the speed-limit card
  assert max_box_mode(True, True, True, True) == 'box'         # pop-up wins over the fold
  assert max_box_mode(False, True, False, False) == 'hidden'   # not ICBM: unchanged stock behavior
  assert max_box_mode(False, True, True, True) == 'box'
  assert max_box_mode(True, False, False, True) == 'hidden'    # disengaged
