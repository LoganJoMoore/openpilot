"""Vehicle-section toggle for Clear Dashboard Faults (HondaClearDashFaults): Night Star row, Galaxy description, controller attach."""

import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace

from openpilot.common.params import Params
from openpilot.starpilot.ui.feature_settings_owner import FeatureSettingsOwner
from openpilot.starpilot.ui.feature_settings_state import row_change

KEY = "HondaClearDashFaults"


def honda_params(identity, alpha_long):
  from opendbc.car import gen_empty_fingerprint
  from opendbc.car.honda.interface import CarInterface
  return CarInterface.get_params(identity, gen_empty_fingerprint(), [], alpha_long, False, False)


class ReadOnlyParams:
  """Saved values for configure_controller without a write queue: everything reads as its default, writes are dropped."""
  def get(self, key, block=False, return_default=False):
    return None

  def get_bool(self, key, block=False):
    return False

  def put(self, *args, **kwargs):
    pass

  put_nonblocking = put_bool = put_bool_nonblocking = remove = put


class HondaClearDashFaultsTests(unittest.TestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp.cleanup)
    self.params = Params(self.temp.name)
    self.fingerprint = "HONDA CLARITY"
    self.owner = FeatureSettingsOwner(self.params, lambda group: True, vehicle_fingerprint=lambda: self.fingerprint)

  def _use(self, cp):
    self.fingerprint = cp.carFingerprint
    self.owner.vehicle_params = lambda: cp

  def _keys(self):
    return [row.key for row in self.owner.snapshot('vehicle', parked=True, system_long=True, lateral_context=True, metric=False).rows]

  def _row(self):
    rows = self.owner.snapshot('vehicle', parked=True, system_long=True, lateral_context=True, metric=False).rows
    return next(row for row in rows if row.key == KEY)

  def test_clarity_with_longitudinal_shows_the_toggle_off(self):
    from opendbc.car.honda.values import CAR
    cp = honda_params(CAR.HONDA_CLARITY, True)
    self.assertTrue(cp.openpilotLongitudinalControl)
    self._use(cp)
    row = self._row()
    self.assertEqual(row.value, "Off")
    self.assertTrue(row.available)

  def test_other_nidec_with_longitudinal_shows_the_toggle(self):
    from opendbc.car.honda.values import CAR
    self._use(honda_params(CAR.HONDA_PILOT, True))
    self.assertIn(KEY, self._keys())

  def test_stock_longitudinal_hides_the_toggle(self):
    from opendbc.car.honda.values import CAR
    cp = honda_params(CAR.HONDA_CLARITY, True)
    cp.openpilotLongitudinalControl = False
    self._use(cp)
    self.assertNotIn(KEY, self._keys())

  def test_bosch_hides_the_toggle(self):
    from opendbc.car.honda.values import CAR
    for identity in (CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_ACCORD):
      self._use(honda_params(identity, True))
      self.assertNotIn(KEY, self._keys(), identity)

  def test_without_car_params_hides_the_toggle(self):
    self.owner.vehicle_params = lambda: None
    self.assertNotIn(KEY, self._keys())

  def test_toggle_defaults_off_and_applies_the_saved_preference(self):
    from opendbc.car.honda.values import CAR
    self.assertIs(self.params.get_default_value(KEY), False)
    self._use(honda_params(CAR.HONDA_CLARITY, True))
    request = row_change(self._row())
    assert request is not None
    self.assertFalse(self.owner.apply(request), "needs the confirmation")
    self.assertTrue(self.owner.apply(replace(request, confirmation=True)))
    self.assertTrue(self.params.get_bool(KEY))
    self.assertEqual(self._row().value, "On")

  def test_change_is_refused_when_the_car_changed(self):
    from opendbc.car.honda.values import CAR
    self._use(honda_params(CAR.HONDA_CLARITY, True))
    request = row_change(self._row())
    assert request is not None
    request = replace(request, confirmation=True)
    self._use(honda_params(CAR.HONDA_CIVIC_BOSCH, True))
    self.assertFalse(self.owner.apply(request))
    self.assertFalse(self.params.get_bool(KEY))

  def test_confirmation_question_and_galaxy_description(self):
    from openpilot.starpilot.galaxy.setting_descriptions import DESCRIPTIONS
    from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question
    self.assertIn(KEY, VEHICLE_BOOL_KEYS)
    self.assertIn("does not repair", confirmation_question(SimpleNamespace(key=KEY, value="On")))
    self.assertIn("not repaired", DESCRIPTIONS[KEY])

  def test_controller_gets_the_setting_only_on_nidec_with_longitudinal(self):
    from opendbc.car.honda.interface import CarInterface
    from opendbc.car.honda.values import CAR
    from openpilot.starpilot.controller_extensions import configure_controller
    for identity, long, attached in ((CAR.HONDA_CLARITY, True, True), (CAR.HONDA_CLARITY, False, False),
                                     (CAR.HONDA_CIVIC_BOSCH, True, False)):
      cp = honda_params(identity, True)
      self.assertTrue(cp.openpilotLongitudinalControl)
      cp.openpilotLongitudinalControl = long   # stock longitudinal: the radar's own ACC_HUD reaches the cluster
      ci = CarInterface(cp)
      configure_controller(ci, ReadOnlyParams())   # the other Honda settings sources write learner params asynchronously
      self.assertEqual(ci.CC.dash_fault_settings is not None, attached, (identity, long))

  def test_controller_setting_refreshes_once_a_second(self):
    from openpilot.starpilot.car.honda.clear_dash_faults import ClearDashFaultsPreference
    now = [0]
    setting = ClearDashFaultsPreference(self.params, clock=lambda: now[0])
    self.assertFalse(setting.current())
    self.params.put_bool(KEY, True, block=True)
    now[0] = 500_000_000
    self.assertFalse(setting.current())
    now[0] = 1_000_000_000
    self.assertTrue(setting.current())


if __name__ == "__main__":
  unittest.main()
