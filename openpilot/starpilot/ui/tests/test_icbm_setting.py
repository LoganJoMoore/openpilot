"""Static: the ICBM settings row shows only for an eligible Honda Bosch and never raises on an unknown key."""
from types import SimpleNamespace

from openpilot.starpilot.ui.feature_settings_owner import FeatureSettingsOwner


class Params:
  def __init__(self, path=None):
    self.path = path

  def get_param_path(self, key):
    if self.path is None:
      raise KeyError(key)  # stands in for UnknownKeyName
    return self.path


def owner(cp, params, authority=lambda group: True):
  return FeatureSettingsOwner(params, authority, vehicle_fingerprint=lambda: cp.carFingerprint, vehicle_params=lambda: cp)


def honda(**over):
  from opendbc.car.honda.values import HondaFlags
  base = {'brand': 'honda', 'flags': int(HondaFlags.BOSCH), 'pcmCruise': True, 'openpilotLongitudinalControl': False, 'carFingerprint': 'CIVIC_BOSCH'}
  return SimpleNamespace(**{**base, **over})


def test_row_only_for_honda_bosch_radar_on_stock_acc():
  assert owner(honda(), Params())._icbm_capability() == ('CIVIC_BOSCH', int(honda().flags))
  assert owner(honda(openpilotLongitudinalControl=True), Params())._icbm_capability() is None
  assert owner(honda(brand='toyota'), Params())._icbm_capability() is None


def test_unknown_key_shows_the_row_disabled_instead_of_raising():
  row = owner(honda(), Params())._icbm_row(('x', 1))
  assert row.key == 'ICBM' and row.available is False and 'not supported' in row.reason


def test_readable_key_can_be_changed_while_driving(tmp_path):
  row = owner(honda(), Params(str(tmp_path / 'ICBM')))._icbm_row(('x', 1))
  assert row.key == 'ICBM' and row.value == 'Off'


def test_alpha_long_on_hides_the_row():
  assert owner(honda(openpilotLongitudinalControl=True), Params())._icbm_capability() is None


def test_apply_while_driving_is_authorized_but_needs_the_capability_match(tmp_path):
  from types import SimpleNamespace as NS
  o = owner(honda(), Params(str(tmp_path / 'ICBM')), lambda g: g == 'preferences')  # not parked: no parked_preferences authority
  cap = o._icbm_capability()
  def req(c):
    return NS(confirmation=True, value='On', dependencies=(), vehicle_fingerprint='CIVIC_BOSCH', capability=c, expected=None)
  assert o._apply_icbm(req(('wrong', 1))) is False
  assert o._apply_icbm(req(None)) is False
  assert o._apply_icbm(req(cap)) is True


def test_eligible_car_can_reach_the_vehicle_settings_page(tmp_path):
  # The ICBM row lives on Vehicle Settings, so an ICBM-only car (no BSM, no other vehicle feature) still needs the entry.
  state = owner(honda(), Params(str(tmp_path / 'missing'))).snapshot('hub', parked=True, system_long=False, lateral_context=False, metric=False)
  assert any(row.label == 'Vehicle Settings' for row in state.rows)


def test_row_is_enabled_with_the_real_galaxy_authority(tmp_path):
  # The galaxy "vehicle" group means Toyota Auto Hold; gating ICBM on it grayed the row out on every Honda.
  from openpilot.starpilot.galaxy.settings import AuthorityContext, _qualified
  cp = honda()
  o = owner(cp, Params(str(tmp_path / 'ICBM')), lambda g: _qualified(AuthorityContext(False, cp, None), g))
  row = o._icbm_row(o._icbm_capability())
  assert row.available is True and row.value == 'Off'
