from pathlib import Path
import tempfile

from openpilot.common.params import Params, ParamKeyType
from openpilot.starpilot.ui.feature_settings_owner import FeatureSettingsOwner
from openpilot.starpilot.ui.feature_settings_state import FeatureSettingsRequest, row_change
from openpilot.starpilot.galaxy.settings import PAGES


def test_nudge_is_default_on_persistent_and_editable_without_a_vehicle():
  with tempfile.TemporaryDirectory() as directory:
    params = Params(directory)
    assert params.get_type('ConvergeToSetSpeed') == ParamKeyType.BOOL
    assert params.get_default_value('ConvergeToSetSpeed') is True
    params.put_bool('ExperimentalSpeedNudge', True, block=True)
    owner = FeatureSettingsOwner(params, lambda group: group == 'preferences', vehicle_fingerprint=lambda: None)
    state = owner.snapshot('profiles', parked=False, system_long=False, lateral_context=False, metric=False)
    row = next(row for row in state.rows if row.key == 'ConvergeToSetSpeed')
    assert row.label == 'Add Extra Boost'
    assert row.value == row.default_value == 'On'
    assert row.available and row.vehicle_fingerprint is None and state.row_level(row) == 'simple'
    assert owner.apply(FeatureSettingsRequest(row.key, row.source, 'Off'))
    assert Params(directory).get('ConvergeToSetSpeed') is False
    assert Path(params.get_param_path(row.key)).read_bytes() == b'0'
    assert not owner.apply(FeatureSettingsRequest(row.key, row.source, 'On'))
    assert owner.apply(FeatureSettingsRequest(row.key, b'0', 'On'))
    assert Path(params.get_param_path(row.key)).read_bytes() == b'1'


def test_engage_at_set_speed_is_default_off_and_gates_the_slider():
  with tempfile.TemporaryDirectory() as directory:
    params = Params(directory)
    assert params.get_type('ExperimentalEngageAtSetSpeed') == ParamKeyType.BOOL
    assert params.get_default_value('ExperimentalEngageAtSetSpeed') is False
    owner = FeatureSettingsOwner(params, lambda group: group == 'preferences', vehicle_fingerprint=lambda: None)

    def rows():
      state = owner.snapshot('profiles', parked=False, system_long=False, lateral_context=False, metric=False)
      return {row.key: row for row in state.rows}

    row = rows()['ExperimentalEngageAtSetSpeed']
    assert row.label == 'Engage at set speed in Experimental'
    assert row.value == row.default_value == 'Off'
    assert row.available and row.vehicle_fingerprint is None
    assert 'ExperimentalEngageSpeedMph' not in rows()  # the slider only shows with the toggle on
    assert 'ExperimentalEngage66Mph' not in rows()
    assert owner.apply(FeatureSettingsRequest(row.key, row.source, 'On'))
    assert Params(directory).get('ExperimentalEngageAtSetSpeed') is True
    assert Path(params.get_param_path(row.key)).read_bytes() == b'1'
    assert 'ExperimentalEngageSpeedMph' in rows()


def test_engage_speed_slider_is_an_int_param_from_30_to_66_mph():
  with tempfile.TemporaryDirectory() as directory:
    params = Params(directory)
    assert params.get_type('ExperimentalEngageSpeedMph') == ParamKeyType.INT
    assert params.get_default_value('ExperimentalEngageSpeedMph') == 66
    params.put_bool('ExperimentalEngageAtSetSpeed', True, block=True)  # the slider shows with the toggle on
    owner = FeatureSettingsOwner(params, lambda group: group == 'preferences', vehicle_fingerprint=lambda: None)

    def row():
      state = owner.snapshot('profiles', parked=False, system_long=False, lateral_context=False, metric=True)
      return next(row for row in state.rows if row.key == 'ExperimentalEngageSpeedMph')

    current = row()
    assert current.label == 'Experimental engage speed'
    assert (current.minimum, current.maximum, current.step) == (30, 66, 1)
    assert current.unit == current.display_unit == 'mph'
    assert current.value == current.default_value == '66'
    assert current.available

    assert owner.apply(FeatureSettingsRequest(current.key, current.source, '45'))
    assert Params(directory).get('ExperimentalEngageSpeedMph') == 45
    assert row().value == '45'
    for bad in ('29', '67', '45.5', 'abc', ''):
      assert not owner.apply(FeatureSettingsRequest(current.key, row().source, bad))
      assert Params(directory).get('ExperimentalEngageSpeedMph') == 45
    assert not owner.apply(FeatureSettingsRequest(current.key, b'44', '50'))  # stale source
    assert Params(directory).get('ExperimentalEngageSpeedMph') == 45
    assert owner.apply(FeatureSettingsRequest(current.key, row().source, '66'))
    assert Params(directory).get('ExperimentalEngageSpeedMph') == 66


def test_engage_speed_accepts_the_steppers_float_strings():
  with tempfile.TemporaryDirectory() as directory:
    params = Params(directory)
    params.put_bool('ExperimentalEngageAtSetSpeed', True, block=True)
    owner = FeatureSettingsOwner(params, lambda group: group == 'preferences', vehicle_fingerprint=lambda: None)

    def row():
      state = owner.snapshot('profiles', parked=False, system_long=False, lateral_context=False, metric=False)
      return next(row for row in state.rows if row.key == 'ExperimentalEngageSpeedMph')

    assert owner.apply(FeatureSettingsRequest('ExperimentalEngageSpeedMph', row().source, '45.0'))
    assert Params(directory).get('ExperimentalEngageSpeedMph') == 45
    assert Path(params.get_param_path('ExperimentalEngageSpeedMph')).read_bytes() == b'45'
    for bad in ('45.5', 'nan', 'inf', '-inf', '29.0', '66.5'):
      assert not owner.apply(FeatureSettingsRequest('ExperimentalEngageSpeedMph', row().source, bad))
      assert Params(directory).get('ExperimentalEngageSpeedMph') == 45

    assert owner.apply(FeatureSettingsRequest('ExperimentalEngageSpeedMph', row().source, '66'))
    request = row_change(row(), -1)  # the real stepper, from the default 66
    assert request is not None and request.value == '65.0'
    assert owner.apply(request)
    assert Params(directory).get('ExperimentalEngageSpeedMph') == 65
    assert row().value == '65'

    assert owner.apply(FeatureSettingsRequest('ExperimentalEngageSpeedMph', row().source, '30'))
    assert row_change(row(), -1) is None  # at the minimum the stepper sends nothing
    assert Params(directory).get('ExperimentalEngageSpeedMph') == 30
    up = row_change(row(), 1)
    assert up is not None and owner.apply(up)
    assert Params(directory).get('ExperimentalEngageSpeedMph') == 31
    assert owner.apply(FeatureSettingsRequest('ExperimentalEngageSpeedMph', row().source, '66'))
    assert row_change(row(), 1) is None


def test_engage_speed_slider_flags_an_invalid_saved_value():
  with tempfile.TemporaryDirectory() as directory:
    params = Params(directory)
    params.put_bool('ExperimentalEngageAtSetSpeed', True, block=True)
    Path(params.get_param_path('ExperimentalEngageSpeedMph')).write_bytes(b'12')
    owner = FeatureSettingsOwner(params, lambda group: group == 'preferences', vehicle_fingerprint=lambda: None)
    state = owner.snapshot('profiles', parked=False, system_long=False, lateral_context=False, metric=False)
    row = next(row for row in state.rows if row.key == 'ExperimentalEngageSpeedMph')
    assert row.value == 'Invalid saved value' and row.step == 0.0 and not row.available


def test_personality_editors_are_grouped_once_and_retain_their_routes():
  with tempfile.TemporaryDirectory() as directory:
    owner = FeatureSettingsOwner(Params(directory), lambda group: True, vehicle_fingerprint=lambda: None)
    def state(page):
      return owner.snapshot(page, parked=True, system_long=False, lateral_context=False, metric=False)
    hub = state('hub')
    assert [row.page for row in hub.rows if row.page == 'personalities'] == ['personalities']
    assert not any(row.page in ('aggressive', 'standard', 'relaxed', 'traffic') for row in hub.rows)
    grouped = state('personalities')
    assert grouped.title == 'Driving Personalities'
    assert [row.page for row in grouped.rows] == ['aggressive', 'standard', 'relaxed', 'traffic']
    assert 'personalities' in PAGES
