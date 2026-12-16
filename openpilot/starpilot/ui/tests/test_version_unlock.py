"""The hidden developer unlock on the Software panel's version item (Big UI and compact C4 UI)."""

import subprocess
import sys
from types import SimpleNamespace as NS
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from openpilot.starpilot.ui import version_unlock, version_unlock_large
from openpilot.starpilot.ui.raylib import rl
import pytest

from openpilot.common.params import Params
from openpilot.selfdrive.ui.mici.layouts.settings import developer as developer_mici
from openpilot.selfdrive.ui.mici.layouts.settings import software as software_mici
from openpilot.selfdrive.ui.mici.widgets import button
from openpilot.starpilot.ui.presentation import Profile
from openpilot.system.ui.lib.application import gui_app, MousePos
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog
from openpilot.system.ui.widgets.list_view import text_item


@pytest.fixture
def adapter(monkeypatch):
  monkeypatch.setattr(gui_app, 'font', lambda *_: rl.Font())
  fonts = NS(profile=Profile.LARGE, vertical_ink=lambda _t, _r, size: (0, size),
             measure=lambda text, _r, size: NS(width=len(text) * size / 2), draw=Mock())
  version = text_item(lambda: tr("Current Version"), "0.10.3")
  panel = NS(_scroller=NS(_items=[version]), _version_item=version,
             show_event=Mock(), hide_event=Mock(), _update_state=Mock())
  params = NS(get_bool=Mock(return_value=False), put_bool=Mock())
  monkeypatch.setattr(version_unlock_large, 'ui_state', NS(params=params))
  widget = version_unlock_large.SoftwareVersionAdapter(panel, fonts, Mock())
  widget.set_rect(rl.Rectangle(0, 0, 2160, 1080))
  widget.show_event()
  yield widget, params
  widget.hide_event()


def tap(widget, now):
  row = widget.snapshot().rows[0]
  widget._touch_time = now
  widget._emit(NS(kind='details', row=row))


def test_five_quick_taps_unlock_developer_options(adapter):
  widget, params = adapter
  for i in range(4):
    tap(widget, 10 + i * 0.2)
  params.put_bool.assert_not_called()
  tap(widget, 10.8)
  params.put_bool.assert_called_once_with("DeveloperOptionsUnlocked", True, block=True)
  assert widget.taps.unlocked


def test_lone_tap_shows_release_notes_only_after_the_gap(adapter, monkeypatch):
  widget, _ = adapter
  push = Mock()
  monkeypatch.setattr(gui_app, 'push_widget', push)
  tap(widget, 10.0)
  push.assert_not_called()  # no dialog mid-sequence
  monkeypatch.setattr(version_unlock_large.time, 'monotonic', lambda: 10.5)
  widget._process_mouse_events()
  push.assert_not_called()  # 0.5 s after the tap: the sequence may still continue
  monkeypatch.setattr(version_unlock_large.time, 'monotonic', lambda: 10.7)
  widget._process_mouse_events()
  push.assert_called_once()
  assert isinstance(push.call_args.args[0], ConfirmDialog)


def test_unlock_toast_is_an_overlay_and_dismisses_itself(adapter, monkeypatch):
  widget, _ = adapter
  push = Mock()
  monkeypatch.setattr(gui_app, 'push_widget', push)
  for i in range(5):
    tap(widget, 10 + i * 0.2)
  push.assert_not_called()  # the toast is drawn as an overlay, not pushed onto the nav stack
  assert widget._toast is not None
  assert widget._toast.text == tr("You are now a developer!")
  assert widget._toast.active(10.8 + 1.9)
  assert not widget._toast.active(10.8 + 2.1)


def test_already_unlocked_toasts_instead_of_reunlocking(adapter):
  widget, params = adapter
  params.get_bool.return_value = True
  widget.show_event()  # rebuilds the sequence as already unlocked
  for i in range(5):
    tap(widget, 10 + i * 0.2)
  params.put_bool.assert_not_called()
  assert widget._toast is not None
  assert widget._toast.text == tr("No need, you are already a developer.")


def test_tap_sequence_counts_quick_taps():
  taps = version_unlock.VersionTapSequence()
  for i in range(4):
    assert taps.tap(i * 0.2) is None
  assert taps.tap(0.8) == "unlock"


def test_tap_sequence_expire_shows_description_once():
  taps = version_unlock.VersionTapSequence()
  for i in range(4):
    assert taps.tap(i * 0.2) is None  # the last tap is at 0.6
  assert taps.expire(1.2) is None  # 0.6 s after the last tap: the sequence may continue
  assert taps.expire(1.3) == "show_description"
  assert taps.expire(2.0) is None


def test_tap_sequence_gap_of_0_8_restarts_the_count():
  taps = version_unlock.VersionTapSequence()
  taps.tap(0.0)
  taps.tap(0.2)
  for i in range(4):
    assert taps.tap(1.0 + i * 0.2) is None  # the 0.8 s gap restarted the count
  assert taps.tap(1.8) == "unlock"


def test_tap_sequence_already_unlocked():
  taps = version_unlock.VersionTapSequence(unlocked=True)
  for i in range(4):
    assert taps.tap(i * 0.2) is None
  assert taps.tap(0.8) == "already_unlocked"


def test_toast_renders_only_while_active(monkeypatch):
  # no window exists in the test, so the pill's draw call is replaced (the real one needs a GL context)
  pill = Mock()
  monkeypatch.setattr(version_unlock_large.rl, 'draw_rectangle_rounded', pill)
  fonts = NS(vertical_ink=lambda _t, _r, _s: (0., 40.), measure=lambda _t, _r, _s: NS(width=200.), draw=Mock())
  toast = version_unlock.DeveloperToast(tr("You are now a developer!"), 10.0)
  rect = rl.Rectangle(0, 0, 2140, 1060)
  version_unlock_large.draw_developer_toast(rect, fonts, toast, 11.5)
  fonts.draw.assert_called_once()
  pill.assert_called_once()
  version_unlock_large.draw_developer_toast(rect, fonts, toast, 12.5)
  fonts.draw.assert_called_once()  # after DURATION the toast is dismissed
  pill.assert_called_once()


def test_large_panel_picks_the_unlock_adapter_only_for_the_software_panel_on_a_device(monkeypatch):
  from openpilot.common.hardware import HARDWARE
  from openpilot.starpilot.ui import starpilot_settings_adapter_large as adapter_large
  plain, unlock = Mock(), Mock()
  monkeypatch.setattr(adapter_large, 'StarPilotSettingsAdapterLarge', plain)
  monkeypatch.setattr(version_unlock_large, 'SoftwareVersionAdapter', unlock)
  monkeypatch.setattr(HARDWARE, 'get_device_type', lambda: 'tici')
  assert adapter_large.large_panel('panel', 'fonts', 'Software', 'back') is unlock.return_value
  unlock.assert_called_once_with('panel', 'fonts', 'back')
  assert adapter_large.large_panel('panel', 'fonts', 'Toggles', 'back') is plain.return_value
  monkeypatch.setattr(HARDWARE, 'get_device_type', lambda: 'pc')
  assert adapter_large.large_panel('panel', 'fonts', 'Software', 'back') is plain.return_value


def test_version_unlock_imports_no_ui_modules():
  # the compact shell must not pay for the Big UI: importing the shared module loads no LARGE code
  root = Path(version_unlock.__file__).resolve().parents[3]
  code = """
import sys
import openpilot.starpilot.ui.version_unlock
banned = {'openpilot.starpilot.ui.starpilot_settings_adapter_large', 'openpilot.starpilot.ui.presentation'}
sys.exit(1 if banned & set(sys.modules) else 0)
"""
  result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, timeout=120)
  assert result.returncode == 0, result.stderr.decode(errors="replace")


def test_testing_mode_row_is_absent_when_locked_and_last_when_unlocked(monkeypatch):
  monkeypatch.setattr(gui_app, 'font', lambda *_: rl.Font())
  monkeypatch.setattr(gui_app, 'texture', lambda *a, **k: NS(width=0, height=0))
  from openpilot.common.params import Params
  Params().put_bool("DeveloperOptionsUnlocked", False, block=True)  # the stub params dir is shared between tests
  Params().put_bool("DmSilentMode", False, block=True)
  from openpilot.selfdrive.ui.layouts.settings.developer import DeveloperLayout
  layout = DeveloperLayout()
  visible = [item for item in layout._scroller._items if item.is_visible]
  assert layout._testing_mode_toggle.is_visible is False
  assert layout._testing_mode_toggle not in visible
  layout._params.put_bool("DeveloperOptionsUnlocked", True, block=True)
  layout._refresh_testing_mode()
  visible = [item for item in layout._scroller._items if item.is_visible]
  assert layout._testing_mode_toggle.is_visible is True
  assert visible[-1] is layout._testing_mode_toggle
  assert layout._testing_mode_toggle.title == tr("Testing Mode")
  assert layout._testing_mode_toggle.description == tr("Testing Mode - off-road use only")
  layout._on_testing_mode(True)
  assert layout._params.get_bool("DmSilentMode") is True


class TestCompactUnlock(unittest.TestCase):
  """The compact C4 shell: the software version info item and the developer list."""

  def setUp(self):
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    self.params = Params(directory.name)
    self.params.put_bool("DeveloperOptionsUnlocked", False, block=True)
    self.params.put_bool("DmSilentMode", False, block=True)
    self.ui = NS(params=self.params, CP=None, is_release=False, is_offroad=lambda: True,
                 add_offroad_transition_callback=Mock(), update_params=Mock())
    self.enterContext(patch.object(software_mici, "ui_state", self.ui))
    self.enterContext(patch.object(developer_mici, "ui_state", self.ui))
    self.enterContext(patch.object(button, "Params", return_value=self.params))
    self.enterContext(patch.object(gui_app, "font", return_value=rl.Font()))
    self.enterContext(patch.object(gui_app, "texture", return_value=NS(width=64, height=64)))

  def _tap(self, widget, t):
    with patch.object(software_mici.time, "monotonic", return_value=t):
      widget._handle_mouse_release(MousePos(0, 0))

  def test_version_info_five_quick_taps_unlock(self):
    info = software_mici.SoftwareInfoLayoutMici()
    for i in range(4):
      self._tap(info, 10 + i * 0.2)
    self.assertFalse(self.params.get_bool("DeveloperOptionsUnlocked"))
    self._tap(info, 10.8)
    self.assertTrue(self.params.get_bool("DeveloperOptionsUnlocked"))
    assert info._toast is not None
    self.assertEqual(info._toast.text, tr("You are now a developer!"))

  def test_version_info_lone_tap_does_nothing(self):
    info = software_mici.SoftwareInfoLayoutMici()
    self._tap(info, 10.0)
    self.assertFalse(self.params.get_bool("DeveloperOptionsUnlocked"))
    self.assertIsNone(info._toast)

  def test_compact_toast_pill_and_text_stay_inside_the_item_rect(self):
    info = software_mici.SoftwareInfoLayoutMici()
    item_rect = rl.Rectangle(20, 40, 700, 200)
    with patch.object(software_mici.InfoLayoutMici, "_render", lambda self, rect: None):
      for message in (tr("You are now a developer!"), tr("No need, you are already a developer.")):
        info._toast = software_mici.DeveloperToast(message, 10.0)
        pill = Mock()
        text_pos = Mock()
        with patch.object(software_mici, "time") as fake_time, \
             patch.object(rl, "draw_rectangle_rounded", pill), \
             patch.object(rl, "draw_text_ex", text_pos), \
             patch.object(software_mici, "measure_text_cached",
                          lambda font, t, size: rl.Vector2(300.0, 30.0)):
          fake_time.monotonic.return_value = 11.0
          info._render(item_rect)
        self.assertIsNotNone(info._toast)
        pill_rect = pill.call_args.args[0]
        self.assertEqual(pill.call_args.args[1:3], (0.5, 10))
        color = pill.call_args.args[3]
        self.assertEqual((color.r, color.g, color.b, color.a), (20, 20, 20, 235))
        # the pill lies inside the item's own rect, 12 px above its bottom edge
        self.assertGreaterEqual(pill_rect.x, item_rect.x)
        self.assertGreaterEqual(pill_rect.y, item_rect.y)
        self.assertLessEqual(pill_rect.x + pill_rect.width, item_rect.x + item_rect.width)
        self.assertEqual(pill_rect.y + pill_rect.height, item_rect.y + item_rect.height - 12)
        # the text sits inside the pill, 28 px from its sides and 16 px from its top
        pos = text_pos.call_args.args[2]
        self.assertGreaterEqual(pos.x, pill_rect.x)
        self.assertGreaterEqual(pos.y, pill_rect.y)
        self.assertLessEqual(pos.x, pill_rect.x + pill_rect.width - 28)
        self.assertLessEqual(pos.y, pill_rect.y + pill_rect.height - 16)

  def test_version_info_gap_restarts_and_already_unlocked_toasts(self):
    info = software_mici.SoftwareInfoLayoutMici()
    self._tap(info, 10.0)
    self._tap(info, 10.2)
    for i in range(4):  # the 0.8 s gap restarted the count, so four more taps do not unlock
      self._tap(info, 11.0 + i * 0.2)
    self.assertFalse(self.params.get_bool("DeveloperOptionsUnlocked"))
    self.assertIsNone(info._toast)
    self._tap(info, 11.8)
    self.assertTrue(self.params.get_bool("DeveloperOptionsUnlocked"))
    info.show_event()  # rebuilds the sequence as already unlocked
    for i in range(5):
      self._tap(info, 20 + i * 0.2)
    assert info._toast is not None
    self.assertEqual(info._toast.text, tr("No need, you are already a developer."))

  def test_developer_layout_testing_mode_absent_when_locked_and_last_when_unlocked(self):
    panel = developer_mici.DeveloperLayoutMici()
    self.assertFalse(panel._testing_mode_toggle.is_visible)
    self.assertEqual(panel._testing_mode_toggle.text, "Testing Mode")
    self.assertEqual(panel._testing_mode_toggle.param, "DmSilentMode")
    self.assertEqual(panel._scroller.items[-1], panel._testing_mode_toggle)
    self.params.put_bool("DeveloperOptionsUnlocked", True, block=True)
    panel._refresh_testing_mode()
    self.assertTrue(panel._testing_mode_toggle.is_visible)
    panel._testing_mode_toggle._handle_mouse_release(MousePos(0, 0))
    self.assertTrue(self.params.get_bool("DmSilentMode"))
    self.params.put_bool("DeveloperOptionsUnlocked", False, block=True)
    panel._refresh_testing_mode()
    self.assertFalse(panel._testing_mode_toggle.is_visible)
