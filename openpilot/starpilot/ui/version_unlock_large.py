"""The Big UI side of the hidden developer unlock: the Software panel's version row and the toast."""

import time

from openpilot.selfdrive.ui.ui_state import live_params, ui_state
from openpilot.starpilot.ui.raylib import rl
from openpilot.starpilot.ui.presentation import FontRole
from openpilot.starpilot.ui.starpilot_settings_adapter_large import StarPilotSettingsAdapterLarge
from openpilot.starpilot.ui.version_unlock import UNLOCK_KEY, DeveloperToast, VersionTapSequence
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog


def draw_developer_toast(rect, fonts, toast: DeveloperToast, now: float) -> None:
  """The dark pill with the toast text, centered near the bottom of the panel rect."""
  if not toast.active(now):
    return
  size = 48
  top, bottom = fonts.vertical_ink(toast.text, FontRole.NORMAL, size)
  width = fonts.measure(toast.text, FontRole.NORMAL, size).width
  center_y = rect.y + rect.height - 130
  pill = rl.Rectangle(rect.x + (rect.width - width - 56) / 2, center_y - (bottom - top + 32) / 2,
                      width + 56, bottom - top + 32)
  rl.draw_rectangle_rounded(pill, 0.5, 10, rl.Color(20, 20, 20, 235))
  fonts.draw(toast.text, FontRole.NORMAL, size, pill.x + 28, center_y - (top + bottom) / 2)


class SoftwareVersionAdapter(StarPilotSettingsAdapterLarge):
  """The Big UI Software panel: five quick taps on the Current Version row unlock developer options."""

  def __init__(self, panel, fonts, on_back):
    super().__init__(panel, fonts, 'Software', on_back)
    self.taps = VersionTapSequence(ui_state.params.get_bool(UNLOCK_KEY))
    self._toast: DeveloperToast | None = None

  def show_event(self):
    self.taps = VersionTapSequence(ui_state.params.get_bool(UNLOCK_KEY))
    self._toast = None
    super().show_event()

  def hide_event(self):
    self.taps = VersionTapSequence(ui_state.params.get_bool(UNLOCK_KEY))
    self._toast = None
    super().hide_event()

  def _render(self, rect):
    super()._render(rect)
    if self._toast is not None:
      draw_developer_toast(rect, self.view.fonts, self._toast, time.monotonic())
      if not self._toast.active(time.monotonic()):
        self._toast = None

  def _process_mouse_events(self):
    super()._process_mouse_events()
    # a tap sequence that ended short of five taps: show the release notes after the gap
    if self.taps.expire(time.monotonic()) == "show_description":
      self._show_version_description()

  def _emit(self, request):
    if (request.kind == "details" and request.row is not None and
        self.items.get(request.row.key) is self.panel._version_item):
      self._handle_version_tap()
      return
    self.taps.reset()
    super()._emit(request)

  def _handle_version_tap(self):
    now = self._touch_time if self._touch_time is not None else time.monotonic()
    action = self.taps.tap(now)
    if action == "unlock":
      self.taps.unlocked = True
      live_params(ui_state.params).put_bool(UNLOCK_KEY, True, block=True)
      self._toast = DeveloperToast(tr("You are now a developer!"), now)
    elif action == "already_unlocked":
      self._toast = DeveloperToast(tr("No need, you are already a developer."), now)

  def _show_version_description(self):
    state = self.snapshot()
    row = next((row for row in state.rows if self.items.get(row.key) is self.panel._version_item), None)
    if row is None:
      return
    item = self.panel._version_item
    if item.description_opened_callback is not None:
      item.description_opened_callback()
    gui_app.push_widget(ConfirmDialog(item.description or row.value or row.label, tr("OK"), cancel_text="", rich=True))
