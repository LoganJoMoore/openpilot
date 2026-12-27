"""Tells when to leave the car off or stay in Park for the speed limit sign reader (comma 4)."""
from __future__ import annotations

import math
import time
from typing import NamedTuple

from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.starpilot.speed_limits.vision import sign_check
from openpilot.starpilot.speed_limits.vision.gpu_gate import ParkedTest
from openpilot.starpilot.ui.presentation import FontRole
from openpilot.starpilot.ui.raylib import rl

READ_EVERY_S = .5
AMBER = rl.Color(255, 176, 32, 255)
GREEN = rl.Color(64, 214, 120, 255)
WHITE = rl.Color(255, 255, 255, 235)
GRAY = rl.Color(190, 190, 190, 255)


class Notice(NamedTuple):
  title: str
  detail: str = ''
  right: str = ''
  share: float | None = None  # of the progress bar
  color: rl.Color = AMBER


def notice(phase: str, left_s: float, onroad: bool) -> Notice | None:
  if not onroad:
    if phase == 'building':
      minutes = math.ceil(left_s / 60)
      return Notice('Leave car off: sign update, ' + (f'{minutes} min' if minutes > 0 else 'almost done'))
    return Notice('Next start: 2 min in Park for signs') if phase == 'needed' else None
  if phase == 'waiting':
    return Notice('Stay in Park', 'Sign check: waiting for the Jetson')
  if phase == 'testing':
    seconds = math.ceil(left_s)
    return Notice('Stay in Park', 'Sign check running', f'{seconds // 60}:{seconds % 60:02d}',
                  min(1., max(0., 1 - left_s / (4 * ParkedTest.TURN_S))))
  if phase == 'passed':
    return Notice('Sign check done', 'OK to drive', color=GREEN)
  if phase == 'failed':
    return Notice('OK to drive', 'Sign check did not pass: slower sign reading')
  return None


class SignCheckBanner:
  def __init__(self, fonts):
    self.fonts = fonts
    self._heard, self._read_at = ('', 0.), -math.inf

  def current(self, onroad: bool) -> Notice | None:
    if onroad != bool(ui_state.started):
      return None
    if onroad and str(ui_state.sm['selfdriveState'].alertSize) != 'none':
      return None  # alerts first
    now = time.monotonic()
    if now - self._read_at >= READ_EVERY_S:
      self._heard, self._read_at = sign_check.heard(), now
    phase, left_s = self._heard
    return notice(phase, max(0., left_s - (now - self._read_at)), onroad)

  def render(self, rect: rl.Rectangle, *, onroad: bool) -> None:
    shown = self.current(onroad)
    if shown is None:
      return
    if not onroad:  # in place of the driving model's name
      top = rect.y + 136
      rl.draw_rectangle_rec(rl.Rectangle(rect.x, top, rect.width, 48), rl.BLACK)
      rl.draw_rectangle_rec(rl.Rectangle(rect.x + 8, top + 6, 6, 34), shown.color)
      self.fonts.draw(shown.title, FontRole.MEDIUM, 25, rect.x + 24, top + 8, WHITE)
      return
    height = 84
    top = rect.y + rect.height - height
    rl.draw_rectangle_rec(rl.Rectangle(rect.x, top, rect.width, height), rl.Color(0, 0, 0, 225))
    rl.draw_rectangle_rec(rl.Rectangle(rect.x + 14, top + 12, 6, 54), shown.color)
    self.fonts.draw(shown.title, FontRole.BOLD, 34, rect.x + 32, top + 4, WHITE)
    self.fonts.draw(shown.detail, FontRole.MEDIUM, 20, rect.x + 32, top + 45, GRAY)
    if shown.right:
      width = self.fonts.measure(shown.right, FontRole.BOLD, 44).width
      self.fonts.draw(shown.right, FontRole.BOLD, 44, rect.x + rect.width - 20 - width, top + 8, shown.color)
    if shown.share is not None:
      rl.draw_rectangle_rec(rl.Rectangle(rect.x, top + height - 6, rect.width, 6), rl.Color(70, 70, 70, 255))
      rl.draw_rectangle_rec(rl.Rectangle(rect.x, top + height - 6, rect.width * shown.share, 6), shown.color)
