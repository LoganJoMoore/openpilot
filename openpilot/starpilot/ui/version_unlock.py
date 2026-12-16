"""The hidden developer unlock shared by the Big UI and the compact C4 UI.

Five quick taps on the Software panel's version item set DeveloperOptionsUnlocked, which
reveals the Testing Mode row in the Developer panel. This module is UI-free (standard
library only): it owns the tap counting and the toast timing, and each screen provides its
own trigger and drawing (version_unlock_large.py for the Big UI, the mici software layout
for the compact shell).
"""

UNLOCK_KEY = "DeveloperOptionsUnlocked"


class VersionTapSequence:
  """Counts quick taps on the version item: tap times in, an action out.

  A tap within GAP of the previous one continues the sequence. UNLOCK_TAPS in a row unlock
  developer options. expire() reports the sequence ending short of that many taps, so a lone
  tap can still trigger the item's normal behavior and no action fires mid-sequence.
  """

  GAP = 0.7
  UNLOCK_TAPS = 5

  def __init__(self, unlocked: bool = False):
    self.unlocked = unlocked
    self._pending = 0
    self._last: float | None = None

  def tap(self, now: float) -> str | None:
    if self._last is None or now - self._last > self.GAP:
      self._pending = 1
    else:
      self._pending += 1
    self._last = now
    if self._pending >= self.UNLOCK_TAPS:
      self.reset()
      return "already_unlocked" if self.unlocked else "unlock"
    return None

  def expire(self, now: float) -> str | None:
    # the 1e-6 epsilon keeps a tap at exactly GAP (0.7 s in float) able to continue the sequence
    if self._last is None or now - self._last < self.GAP - 1e-6:
      return None
    self.reset()
    return "show_description"

  def reset(self):
    self._pending = 0
    self._last = None


class DeveloperToast:
  """A short message: the text and when it started. The screen decides where to draw it."""

  DURATION = 2.0

  def __init__(self, text: str, now: float):
    self.text = text
    self._start = now

  def active(self, now: float) -> bool:
    return now - self._start < self.DURATION
