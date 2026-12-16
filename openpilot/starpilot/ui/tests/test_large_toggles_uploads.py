"""Always Allow Uploads sits in the comma 3 Toggles list, next to the other upload toggles."""

import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from openpilot.common.params import Params
from openpilot.selfdrive.ui.layouts.settings import common, toggles as large
from openpilot.starpilot.ui.raylib import rl
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.widgets.list_view import ToggleAction


class TestLargeTogglesUploads(unittest.TestCase):
  def test_toggle_follows_the_recording_toggles_and_saves_without_a_restart(self):
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    params = Params(directory.name)
    ui = NS(params=params, CP=None, has_longitudinal_control=False, engaged=False, started=False,
            add_engaged_transition_callback=Mock(), update_params=Mock(),
            sm={"selfdriveState": NS(experimentalMode=False)})
    for module in (large, common):
      self.enterContext(patch.object(module, "ui_state", ui))
    self.enterContext(patch.object(large, "Params", return_value=params))
    self.enterContext(patch.object(gui_app, "font", return_value=rl.Font()))
    self.enterContext(patch.object(gui_app, "texture", return_value=NS(width=64, height=64)))
    panel = large.TogglesLayout()
    keys = list(panel._toggles)
    self.assertEqual(keys.index("AlwaysAllowUploads"), keys.index("RecordAudio") + 1)
    toggle = panel._toggles["AlwaysAllowUploads"].action_item
    assert isinstance(toggle, ToggleAction)
    self.assertFalse(toggle.get_state())
    for desired in (True, False):
      self.assertTrue(panel.request_toggle("AlwaysAllowUploads", desired))
      self.assertEqual(params.get_bool("AlwaysAllowUploads"), desired)
      self.assertEqual(toggle.get_state(), desired)
    self.assertFalse(params.get_bool("OnroadCycleRequested"))
    # A change made elsewhere (Galaxy) shows up on the next refresh.
    params.put_bool("AlwaysAllowUploads", True, block=True)
    panel._update_toggles()
    self.assertTrue(toggle.get_state())


if __name__ == "__main__":
  unittest.main()
