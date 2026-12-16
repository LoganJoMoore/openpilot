"""Saved Clear Dashboard Faults toggle (HondaClearDashFaults) for the Honda car controller, refreshed once a second.

Nidec cars with openpilot longitudinal only: openpilot's ACC_HUD then sends the radar's fault fields as 0 instead of
copying them (opendbc/car/honda/hondacan.py create_acc_hud), so a failed LKAS camera does not light the dash lamps.
Ported from nrdr-development's NrdrClearDashFaults; off by default here.
"""
import time

from openpilot.starpilot.car.honda.bcan_turn_signals import _flag

KEY = "HondaClearDashFaults"


def clear_dash_faults_capable(cp) -> bool:
  """Nidec (not Bosch) Honda with openpilot longitudinal: the only cars whose ACC_HUD openpilot sends with the radar's faults."""
  from opendbc.car.honda.values import HondaFlags
  try:
    return cp.brand == "honda" and not int(cp.flags) & int(HondaFlags.BOSCH) and bool(cp.openpilotLongitudinalControl)
  except (AttributeError, TypeError, ValueError):
    return False
REFRESH_NS = 1_000_000_000


class ClearDashFaultsPreference:
  def __init__(self, params, clock=time.monotonic_ns):
    self.params = params
    self.clock = clock
    self.enabled = _flag(params, KEY, False)
    self.read_ns = clock()

  def current(self) -> bool:
    now = self.clock()
    if now - self.read_ns >= REFRESH_NS:
      self.enabled = _flag(self.params, KEY, False)
      self.read_ns = now
    return self.enabled
