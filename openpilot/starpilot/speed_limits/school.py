"""Whether the camera's school speed limits are used."""

from openpilot.starpilot.saved_source import read_saved

KEY = 'UseSchoolSpeedLimits'


def enabled(params) -> bool:
  """On unless switched off."""
  raw, readable = read_saved(params, KEY, 8)
  return not (readable and raw == b'0')
