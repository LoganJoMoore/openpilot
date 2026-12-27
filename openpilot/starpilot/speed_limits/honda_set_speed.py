"""Honda set-speed rule: Speed Limit Controller writes the CR-V's software SET instead of capping beneath it.

A new limit moves SET to that limit plus its offset. A SET the driver chooses holds until the next new limit. It is on
whenever Speed Limit Controller is on; the commands and their checks are the Tesla rule's (tesla_set_speed_card.py).
"""


def selected(cp) -> bool:
  """A CR-V whose speed and SET are both openpilot's."""
  return bool(cp.brand == 'honda' and str(cp.carFingerprint) == 'HONDA_CRV_5G' and
              cp.openpilotLongitudinalControl and not cp.pcmCruise)
