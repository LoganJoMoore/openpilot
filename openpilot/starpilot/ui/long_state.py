"""Shared UI logic for the longitudinal-state badge, the ICBM MAX box and the lead badge (mici and StarPort)."""

ICBM_SET_SPEED_SCALE = 0.55  # MAX box size while ICBM holds the driver's ceiling (from 06cfca11e3)
SET_SPEED_PERSISTENCE = 2.5  # seconds the stock-size box pops after a set-speed change
LONG_LABELS = {"alpha": "Alpha Long", "icbm": "Stock Long + ICBM", "stock": "Stock Long"}


def icbm_on(CP, params) -> bool:
  """Same predicate card.py uses; an unknown ICBM key reads as off."""
  from openpilot.starpilot.car.honda.icbm_caller import eligible, requested
  return bool(requested(params) and eligible(CP))


def long_state(CP, state, icbm_on: bool):
  """'alpha' | 'icbm' | 'stock' | None. state is the engaged bool or an object with .enabled (selfdriveState)."""
  if not bool(getattr(state, "enabled", state)):
    return None
  try:
    if CP.openpilotLongitudinalControl:
      return "alpha"
  except AttributeError:
    return None
  return "icbm" if icbm_on else "stock"


def set_speed_scale(icbm_holds: bool, recently_changed: bool) -> float:
  return ICBM_SET_SPEED_SCALE if icbm_holds and not recently_changed else 1.0


def max_box_mode(icbm_holds: bool, engaged: bool, sign_visible: bool, recently_changed: bool) -> str:
  """'hidden' | 'box' | 'folded' (drawn at the top of the speed-limit card). Non-ICBM keeps the stock 2.5 s pop-up."""
  if not engaged:
    return "hidden"
  if not icbm_holds:
    return "box" if recently_changed else "hidden"
  return "folded" if sign_visible and not recently_changed else "box"


def lanes_hollow(sm, CP) -> bool:
  """Lane lines drawn as outlines: speed control on (openpilot long, stock cruise or ICBM) with steering off."""
  try:
    cc, cs = sm['carControl'], sm['carState']
    if cc.latActive:
      return False
    return bool(cc.longActive or (cs.cruiseState.enabled and not CP.openpilotLongitudinalControl))
  except (AttributeError, KeyError, TypeError):
    return False
