"""Honda steering auto-learner (opendbc/car/honda/lateral_model.py, by mvl-boston): the toggle and the saved state.

Toggle: HondaSteerLearner, default on, read once at startup. Active only where opendbc.car.honda.steer_learner.supported(CP)
holds (a torque-tune Honda that is not in MEPS angle mode). Everything the learner has learned is one JSON object in
HondaSteerLearnerState; the model reads and writes it through the same ``param_get`` / ``learned_values()`` interface
MVL's per-key persistence used, so the model itself is unchanged.
"""
import json
import queue
import threading

from opendbc.car.honda.steer_learner import supported

TOGGLE_KEY = "HondaSteerLearner"
STATE_KEY = "HondaSteerLearnerState"
MAX_STATE_BYTES = 16384


def enabled(params=None) -> bool:
  """The saved toggle; an unreadable or unregistered key reads as the default (on)."""
  try:
    if params is None:
      from openpilot.common.params import Params
      params = Params()
    value = params.get(TOGGLE_KEY, return_default=True)
  except Exception:
    return True
  return True if value is None else bool(value)


def active(CP, params=None) -> bool:
  return supported(CP) and enabled(params)


def _load_state(params) -> dict:
  try:
    value = params.get(STATE_KEY)
  except Exception:
    return {}
  if isinstance(value, (bytes, str)):
    try:
      value = json.loads(value)
    except ValueError:
      return {}
  if not isinstance(value, dict):
    return {}
  return {k: v for k, v in value.items() if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)}


class SteerLearnerStore:
  """param_get for the model, and a one-JSON-put writer (a Params.put fsyncs, so it runs off the control thread)."""

  def __init__(self, params, threaded=True):
    self._params = params
    self._state = _load_state(params)
    self._written = None
    self._queue = queue.Queue()
    self._threaded = threaded
    if threaded:
      threading.Thread(target=self._run, name="honda-steer-learner-store", daemon=True).start()

  def get(self, key):
    return self._state.get(key)

  def put(self, values):
    self._queue.put(dict(values))
    if not self._threaded:
      self._write_latest()

  def _write_latest(self):
    latest = None
    try:
      while True:
        latest = self._queue.get_nowait()
    except queue.Empty:
      pass
    if latest is not None:
      self._write(latest)

  def _write(self, values):
    clean = {k: float(v) for k, v in values.items()}
    if clean == self._written or len(json.dumps(clean)) > MAX_STATE_BYTES:
      return
    try:
      self._params.put(STATE_KEY, clean, block=True)
      self._written = clean
    except Exception:
      pass   # an unregistered key must not take the controller down; the tables restart from the priors

  def _run(self):
    while True:
      self._queue.put(self._queue.get())   # block until something is queued, then collapse to the newest
      self._write_latest()
