import json
import math
import os

from openpilot.starpilot.car.honda.bcan_turn_signals import _flag

# Records which learner version the saved Honda gas/wind factors belong to (ns used /data/honda_learner_meta.json;
# a separate file so ns's record cannot vouch for factors learned under star7's math).
LEARNER_META_PATH = "/data/star7_honda_gas_learner.json"


def _meta_matches(path, version):
  try:
    with open(path) as f:
      return json.load(f).get("version") == version
  except (OSError, ValueError, AttributeError):
    return False


class BoschLearningParams:
  def __init__(self, params, owner, meta_path=LEARNER_META_PATH):
    self.params = params
    self.owner = owner
    factors = []
    for key in ("HondaGasFactorParams", "HondaWindFactorParams"):
      try:
        value = float(params.get(key, return_default=True))
        if not math.isfinite(value):
          value = 1.0
      except (TypeError, ValueError, OverflowError, RuntimeError):
        value = 1.0
      factors.append(value)
    version = getattr(owner, "learner_version", None)
    if version is not None and not _meta_matches(meta_path, version):
      # Saved factors came from different learner math: start this learner from its start value once and record it.
      start_gas = float(getattr(owner, "learner_start_gas", 1.0))
      factors = [start_gas, 1.0]
      params.put("HondaGasFactorParams", start_gas)
      params.put("HondaWindFactorParams", 1.0)
      try:
        tmp = meta_path + ".tmp"
        with open(tmp, "w") as f:
          json.dump({"version": version}, f)
        os.replace(tmp, meta_path)
      except OSError:
        pass
    owner.set_factors(*factors)
    self.saved = (owner.bosch_gas_factor, owner.bosch_wind_factor)
    # Coast learner estimate (HondaCoastC0/C2/Samples). Read-only here; written only from persist() with the toggle on.
    self.coast_learner = getattr(owner, "coast_learner", None)
    self.coast_saved = None
    if self.coast_learner is not None:
      try:
        stored = (float(params.get("HondaCoastC0", return_default=True)), float(params.get("HondaCoastC2", return_default=True)),
                  int(params.get("HondaCoastSamples", return_default=True)))
      except Exception:  # unregistered key (stale artifact), unreadable or malformed: start from the defaults
        stored = (None, None, None)
      self.coast_learner.load(*stored)
      self.coast_saved = self.coast_learner.state()
    # Launch gain (HondaLaunchGain). Read-only here; written only from persist(); Smooth Launch has no toggle.
    self.launch_learner = getattr(owner, "launch_learner", None)
    self.launch_saved = None
    if self.launch_learner is not None:
      try:
        stored = float(params.get("HondaLaunchGain", return_default=True))
      except Exception:  # unregistered key (stale artifact), unreadable or malformed: start from the default
        stored = None
      self.launch_learner.load(stored)
      self.launch_saved = self.launch_learner.gain

  def _persist_launch(self, frame):
    """Slot 400 of the 6000-frame cycle (1 s after the last coast slot, clear of the factor write at 0); skips unchanged values."""
    if frame < 6000 or frame % 6000 != 400 or self.launch_learner is None:
      return
    gain = self.launch_learner.gain
    if gain == self.launch_saved:
      return
    self.params.put("HondaLaunchGain", gain)
    self.launch_saved = gain

  def _persist_coast(self, frame):
    """One key per call, 100 frames (1 s at 100 Hz) apart, offset from the factor writes; skips unchanged values."""
    if frame < 6000 or not getattr(self.owner, "coast_enabled", False) or self.coast_learner is None or self.coast_saved is None:
      return
    slot = {100: 0, 200: 1, 300: 2}.get(frame % 6000)
    if slot is None:
      return
    key = ("HondaCoastC0", "HondaCoastC2", "HondaCoastSamples")[slot]
    state = self.coast_learner.state()
    if state[slot] == self.coast_saved[slot]:
      return
    self.params.put(key, state[slot])
    saved = list(self.coast_saved)
    saved[slot] = state[slot]
    self.coast_saved = tuple(saved)

  def persist(self, frame):
    self._persist_coast(frame)
    self._persist_launch(frame)
    if frame > 0 and frame % 6000 == 0:
      # Learning only moves while openpilot drives the pedals; skip rewriting unchanged values.
      factors = (self.owner.bosch_gas_factor, self.owner.bosch_wind_factor)
      if factors == self.saved:
        return
      self.params.put("HondaGasFactorParams", factors[0])
      self.params.put("HondaWindFactorParams", factors[1])
      self.saved = factors


class BoschCoastPreference:
  """The saved Coast Before Braking toggle (HondaBoschCoast, default on), applied once at car start; a change applies on the next start."""
  def __init__(self, params, owner):
    try:
      # the registry default is on (params_keys.h); the fallback is only for a key that cannot be read
      self.enabled = _flag(params, "HondaBoschCoast", False)
    except Exception:  # an unregistered key (stale params artifact) must leave the feature off, never stop the car starting
      self.enabled = False
    owner.set_coast(self.enabled)


class BoschLaunchTunePreference:
  """The saved launch-tune toggle (HondaBoschLaunchTune), applied once at car start; takes effect the next start."""
  def __init__(self, params, owner):
    self.enabled = _flag(params, "HondaBoschLaunchTune", False)
    owner.set_launch_tune(self.enabled)
