"""Runs the sign models on the comma's graphics chip while the Jetson drives, else on the processor as before.

Parked (process vision_gpu_setup): build the models once and compare them with the processor's answers.
In the sign process: load() them, attach() them to the reader's nets, and let gpu_gate pick the moments.
To switch it all off on a comma: touch /data/starpilot-sign-gpu/off
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import time

from openpilot.starpilot.speed_limits.vision import gpu_models, sign_check
from openpilot.starpilot.speed_limits.vision.gpu_gate import Gate, passed_test

BUILD_TRIES = 2
STUCK_S = 60.  # a risky step takes seconds


class Trial:
  """Counts risky steps that never came back (the process died in one). Two of them, and this version is not used again.
  Being stopped in one because the car was switched off is not counted, unless it had been stuck in there."""

  def __init__(self, path: Path):
    self.path = path

  def count(self) -> int:
    try:
      return int(self.path.read_text() or 0)
    except (OSError, ValueError):
      return 0

  def __enter__(self):
    self.before, self.began = self.count(), time.monotonic()
    self.path.write_text(str(self.before + 1))

  def __exit__(self, kind, error, trace):
    came_back = kind is None or issubclass(kind, Exception)  # with an answer or an ordinary error
    switched_off = kind is KeyboardInterrupt and time.monotonic() - self.began < STUCK_S  # manager's SIGINT
    if came_back or switched_off:
      self.path.write_text(str(self.before))

  def clear(self) -> None:
    self.path.unlink(missing_ok=True)


class SwitchNet:
  """Stands in for an OpenCV net; every answer comes from one place or the other, never a mix."""

  def __init__(self, net, model, signs):
    self.net, self.model, self.signs = net, model, signs
    self.blob = None

  def __getattr__(self, name):
    return getattr(self.net, name)

  def setInput(self, blob):
    self.blob = blob

  def forward(self, names=None):
    outputs = self.signs.run(self.model, self.blob)
    if outputs is not None:
      return outputs['output0'] if names is None else [outputs[name] for name in names]
    self.net.setInput(self.blob)
    return self.net.forward() if names is None else self.net.forward(names)


class GpuSigns:
  def __init__(self, models: dict, gate: Gate, trial=None):
    self.models, self.gate, self.trial = models, gate, trial
    self.proven: set[str] = set()  # models that have answered in this process
    self.runs = self.stopped = 0
    self.slowest_piece_s = 0.
    self.reported = 0.

  def attach(self, core) -> None:
    """After the reader is made, and again after it swaps its nets (speed reading on or off)."""
    if core is None:
      return
    from openpilot.starpilot.speed_limits.vision.stop_signs import CapturedStopDetectorOutputs
    if not isinstance(core.net, CapturedStopDetectorOutputs):  # that one uses a smaller model of its own
      self._wrap(core.net, 'net', 'detector')
    self._wrap(core, 'classifier_net', 'classifier')
    self._wrap(core, 'night_net', 'night')
    self._wrap(core._speed_face_filter, 'net', 'identity')
    self._wrap(core._stop_face_filter, 'net', 'identity')

  def _wrap(self, owner, attribute: str, name: str) -> None:
    net = getattr(owner, attribute, None)
    if net is not None and not isinstance(net, SwitchNet):
      setattr(owner, attribute, SwitchNet(net, self.models[name], self))

  def run(self, model, blob):
    if not self.gate.open():
      return None
    try:
      if self.trial is not None and model.name not in self.proven:
        with self.trial:
          outputs = model.run(blob, self.gate.wait_turn)
        self.proven.add(model.name)
        if len(self.proven) == len(self.models):
          self.trial.clear()
      else:
        outputs = model.run(blob, self.gate.wait_turn)
    except gpu_models.GpuStopped:
      self.stopped += 1
      return None
    except Exception as error:
      self.gate.stop(f'{type(error).__name__}: {error}'[:200])
      return None
    self.runs += 1
    self.slowest_piece_s = max(self.slowest_piece_s, model.longest_piece_s)
    return outputs

  def end_look(self, seconds: float) -> None:
    if self.gate.open():
      self.gate.test.looks += 1
    now = time.monotonic()
    if now - self.reported >= 60. and self.runs + self.stopped:
      self.gate.event('vision.gpu_use', look_ms=round(1e3 * seconds), runs=self.runs, stopped=self.stopped,
                      slowest_piece_ms=round(1e3 * self.slowest_piece_s, 1), driving_ms=round(1e3 * self.gate.timing.model_s, 1))
      self.reported, self.runs, self.stopped, self.slowest_piece_s = now, 0, 0, 0.


def load(sm, event, store: Path = gpu_models.STORE, device: str = 'QCOM') -> GpuSigns | None:
  """None when there is nothing usable: not built, switched off, or it took the process down before."""
  if (store / 'off').exists():
    return None
  key = gpu_models.build_key()
  folder = store / key
  if not (folder / 'manifest.json').is_file():
    try:  # logs from the parked build do not reach a route, so tell it here
      error = (store / f'{key}.error').read_text()
    except OSError:
      error = 'not built yet'
    event('vision.gpu_build', ok=False, error=error[-1500:])
    return None
  manifest = json.loads((folder / 'manifest.json').read_text())
  event('vision.gpu_build', build_s=manifest['build_s'], **manifest['check'])
  if manifest['check']['ok'] is not True:
    return None
  trial = Trial(folder / 'died')
  if trial.count() >= 2:
    event('vision.gpu_off', reason='the sign process died while using it')
    return None
  try:
    with trial:
      gpu_models.activate(store, device)
      models = gpu_models.load_models(folder, device)
  except Exception as error:
    event('vision.gpu_off', reason=f'{type(error).__name__}: {error}'[:200])
    return None
  # nothing has run on the chip yet: the first run waits for the gate like every other
  return GpuSigns(models, Gate(sm, folder / 'parked_test.json', key, event, say=sign_check.say), trial)


def setup(store: Path = gpu_models.STORE, device: str = 'QCOM') -> dict | None:
  """The parked build. Gives up on a version after BUILD_TRIES failures."""
  if (store / 'off').exists():
    return None
  key = gpu_models.build_key()
  if (store / key / 'manifest.json').is_file():
    return None
  tries = store / f'{key}.tries'
  count = int(tries.read_text() or 0) if tries.is_file() else 0
  if count >= BUILD_TRIES:
    return None
  if store.is_dir():
    for old in store.iterdir():  # earlier versions, and a build the car start cut short
      if old.is_dir() and old.name != 'cache':
        shutil.rmtree(old, ignore_errors=True)
  sign_check.say('building', sign_check.BUILD_S)
  try:
    return gpu_models.build(store, device)
  except Exception as error:
    store.mkdir(mode=0o700, parents=True, exist_ok=True)
    (store / f'{key}.error').write_text(f'{type(error).__name__}: {error}'[-2000:])
    tries.write_text(str(count + 1))  # a build cut short by the car starting does not count
    raise


def test_needed(store: Path = gpu_models.STORE) -> bool:
  """Built and usable, but the test in Park has not passed yet."""
  key = gpu_models.build_key()
  folder = store / key
  try:
    usable = json.loads((folder / 'manifest.json').read_text())['check']['ok'] is True
  except (OSError, ValueError, KeyError, TypeError):
    return False
  return (usable and not (store / 'off').exists() and Trial(folder / 'died').count() < 2 and
          passed_test(folder / 'parked_test.json', key) is None)


def main() -> None:
  from openpilot.common.params import Params
  from openpilot.common.swaglog import cloudlog
  if not Params().get_bool('IsOffroad'):
    return
  os.nice(10)
  try:
    manifest = setup()
  except Exception:
    cloudlog.exception('vision sign models: GPU build failed')
    sign_check.say('')
    return
  sign_check.say('needed' if test_needed() else '')
  if manifest is not None:
    cloudlog.event('vision.gpu_build', build_s=manifest['build_s'], **manifest['check'])


if __name__ == '__main__':
  main()
