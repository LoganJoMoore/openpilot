"""The sign models compiled for the comma's graphics chip (tinygrad), next to the OpenCV ones on its processor.

build() runs parked, on the comma: the compiler needs the real chip. It writes one file per model and a manifest into
STORE. Runtime loads them in the sign process. The work is cut into short pieces (CHUNK_*), because the driving models
share the chip at the same hardware priority level: a piece that is running cannot be interrupted for them, so it has to
be short, and the caller picks the moment for each one (gpu_gate).

The tinygrad used is the pinned one the driving models load with (runtime_bridge); nothing in it is changed.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import time

import numpy as np

STORE = Path('/data/starpilot-sign-gpu')
BUILD_VERSION = 2
ASSETS = Path(__file__).resolve().parent / 'assets'
PRIORITY = 15  # the lowest there is; the driving models use 12 (launch_env.sh)
CHUNK_OPS = 60_000_000
CHUNK_KERNELS = 10
RUN_TIMEOUT_MS = 200
TIMED_RUNS = 5          # runs with one piece at a time, to learn what each piece takes
COMPILE_ENV = {'DEV': 'QCOM', 'IMAGE': '1', 'FLOAT16': '0', 'NOLOCALS': '1', 'JIT_BATCH_SIZE': '0', 'OPENPILOT_HACKS': '1',
               'PARALLEL': '0'}  # no helper processes: they would not have compile_with_hidden_masks()
CLASSIFIER_LOGITS = 'onnx_node!/model.10/linear/Gemm'  # OpenCV's name for the layer, then the model's own
CLASSIFIER_LOGITS_TENSOR = '/model.10/linear/Gemm_output_0'
# name: (file, input shape, {output as the callers name it: (onnx tensor or node, shape)})
MODELS = {
  'detector': ('traffic_signs_us_detector.onnx', (1, 3, 256, 256),
               {'output0': (1, 5, 1344), 'stop/output0': (1, 5, 4096), 'tiny/scores': (1, 1, 1024)}),
  'classifier': ('speed_limit_us_value_classifier.onnx', (1, 3, 128, 128),
                 {'output0': (1, 19), CLASSIFIER_LOGITS: (1, 19)}),
  'night': ('speed_limit_us_night_numbers.onnx', (1, 3, 128, 128), {'output0': (1, 19)}),
  'identity': ('traffic_sign_identity.onnx', (1, 3, 64, 64), {'speed_face_logit': (1, 1), 'stop_face_logit': (1, 1)}),
}


class BuildFailed(Exception):
  """One part of the build stopped; the message is the end of what it printed."""


class GpuStopped(Exception):
  """The caller's gate closed part way through a model: use the processor for this one."""


def _sha256(path: Path) -> str:
  with path.open('rb') as f:
    return hashlib.file_digest(f, 'sha256').hexdigest()


def build_key() -> str:
  """Changes with the models, the compiler, the settings above and the comma's system version."""
  from openpilot.starpilot.models.runtime_bridge.runtime import MANIFEST_SHA256
  try:
    system = Path('/VERSION').read_text().strip()
  except OSError:
    system = ''
  parts = [BUILD_VERSION, MANIFEST_SHA256, system, CHUNK_OPS, CHUNK_KERNELS, sorted(COMPILE_ENV.items()),
           [(name, _sha256(ASSETS / spec[0])) for name, spec in MODELS.items()]]
  return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def activate(store: Path, device: str = 'QCOM') -> None:
  """Select the pinned tinygrad for this process. Once, before anything imports tinygrad."""
  from openpilot.starpilot.models.runtime_bridge.bootstrap import LEGACY_REVISION, activate as select
  from openpilot.starpilot.models.runtime_bridge.runtime import BUNDLE, MANIFEST_SHA256
  os.environ.update(DEV=device, QCOM_PRIORITY=str(PRIORITY))
  select(BUNDLE, MANIFEST_SHA256, LEGACY_REVISION, 'monitoring', store / 'cache')


def chunked(sched_batches, estimate):
  """tinygrad puts a whole model in one submission; submit it in pieces of at most CHUNK_OPS / CHUNK_KERNELS."""
  def split(linear, profile):
    pieces, ops = [[]], 0
    for call in linear.src:
      cost = estimate(call)
      if pieces[-1] and (len(pieces[-1]) >= CHUNK_KERNELS or ops + cost > CHUNK_OPS):
        pieces.append([])
        ops = 0
      pieces[-1].append(call)
      ops += cost
    return linear.replace(src=tuple(s for piece in pieces if piece
                                    for s in sched_batches(linear.replace(src=tuple(piece)), profile).src))
  return split


def _call_ops(call) -> int:
  from tinygrad.engine.realize import estimate_uop
  try:
    return int(estimate_uop(call).simplify().ops)
  except (TypeError, ValueError, AttributeError):
    return CHUNK_OPS  # unknown: a piece of its own


def hide_masks(source: str) -> str:
  """The same program with every `x&15` written as `x&m15`, where m15 is 15 in a way the compiler cannot work out.

  A local id is at most 1023 on this chip, so its bits from 20 up are always 0.
  """
  mask = r'&(\d+)\)'
  numbers = sorted(set(re.findall(mask, source)), key=int)
  start = source.index('{') + 1
  names = ''.join(f'\n  int m{n} = {n} | (((int)get_local_id(0))>>20);' for n in numbers)
  return source[:start] + names + re.sub(mask, r'&m\1)', source[start:])


def compile_with_hidden_masks(compiler) -> None:
  """The comma's OpenCL compiler crashes on some valid programs with a constant mask, and builds others wrong."""
  original = compiler.compile

  def compile_program(self, source):
    return original(self, hide_masks(source))
  compiler.compile = compile_program


def compile_model(name: str, output: Path) -> None:
  """One model, in a process of its own that has activate()d."""
  from tinygrad import Device, Tensor, TinyJit
  from tinygrad.nn.onnx import OnnxRunner
  from tinygrad.runtime.support import hcq2
  from examples.openpilot.helpers import dump_pickle

  if Device.DEFAULT == 'QCOM':
    from tinygrad.runtime.support.compiler_qcom import QCOMCompiler
    compile_with_hidden_masks(QCOMCompiler)
  file, shape, outputs = MODELS[name]
  runner = OnnxRunner(ASSETS / file)
  source = next(iter(runner.graph_inputs))
  wanted = {}
  for key in outputs:
    if key == CLASSIFIER_LOGITS:  # inside the model: ask the runner for that layer's output too
      wanted[key] = CLASSIFIER_LOGITS_TENSOR
    else:
      wanted[key] = key
  runner.graph_outputs = tuple(wanted.values())

  image = Tensor(np.random.default_rng(1).random(shape, dtype=np.float32), device=Device.DEFAULT).realize()
  buffers = {key: Tensor(np.zeros(size, np.float32), device=Device.DEFAULT).realize() for key, size in outputs.items()}

  @TinyJit
  def run(image, out):
    result = runner({source: image})
    Tensor.realize(*(out[key].assign(result[wanted[key]].cast('float').reshape(out[key].shape)) for key in out))

  original = hcq2.sched_batches
  hcq2.sched_batches = chunked(original, _call_ops)
  try:
    for _ in range(3):
      run(image, buffers)
  finally:
    hcq2.sched_batches = original
  Device[Device.DEFAULT].synchronize()
  dump_pickle({'run': run}, output)


def prepared(piece, uops, variables):
  """What run_linear does for one piece, with everything that never changes looked up once: a third of the time to send it."""
  import array
  from tinygrad import Device
  from tinygrad.engine import realize

  uops = tuple(uops)

  def as_usual():
    realize.run_linear(piece, variables, input_uops=uops, jit=True)

  call = piece.src[0].without_after
  info, program = call.arg.aux, call.body
  if not isinstance(info, realize.HCQInfo) or len(info.device) != 1:
    return as_usual
  device = Device[info.device[0]]
  resolved = realize.resolve_params(call, uops)
  addresses = [resolved[i].buffer.ensure_allocated().get_buf(device.host) for i in program.arg.globals]
  runtime = realize.get_runtime(device.host, program)
  inputs = array.array('Q', [realize._resolve(u, uops).buffer.get_buf(dev) + offset for u, dev, offset in info.inputs])
  table = call.src[1 + info.table].buffer.host.view(fmt='Q') if info.inputs else None
  others = [(Device[host].pending, Device[dev], Device[dev].timeline.host.view(fmt='Q')) for host, dev in info.host_deps]

  def send():
    if table is not None:
      table[:] = inputs
    values = {**variables, **device.var_vals}
    global_size, local_size = program.arg.launch_dims(values)
    runtime(*addresses, global_size=global_size, local_size=local_size, vals=program.arg.vals(values))
    for pending, other, timeline in others:
      pending[other] = timeline[1]
  return send


class GpuModel:
  """One loaded model. Its buffers are fixed, so every run binds the same ones."""

  def __init__(self, name: str, path: Path, protection=None):
    from tinygrad import Device, Tensor
    from tinygrad.engine.jit import _prepare_jit_inputs
    from examples.openpilot.helpers import load_pickle

    self.name = name
    _, self.shape, outputs = MODELS[name]
    jit = load_pickle(path, out_of_band=True)['run']
    if protection is not None:
      from openpilot.starpilot.models.runtime_bridge.capture import protect_capture
      protect_capture(jit, protection)
    self.device = Device[Device.DEFAULT]
    self.host = np.zeros(self.shape, np.float32)
    self._host = Tensor(self.host, device='NPY')._buffer()
    self._image = Tensor(self.host, device=Device.DEFAULT).realize()
    self._out = {key: Tensor(np.zeros(size, np.float32), device=Device.DEFAULT).realize() for key, size in outputs.items()}
    self._uops, self._vars, names, info = _prepare_jit_inputs((self._image, self._out), {})
    captured = jit.captured
    if captured.expected_names != names or captured.expected_input_info != info:
      raise ValueError(f'Sign model does not fit its buffers: {name}')
    self.pieces = [captured.linear.replace(src=(call,)) for call in captured.linear.src]
    self.send = [prepared(piece, self._uops, self._vars) for piece in self.pieces]
    self.timed: list[list[float]] = []  # what each piece took in the first runs, one at a time
    self.piece_s: list[float] = []
    self.longest_piece_s = 0.

  def _send_from(self, first: int, free_s: float) -> int:
    """Sends the pieces that fit in free_s together, at least one. Returns the next piece to send."""
    until = time.monotonic() + free_s
    planned, piece = 0., first
    while piece == first or (piece < len(self.send) and self.piece_s and planned + self.piece_s[piece] <= free_s
                             and time.monotonic() + self.piece_s[piece] <= until):
      self.send[piece]()
      planned += self.piece_s[piece] if self.piece_s else 0.
      piece += 1
    return piece

  def run(self, blob: np.ndarray, wait_turn=None) -> dict[str, np.ndarray]:
    """wait_turn() returns when the chip is free and for how many seconds, or raises GpuStopped."""
    if blob.shape != self.shape or blob.dtype != np.float32:
      raise ValueError('Unexpected sign model input')
    self.host[:] = blob
    self._image._buffer().copy_from(self._host)
    self.longest_piece_s = 0.
    took, piece = [], 0
    while piece < len(self.send):
      free_s = 0. if wait_turn is None else wait_turn()
      began = time.monotonic()
      piece = self._send_from(piece, free_s)
      self.device.synchronize(RUN_TIMEOUT_MS)
      took.append(time.monotonic() - began)
      self.longest_piece_s = max(self.longest_piece_s, took[-1])
    if not self.piece_s:
      self.timed.append(took)
      if len(self.timed) == TIMED_RUNS:
        self.piece_s = [sorted(times)[TIMED_RUNS // 2] for times in zip(*self.timed, strict=True)]
    result = {key: value.numpy().astype(np.float32, copy=True) for key, value in self._out.items()}
    if not all(np.isfinite(value).all() for value in result.values()):
      raise ValueError(f'Sign model gave an invalid number: {self.name}')
    return result


def load_models(folder: Path, device: str = 'QCOM') -> dict[str, GpuModel]:
  """The process must have activate()d. Checks the files are the ones build() wrote."""
  manifest = json.loads((folder / 'manifest.json').read_text())
  protection = None
  if device == 'QCOM':
    from openpilot.starpilot.models.runtime_bridge import runtime
    from openpilot.starpilot.models.runtime_bridge.qcom import Protection
    runtime._verify_policy()
    protection = Protection(runtime._library('libbounded_wait.so'))
  models = {}
  for name in MODELS:
    path = folder / f'{name}.pkl'
    if _sha256(path) != manifest['files'][name]:
      raise ValueError(f'Sign model file changed: {name}')
    models[name] = GpuModel(name, path, protection)
  return models


def drawn_signs() -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
  """Road-like pictures and where the sign is. Not lifelike, but the models give strong, varied answers on them."""
  import cv2
  scenes = []
  for index, (w, number) in enumerate((w, number) for w in (80, 100) for number in ('25', '35', '45', '55', '65', '70')):
    x, y, h = 800 + 50 * (index % 6), 150 + 25 * (index % 6), int(w * 1.25)
    scene = np.full((760, 1344, 3), (150, 140, 125), np.uint8)
    scene[430:] = (75, 75, 75)
    cv2.rectangle(scene, (x + w // 2 - 2, y + h), (x + w // 2 + 2, 470), (90, 90, 90), -1)
    cv2.rectangle(scene, (x, y), (x + w, y + h), (235, 235, 235), -1)
    cv2.rectangle(scene, (x + 3, y + 3), (x + w - 4, y + h - 4), (25, 25, 25), max(1, w // 40))
    for text, middle, share, thick in (('SPEED', .16, .62, w // 40), ('LIMIT', .35, .55, w // 40), (number, .68, .72, w // 9)):
      thick = max(1, thick)
      scale = w * share / cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, thick)[0][0]
      size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0]
      cv2.putText(scene, text, (x + (w - size[0]) // 2, y + int(h * middle) + size[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                  (20, 20, 20), thick, cv2.LINE_AA)
    noise = np.random.default_rng(index).integers(0, 12, scene.shape, dtype=np.uint8)
    scenes.append((cv2.add(cv2.GaussianBlur(scene, (3, 3), 0), noise), (x, y, w, h)))
  return scenes


def compare(models: dict[str, GpuModel]) -> dict:
  """Both ways on the same pictures. 'ok' when every score and number agrees closely enough to give the same reading."""
  import cv2
  report: dict = {'ok': True}
  rng = np.random.default_rng(7)
  for name, (file, shape, outputs) in MODELS.items():
    net = cv2.dnn.readNetFromONNX(str(ASSETS / file))
    size = shape[2]
    worst_score = worst_box = 0.
    seen_signs = 0
    times, pieces = [], []
    pictures = [scene[:623, 604:] if name == 'detector' else scene[y - 5:y + h + 5, x - 5:x + w + 5]
                for scene, (x, y, w, h) in drawn_signs()]
    blobs = [cv2.dnn.blobFromImage(picture, 1 / 255., (size, size), swapRB=True) for picture in pictures]
    blobs.append(rng.random(shape, dtype=np.float32))
    for blob in blobs:
      net.setInput(blob)
      expected = dict(zip(outputs, net.forward(list(outputs)), strict=True))
      began = time.monotonic()
      actual = models[name].run(blob)
      times.append(time.monotonic() - began)
      pieces.append(models[name].longest_piece_s)
      for key in outputs:
        a, b = actual[key].reshape(expected[key].shape), expected[key]
        if name == 'detector' and a.shape[1] == 5:
          seen = b[0, 4] > .05  # a box only means something where there is a sign
          if seen.any():
            seen_signs += key == 'output0'
            worst_box = max(worst_box, float(np.abs(a[0, :4, seen] - b[0, :4, seen]).max()))
          a, b = a[0, 4], b[0, 4]
        elif key == CLASSIFIER_LOGITS or name == 'identity':
          a, b = 1 / (1 + np.exp(-a)), 1 / (1 + np.exp(-b))
        worst_score = max(worst_score, float(np.abs(a - b).max()))
    ok = worst_score <= .03 and worst_box <= 1.5 and (name != 'detector' or seen_signs >= 6)
    report['ok'] &= ok
    report[name] = {'ok': ok, 'score_diff': round(worst_score, 4), 'box_diff': round(worst_box, 3),
                    'ms': round(1e3 * float(np.median(times)), 1), 'longest_piece_ms': round(1e3 * float(np.median(pieces)), 2),
                    'pieces': len(models[name].pieces)}
  return report


def _run_part(command, **options) -> None:
  import subprocess
  done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', **options)
  if done.returncode:
    raise BuildFailed(f'{command[-1]} ended with {done.returncode}: {done.stdout[-1500:]}')


def build(store: Path = STORE, device: str = 'QCOM') -> dict:
  """Compile, load and check all models; returns the manifest. The parts run in processes of their own."""
  key = build_key()
  folder = store / key
  if (folder / 'manifest.json').is_file():
    return json.loads((folder / 'manifest.json').read_text())
  store.mkdir(mode=0o700, parents=True, exist_ok=True)
  env = os.environ | COMPILE_ENV | {'DEV': device, 'PYTHONDONTWRITEBYTECODE': '1'}
  began = time.monotonic()
  with tempfile.TemporaryDirectory(prefix='.build-', dir=store) as temporary:
    stage = Path(temporary) / key
    stage.mkdir()
    command = [sys.executable, '-m', 'openpilot.starpilot.speed_limits.vision.gpu_models', str(store), device, str(stage)]
    for name in MODELS:
      _run_part([*command, name], env=env, timeout=1800, cwd=temporary)
    manifest = {'key': key, 'device': device, 'files': {name: _sha256(stage / f'{name}.pkl') for name in MODELS}}
    (stage / 'manifest.json').write_text(json.dumps(manifest))
    _run_part([*command, 'check'], env=os.environ | {'PYTHONDONTWRITEBYTECODE': '1'}, timeout=600, cwd=temporary)
    manifest['check'] = json.loads((stage / 'check.json').read_text())
    manifest['build_s'] = round(time.monotonic() - began)
    (stage / 'manifest.json').write_text(json.dumps(manifest))
    stage.rename(folder)
  return manifest


def main(argv) -> None:
  store, device, stage, part = Path(argv[0]), argv[1], Path(argv[2]), argv[3]
  ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: never outlive the parked job into a drive
  activate(store, device)
  if part == 'check':
    (stage / 'check.json').write_text(json.dumps(compare(load_models(stage, device))))
  else:
    compile_model(part, stage / f'{part}.pkl')


if __name__ == '__main__':
  main(sys.argv[1:])
