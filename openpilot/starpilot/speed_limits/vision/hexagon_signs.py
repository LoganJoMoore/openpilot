"""Finds and reads signs on the comma's DSP, a processor nothing else uses while driving.

Nothing has to be switched on: when the DSP library is installed (dsp/README.md) the sign process uses it, with or without a
Jetson. When it is not installed, does not start, or does not answer in time, signs are read as before.

The library runs in a helper process of its own (dsp/sign_dsp.c), because opening it can hang.
"""
from __future__ import annotations

import fcntl
import hashlib
import os
from pathlib import Path
import select
import struct
import subprocess
import time

import numpy as np

FOLDER = Path('/data/starpilot-sign-dsp')
PARTS = ('sign_dsp', 'libcdsp_default_listener.so', 'libcdsprpc.so', 'libhexagon_nn_skel_v65.so')
ASSETS = Path(__file__).resolve().parent / 'assets'
MODELS = {  # both turned by 180 degrees: then the library pads pictures the way ours were trained
  'dsp_sign_finder.hxn': 'dfed6e6a3e2dfe477bc4196c8f335f7d8d124637ca7a5123bad6009ba5565cf9',
  'dsp_sign_reader.hxn': 'a79d9ccbcec15ab46e9052aa27c92f5bf881a6e4f6e371ce7a1c5c6378ebfad9',
  'dsp_sign_finder.npz': '1d3571b1ea02b1e2e9543087171b0474d4f64fec36be78aa2809f2aec9f02c0d',
}
START_S = 10.   # takes 1 s
ANSWER_S = .5   # takes 13 ms a picture, 81 ms at worst
RETRY_S = 30.
STARTS = 3      # in one drive
FINDER, READER = 0, 1
FINDER_SIZE = 256
READER_WIDTH, READER_HEIGHT = 112, 192
MAX_PICTURES = 16
PIPE_BYTES = 1 << 20
STOP_WORTH_CHECKING = 0.  # score before the sigmoid; the threshold is .6


class DspStopped(Exception):
  """The DSP did not answer; read this picture the usual way."""


def sigmoid(x):
  return 1. / (1. + np.exp(-x))


def softmax(x):
  x = np.exp(x - x.max(-1, keepdims=True))
  return x / x.sum(-1, keepdims=True)


class Helper:
  """The connection to sign_dsp. start() returns at once; ready() says when it can be used."""

  def __init__(self, folder: Path = FOLDER, event=lambda name, **values: None, command: list[str] | None = None):
    self.folder, self.event, self.command = folder, event, command
    self.process: subprocess.Popen | None = None
    self.sizes: tuple[int, int] | None = None
    self.starts = 0
    self.began = self.stopped_at = 0.
    self.runs = 0
    self.slowest_ms = 0.
    self.reported = 0.
    self.hello = b''

  def installed(self) -> bool:
    return self.command is not None or (all((self.folder / part).is_file() for part in PARTS) and not (self.folder / 'off').exists())

  def start(self) -> None:
    command = self.command or [str(self.folder / 'sign_dsp'), str(ASSETS / 'dsp_sign_finder.hxn'), str(ASSETS / 'dsp_sign_reader.hxn')]
    environment = {**os.environ, 'LD_LIBRARY_PATH': str(self.folder), 'ADSP_LIBRARY_PATH': f'{self.folder};/;/dsp/cdsp'}
    self.starts += 1
    self.began, self.hello, self.sizes = time.monotonic(), b'', None
    try:
      self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      env=environment, bufsize=0)
      for pipe in (self.process.stdin, self.process.stdout):
        assert pipe is not None
        os.set_blocking(pipe.fileno(), False)
        try:
          fcntl.fcntl(pipe.fileno(), fcntl.F_SETPIPE_SZ, PIPE_BYTES)
        except (AttributeError, OSError):
          pass
    except OSError as error:
      self.stop(f'{type(error).__name__}: {error}')

  def ready(self) -> bool:
    """Also starts it, and starts it again after a failure. Never waits."""
    if self.sizes is not None:
      return True
    now = time.monotonic()
    if self.process is None:
      if self.starts < STARTS and (not self.starts or now - self.stopped_at >= RETRY_S) and self.installed():
        self.start()
      return False
    try:
      self.hello += self._receive(12 - len(self.hello), now, some=True)
    except DspStopped as error:
      self.stop(str(error))
      return False
    if len(self.hello) == 12:
      if self.hello[:4] != b'DSP1':
        self.stop('unknown helper')
        return False
      self.sizes = struct.unpack('<2I', self.hello[4:])
      self.event('vision.dsp', ready=True, start_ms=round(1e3 * (now - self.began)), starts=self.starts)
      return True
    if now - self.began > START_S:
      self.stop('did not start')
    return False

  def stop(self, reason: str = '') -> None:
    process, self.process, self.sizes = self.process, None, None
    self.stopped_at = time.monotonic()
    if process is not None:
      for pipe in (process.stdin, process.stdout):
        if pipe is not None:
          try:
            pipe.close()
          except OSError:
            pass
      process.kill()
      try:
        process.wait(.2)
      except subprocess.TimeoutExpired:  # stuck in the driver; it goes when the driver lets it
        pass
    if reason:
      self.event('vision.dsp', ready=False, reason=reason[:200], starts=self.starts)

  def _receive(self, count: int, deadline: float, some: bool = False) -> bytes:
    assert self.process is not None and self.process.stdout is not None
    pipe, parts = self.process.stdout.fileno(), []
    while count:
      if not select.select([pipe], [], [], max(0., deadline - time.monotonic()))[0]:
        if some:
          break
        raise DspStopped('no answer in time')
      try:
        part = os.read(pipe, count)
      except BlockingIOError:
        continue
      if not part:
        raise DspStopped('helper ended')
      parts.append(part)
      count -= len(part)
    return b''.join(parts)

  def _send(self, data: bytes, deadline: float) -> None:
    assert self.process is not None and self.process.stdin is not None
    pipe, view = self.process.stdin.fileno(), memoryview(data)
    while view:
      if not select.select([], [pipe], [], max(0., deadline - time.monotonic()))[1]:
        raise DspStopped('takes no picture')
      try:
        view = view[os.write(pipe, view):]
      except BlockingIOError:
        continue
      except OSError as error:
        raise DspStopped('helper ended') from error

  def run(self, model: int, pictures: np.ndarray) -> np.ndarray:
    """uint8 pictures (number, height, width, RGB) -> the raw bytes of each answer."""
    if self.sizes is None:
      raise DspStopped('not ready')
    if not 1 <= len(pictures) <= MAX_PICTURES or pictures.dtype != np.uint8:
      raise ValueError('Invalid pictures for the DSP')
    deadline = time.monotonic() + ANSWER_S
    try:
      self._send(struct.pack('<2I', model, len(pictures)) + pictures[:, ::-1, ::-1].tobytes(), deadline)
      count, took_ms = struct.unpack('<If', self._receive(8, deadline))
      if count != len(pictures):
        raise DspStopped('wrong answer')
      answer = np.frombuffer(self._receive(count * self.sizes[model], deadline), np.uint8).reshape(count, -1)
    except DspStopped as error:
      self.stop(str(error))
      raise
    self.runs += count
    self.slowest_ms = max(self.slowest_ms, took_ms / count)
    return answer

  def report(self, look_s: float) -> None:
    now = time.monotonic()
    if now - self.reported >= 60. and self.runs:
      self.event('vision.dsp_use', look_ms=round(1e3 * look_s), runs=self.runs, slowest_ms=round(self.slowest_ms, 1))
      self.reported, self.runs, self.slowest_ms = now, 0, 0.


def _grid(sides) -> np.ndarray:
  return np.concatenate([np.stack(np.meshgrid(np.arange(n) + .5, np.arange(n) + .5)).reshape(2, -1) for n in sides], 1).astype(np.float32)


def _boxes(distances: np.ndarray, centers: np.ndarray, strides) -> np.ndarray:
  """Distances to the left, top, right and bottom edge -> center x, y, width, height."""
  first, last = centers - distances[:2], centers + distances[2:]
  return np.concatenate(((first + last) / 2, last - first)) * strides


def _conv3(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, single: bool) -> np.ndarray:
  """A 3x3 layer on channels x height x width; single: every channel on its own."""
  padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
  near = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), (1, 2))
  if single:
    return np.einsum('chwij,cij->chw', near, weight[:, 0], optimize=True) + bias[:, None, None]
  height, width = x.shape[1:]
  flat = near.transpose(1, 2, 0, 3, 4).reshape(height * width, -1)
  return (flat @ weight.reshape(len(weight), -1).T + bias).T.reshape(-1, height, width)


def _hard_swish(x):
  return x * np.clip(x / 6 + .5, 0, 1)


class SignDsp:
  """What the two models on the DSP say, in the shape the rest of the sign code knows."""

  def __init__(self, helper: Helper):
    for name, digest in MODELS.items():
      if hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f'Vision model identity mismatch: {name}')
    self.helper = helper
    with np.load(ASSETS / 'dsp_sign_finder.npz') as data:
      self.parts = {name: data[name] for name in data.files}
    self.reader_step, self.reader_zero = struct.unpack('<2f', (ASSETS / 'dsp_sign_reader.hxn').read_bytes()[4:12])
    self.centers, self.strides = _grid((32, 16, 8)), np.repeat(np.float32((8, 16, 32)), (1024, 256, 64))
    self.stop_centers = _grid((64,))
    self.numbers = sum(int(np.prod(shape)) for shape in self.parts['shape'])

  def ready(self) -> bool:
    return self.helper.ready()

  def _find(self, pictures: np.ndarray) -> np.ndarray:
    answers = self.helper.run(FINDER, pictures)
    if answers.shape[1] != self.numbers:
      self.helper.stop('unknown finder answer')
      raise DspStopped('unknown finder answer')
    return answers

  def find(self, pictures: np.ndarray) -> list[dict[str, np.ndarray]]:
    """Letterboxed 256 x 256 RGB pictures -> the finder's outputs, named as in the ONNX file."""
    return [self._decode(answer, picture) for answer, picture in zip(self._find(pictures), pictures, strict=True)]

  def find_speed(self, pictures: np.ndarray, confidence: float) -> list[np.ndarray]:
    """Only the speed signs at least this sure: the columns of 'output0' that find() would give for them."""
    return [self._decode_speed(answer, confidence) for answer in self._find(pictures)]

  def _decode_speed(self, answer: np.ndarray, confidence: float) -> np.ndarray:
    logit = np.log(confidence / (1 - confidence))
    sizes = np.prod(self.parts['shape'], 1)
    ends, steps, zeros = np.cumsum(sizes), self.parts['step'], self.parts['zero']
    found, first = [], 0
    for layer in range(3):
      count, scores = int(sizes[layer + 3]), answer[ends[layer + 2]:ends[layer + 3]][::-1]
      at = np.flatnonzero(scores >= (logit / steps[layer + 3] + zeros[layer + 3]))
      if len(at):
        raw = answer[ends[layer] - sizes[layer]:ends[layer]].reshape(count, 4)[::-1][at]
        boxes = _boxes((raw.T.astype(np.float32) - zeros[layer]) * steps[layer], self.centers[:, first + at], self.strides[first + at])
        found.append(np.concatenate((boxes, sigmoid((scores[None, at].astype(np.float32) - zeros[layer + 3]) * steps[layer + 3]))))
      first += count
    return np.concatenate(found, 1)[None] if found else np.zeros((1, 5, 0), np.float32)

  def _decode(self, answer: np.ndarray, picture: np.ndarray) -> dict[str, np.ndarray]:
    layers, at = [], 0
    for (h, w, c), step, zero in zip(self.parts['shape'], self.parts['step'], self.parts['zero'], strict=True):
      raw = answer[at:at + h * w * c].reshape(h, w, c)[::-1, ::-1]
      layers.append((raw.reshape(-1, c).T.astype(np.float32) - zero) * step)
      at += h * w * c
    boxes = _boxes(np.concatenate(layers[:3], 1), self.centers, self.strides)
    speed = np.concatenate((boxes, sigmoid(np.concatenate(layers[3:6], 1))))
    stop_logits = layers[7]
    if stop_logits.max() > STOP_WORTH_CHECKING:
      stop_logits = stop_logits - self._stop_doubt(picture)
    stops = np.concatenate((_boxes(layers[6], self.stop_centers, 4), sigmoid(stop_logits)))
    return {'output0': speed[None].astype(np.float32), 'stop/output0': stops[None].astype(np.float32),
            'tiny/scores': sigmoid(layers[8])[None].astype(np.float32)}

  def _stop_doubt(self, picture: np.ndarray) -> np.ndarray:
    """The finder's small second branch on the picture itself, which lowers the score of red things that are no STOP sign."""
    p = self.parts
    x = (picture.reshape(64, 4, 64, 4, 3).mean((1, 3), dtype=np.float32) / 255).transpose(2, 0, 1)
    x = _hard_swish(_conv3(x, p['conv_weight'], p['conv_bias'], False))
    x = _hard_swish(_conv3(x, p['depth_weight'], p['depth_bias'], True))
    x = np.tensordot(p['output_weight'][0, :, 0, 0], x, 1) + p['output_bias'][0]
    return np.logaddexp(0, x).reshape(1, -1)

  def read(self, pictures: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """192 x 112 RGB pictures -> the certainty of each kind of sign, and of each number."""
    scores = (self.helper.run(READER, pictures)[:, :21].astype(np.float32) - self.reader_zero) * self.reader_step
    return softmax(scores[:, :6]), softmax(scores[:, 6:])


class DspNet:
  """Stands in for the finder's net: the DSP answers, or the net it stands in for."""

  def __init__(self, net, dsp: SignDsp):
    self.net, self.dsp = net, dsp
    self.blob = None

  def __getattr__(self, name):
    return getattr(self.net, name)

  def setInput(self, blob):
    self.blob = blob

  def forward(self, names=None):
    if self.dsp.helper.sizes is not None and self.blob is not None:
      try:
        picture = np.rint(self.blob[0].transpose(1, 2, 0) * 255).astype(np.uint8)
        outputs = self.dsp.find(picture[None])[0]
        return outputs['output0'] if names is None else [outputs[name] for name in names]
      except DspStopped:
        pass
    self.net.setInput(self.blob)
    return self.net.forward() if names is None else self.net.forward(names)


def attach(core, dsp: SignDsp | None) -> None:
  """After the reader is made, and again after it swaps its nets (speed reading on or off)."""
  if core is None or dsp is None:
    return
  from openpilot.starpilot.speed_limits.vision.stop_signs import CapturedStopDetectorOutputs
  core.dsp = dsp
  if not isinstance(core.net, CapturedStopDetectorOutputs) and not isinstance(core.net.net, DspNet):  # that one is a smaller model
    core.net.net = DspNet(core.net.net, dsp)


def load(event) -> SignDsp | None:
  helper = Helper(event=event)
  if not helper.installed():
    return None
  dsp = SignDsp(helper)
  dsp.ready()  # starts it
  return dsp
