"""The DSP connection against a stand-in helper: answers, silence, crashes, and falling back."""

import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.starpilot.speed_limits.vision import hexagon_signs as D

STAND_IN = r'''
import struct, sys, time
mode = sys.argv[1]
out, into = sys.stdout.buffer, sys.stdin.buffer
if mode == 'silent': time.sleep(60)
if mode == 'dies': sys.exit(3)
out.write((b'DSP1' if mode != 'other' else b'NOPE') + struct.pack('<2I', 28224, 21)); out.flush()
runs = 0
while True:
  head = into.read(8)
  if len(head) < 8: break
  model, count = struct.unpack('<2I', head)
  data = into.read(count * (256 * 256 * 3 if model == 0 else 192 * 112 * 3))
  runs += 1
  if mode == 'hangs': time.sleep(60)
  if mode == 'crashes': sys.exit(1)
  out.write(struct.pack('<If', count, 12.5))
  out.write((bytes([data[0]]) * (28224 if model == 0 else 21)) * count); out.flush()
'''


class HelperTest(unittest.TestCase):
  def setUp(self):
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.folder = Path(folder.name)
    (self.folder / 'stand_in.py').write_text(STAND_IN)
    self.events = []

  def helper(self, mode):
    helper = D.Helper(self.folder, lambda name, **values: self.events.append(values), [sys.executable, str(self.folder / 'stand_in.py'), mode])
    self.addCleanup(helper.stop)
    return helper

  def started(self, mode):
    helper = self.helper(mode)
    end = time.monotonic() + 10
    while not helper.ready() and time.monotonic() < end:
      time.sleep(.01)
    self.assertTrue(helper.ready())
    return helper

  def test_pictures_are_turned_and_answers_split(self):
    helper = self.started('works')
    pictures = np.zeros((2, 256, 256, 3), np.uint8)
    pictures[:, -1, -1] = 7  # turned by 180 degrees this is the first pixel
    answer = helper.run(D.FINDER, pictures)
    self.assertEqual(answer.shape, (2, 28224))
    self.assertTrue((answer == 7).all())
    self.assertEqual(helper.run(D.READER, np.zeros((6, 192, 112, 3), np.uint8)).shape, (6, 21))

  def test_nothing_waits_for_a_helper_that_does_not_start(self):
    helper = self.helper('silent')
    began = time.monotonic()
    self.assertFalse(helper.ready())
    self.assertFalse(helper.ready())
    self.assertLess(time.monotonic() - began, .5)
    process = helper.process
    with patch.object(D, 'START_S', 0.):
      self.assertFalse(helper.ready())
    self.assertIsNone(helper.process)
    self.assertIsNotNone(process.wait(5))
    self.assertEqual(self.events[-1]['reason'], 'did not start')

  def test_silence_and_crashes_stop_it(self):
    for mode in ('hangs', 'crashes'):
      with self.subTest(mode=mode), patch.object(D, 'ANSWER_S', .3):
        helper = self.started(mode)
        with self.assertRaises(D.DspStopped):
          helper.run(D.FINDER, np.zeros((1, 256, 256, 3), np.uint8))
        self.assertIsNone(helper.sizes)
        self.assertFalse(helper.ready())  # not again at once
        with self.assertRaises(D.DspStopped):
          helper.run(D.FINDER, np.zeros((1, 256, 256, 3), np.uint8))

  def test_only_a_few_starts_in_one_drive(self):
    helper = self.helper('dies')
    with patch.object(D, 'RETRY_S', 0.):
      end = time.monotonic() + 10
      while (helper.starts < D.STARTS or helper.process is not None) and time.monotonic() < end:
        helper.ready()
        time.sleep(.01)
      for _ in range(5):
        self.assertFalse(helper.ready())
    self.assertEqual(helper.starts, D.STARTS)

  def test_an_unknown_helper_is_not_used(self):
    helper = self.helper('other')
    end = time.monotonic() + 10
    while not self.events and time.monotonic() < end:
      self.assertFalse(helper.ready())
      time.sleep(.01)
    self.assertEqual(self.events[0]['reason'], 'unknown helper')

  def test_not_installed_means_no_dsp(self):
    self.assertFalse(D.Helper(self.folder).installed())
    with patch.object(D, 'FOLDER', self.folder):
      self.assertIsNone(D.load(lambda *a, **k: None))
    for part in D.PARTS:
      (self.folder / part).touch()
    self.assertTrue(D.Helper(self.folder).installed())
    (self.folder / 'off').touch()
    self.assertFalse(D.Helper(self.folder).installed())


class AnswerTest(unittest.TestCase):
  def setUp(self):
    self.dsp = D.SignDsp(D.Helper(Path(os.devnull)))

  def layer_bytes(self, layers):
    p, parts = self.dsp.parts, []
    for shape, step, zero, layer in zip(p['shape'], p['step'], p['zero'], layers, strict=True):
      h, w, c = shape
      raw = np.clip(np.rint(layer.T.reshape(h, w, c) / step + zero), 0, 255).astype(np.uint8)
      parts.append(raw[::-1, ::-1].ravel())
    return np.concatenate(parts)

  def test_a_sign_comes_out_where_it_was(self):
    layers = [np.full((c, h * w), -12. if c == 1 else 1., np.float32) for h, w, c in self.dsp.parts['shape']]
    layers[0][:, 5 * 32 + 7] = 1, 2, 1, 2  # left, top, right, bottom in steps of 8 pixels
    layers[3][0, 5 * 32 + 7] = 2.
    out = self.dsp._decode(self.layer_bytes(layers), np.zeros((256, 256, 3), np.uint8))
    self.assertEqual([out[k].shape for k in ('output0', 'stop/output0', 'tiny/scores')], [(1, 5, 1344), (1, 5, 4096), (1, 1, 1024)])
    self.assertTrue(all(v.dtype == np.float32 for v in out.values()))
    self.assertEqual(int(out['output0'][0, 4].argmax()), 5 * 32 + 7)
    np.testing.assert_allclose(out['output0'][0, :4, 5 * 32 + 7], (60, 44, 16, 32), atol=.4)
    self.assertAlmostEqual(float(out['output0'][0, 4].max()), .881, delta=.01)

  def test_only_the_sure_signs_are_worked_out_and_are_the_same(self):
    answer = np.random.default_rng(1).integers(0, 256, (1, 28224)).astype(np.uint8)
    whole = self.dsp._decode(answer[0], np.zeros((256, 256, 3), np.uint8))['output0']
    for confidence in (.06, .5, .9999999):
      with patch.object(self.dsp.helper, 'run', return_value=answer):
        sure = self.dsp.find_speed(np.zeros((1, 256, 256, 3), np.uint8), confidence)[0]
      np.testing.assert_allclose(sure, whole[:, :, whole[0, 4] >= confidence], atol=1e-4)

  def test_wrong_size_stops_the_dsp(self):
    with patch.object(self.dsp.helper, 'run', return_value=np.zeros((1, 5), np.uint8)), self.assertRaises(D.DspStopped):
      self.dsp.find(np.zeros((1, 256, 256, 3), np.uint8))


if __name__ == '__main__':
  unittest.main()
