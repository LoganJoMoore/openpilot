"""The rules for using the graphics chip, with a made-up car, Jetson and clock."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from openpilot.starpilot.speed_limits.vision import gpu_models, gpu_signs, sign_check
from openpilot.starpilot.speed_limits.vision.gpu_gate import FRAME_S, MARGIN_S, PREPARE_S, Gate


class Car:
  """20 Hz frames: the driving answer comes model_s after the frame starts. The cabin camera is half a frame
  behind, so driver monitoring runs from 31 to 46 ms (measured on route 36)."""

  def __init__(self):
    self.now = 100.
    self.big, self.model_s, self.slower_with_work, self.silent = True, .024, 0., False
    self.monitor_slower_with_work, self.every = 0., 1
    self.monitor_from, self.monitor_silent = .031, False
    self.working = lambda: False
    self.gear, self.speed = 'park', 0.
    services = ('drivingModelData', 'driverStateV2', 'carState')
    self.seen, self.valid = dict.fromkeys(services, False), dict.fromkeys(services, True)
    self.logMonoTime = dict.fromkeys(services, 0)
    self.data = {}

  def clock(self):
    return self.now

  def sleep(self, seconds):
    self.now += seconds

  def start_of_frame(self):
    return self.now - self.now % FRAME_S

  def __getitem__(self, name):
    return self.data[name]

  def update(self, _):
    self.data['carState'] = SimpleNamespace(gearShifter=self.gear, vEgo=self.speed)
    self.seen['carState'] = True
    if self.silent:
      return
    took = self.model_s + (self.slower_with_work if self.working() else 0.)
    monitor_took = .015 + (self.monitor_slower_with_work if self.working() and round(self.now / FRAME_S) % self.every == 0 else 0.)
    for name, after in (('drivingModelData', took), ('driverStateV2', self.monitor_from + .015)):
      if name == 'driverStateV2' and self.monitor_silent:
        continue
      stamp = self.start_of_frame() + after
      while stamp > self.now:
        stamp -= FRAME_S
      self.logMonoTime[name] = int(stamp * 1e9)
      self.seen[name] = True
    self.data['drivingModelData'] = SimpleNamespace(big=self.big, modelExecutionTime=took, frameDropPerc=0.)
    self.data['driverStateV2'] = SimpleNamespace(modelExecutionTime=monitor_took)


class GateTest(unittest.TestCase):
  def setUp(self):
    folder = TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.path = Path(folder.name) / 'parked_test.json'
    self.car, self.events = Car(), []
    self.gate = self.make()

  def make(self):
    gate = Gate(self.car, self.path, 'key', lambda name, **k: self.events.append((name, k)), self.car.clock, self.car.sleep)
    self.car.working = lambda: gate.test.working
    return gate

  def frames(self, seconds, gate=None):
    gate = gate or self.gate
    for _ in range(round(seconds / FRAME_S)):
      gate.update()
      if gate.open():
        gate.test.looks += 1
      self.car.now += FRAME_S

  def passed(self):
    self.frames(82)
    self.assertTrue(self.gate.passed)
    return self.gate

  def test_not_used_before_the_parked_test(self):
    self.car.gear, self.car.speed = 'drive', 20.
    self.frames(200)
    self.assertFalse(self.gate.open())
    self.assertFalse(self.path.exists())

  def test_parked_test_passes_and_is_remembered(self):
    self.passed()
    self.car.gear, self.car.speed = 'drive', 20.
    self.frames(1)
    self.assertTrue(self.gate.open())
    self.assertTrue(self.make().passed)
    self.assertIsNone(Gate(self.car, self.path, 'another version').passed)

  def test_parked_test_fails_when_driving_gets_slower(self):
    self.car.slower_with_work = .005
    self.frames(82)
    self.assertFalse(self.gate.open())
    self.assertFalse(json.loads(self.path.read_text())['ok'])
    self.frames(100)  # once a drive
    self.assertEqual(len(self.events), 1)
    self.assertIsNone(self.make().passed)

  def test_driver_monitoring_may_sometimes_be_slower_but_never_late(self):
    for slower, every, passes in ((.012, 15, True), (.024, 15, False), (.004, 1, False)):  # the first: routes 33 and 34
      with self.subTest(slower=slower, every=every):
        self.car.monitor_slower_with_work, self.car.every = slower, every
        self.gate = self.make()
        self.frames(82)
        self.assertEqual(self.gate.passed is not None, passes)
        self.path.unlink()

  def told(self, seconds):
    self.gate.say = Mock()
    self.frames(seconds)
    return [(call.args[0], round(call.args[1])) for call in self.gate.say.call_args_list]

  def test_the_screen_counts_down_in_park(self):
    self.car.big = False
    self.assertEqual({phase for phase, _ in self.told(3)}, {'waiting'})
    self.car.big = True
    told = self.told(83)
    self.assertEqual(told[0], ('testing', 80))
    self.assertEqual([left for phase, left in told if phase == 'testing'], sorted((left for phase, left in told[:-1]), reverse=True))
    self.assertEqual(told[-1], ('passed', 0))
    self.assertEqual(self.told(30), [])
    self.assertEqual(self.make().passed is not None, True)

  def test_the_screen_is_cleared_when_driving_off_or_without_a_jetson(self):
    self.assertEqual(self.told(10)[0][0], 'testing')
    self.car.gear = 'drive'
    self.assertEqual(self.told(5), [('', 0)])
    self.car.gear, self.car.big = 'park', False
    self.assertEqual([phase for phase, _ in self.told(200)][-1], '')

  def test_the_screen_tells_when_the_test_did_not_pass(self):
    self.car.slower_with_work = .005
    self.assertEqual(self.told(82)[-1][0], 'failed')
    self.gate = self.make()
    self.frames(30)
    self.gate.say = Mock()
    self.gate.stop('chip error')
    self.gate.say.assert_called_once_with('failed', 0.)

  def test_driving_off_starts_the_parked_test_over(self):
    self.frames(50)
    self.assertTrue(self.gate.test.turn >= 1)
    self.car.gear = 'drive'
    self.frames(1)
    self.assertFalse(self.gate.open())
    self.assertEqual(self.gate.test.turn, -1)

  def test_closes_when_the_jetson_stops_or_goes_quiet(self):
    self.passed()
    self.car.big = False
    self.frames(.1)
    self.assertFalse(self.gate.open())
    self.car.big = True
    self.frames(.1)
    self.assertTrue(self.gate.open())
    self.car.silent = True
    self.frames(.2)
    self.assertFalse(self.gate.open())
    with self.assertRaises(gpu_models.GpuStopped):
      self.gate.wait_turn()

  def test_reads_the_news_before_deciding_the_jetson_is_gone(self):
    self.passed()
    self.gate.update()
    self.car.now += .3  # cutting plates out of the picture took a while, and nobody read the messages
    self.assertTrue(self.gate.open())

  def test_a_slow_look_stays_on_the_chip(self):
    self.passed()
    self.gate.begin_look()
    self.car.now += .8
    self.gate.wait_turn()
    self.car.now += .8
    with self.assertRaises(gpu_models.GpuStopped):
      self.gate.wait_turn()

  def test_slower_on_the_road_turns_it_off_until_the_next_parked_test(self):
    self.passed()
    self.car.gear, self.car.model_s = 'drive', .034
    self.frames(12)
    self.assertFalse(self.gate.open())
    self.assertIn('slower', self.gate.off_reason)
    self.assertIsNone(self.make().passed)

  def test_sign_work_stays_out_of_the_way_of_both_driving_models(self):
    self.passed()
    for model_s, monitor_from in ((.018, .031), (.024, .031), (.029, .031), (.024, .006), (.024, .02), (.024, .045)):
      self.car.model_s, self.car.monitor_from = model_s, monitor_from
      self.car.now += .2
      starts = []
      for _ in range(300):
        self.gate.begin_look()
        free = self.gate.wait_turn()
        since_start = self.car.now % FRAME_S
        since_monitor = (self.car.now - monitor_from) % FRAME_S
        with self.subTest(model_s=model_s, monitor_from=monitor_from, since_start=since_start):
          self.assertGreater(since_start, PREPARE_S - 1e-6)
          self.assertGreater(since_monitor, .015 - 1e-6)  # it is done
          self.assertGreaterEqual(free, MARGIN_S - .002 - 1e-6)
          self.assertLess(since_start + free, FRAME_S)
          self.assertLess(since_monitor + free, FRAME_S)
        starts.append(since_start)
        self.car.now += .0023
      self.assertGreater(max(starts) - min(starts), .009)

  def test_waits_for_a_late_driver_monitoring_answer(self):
    self.passed()
    self.gate.update()
    began = self.gate.timing.monitor_began
    self.assertEqual(self.gate.timing.quiet(began + FRAME_S + .028)[1], 0.)  # nothing said yet: still running
    self.assertGreater(self.gate.timing.quiet(began + FRAME_S + .028)[0], 0.)

  def test_closes_without_driver_monitoring(self):
    self.passed()
    self.assertTrue(self.gate.open())
    self.car.monitor_silent = True
    self.frames(.2)
    self.assertFalse(self.gate.open())


class PiecesTest(unittest.TestCase):
  def model(self, seconds):
    model = gpu_models.GpuModel.__new__(gpu_models.GpuModel)
    self.sent, self.now = [], 0.
    model.send = [lambda i=i: self.sent.append(i) for i in range(len(seconds))]
    model.piece_s = list(seconds)
    return model

  def test_pieces_that_fit_go_together(self):
    with patch.object(gpu_models.time, 'monotonic', side_effect=lambda: self.now):
      model = self.model([.002, .003, .004, .010])
      self.assertEqual(model._send_from(0, .0055), 2)
      self.assertEqual(model._send_from(2, .0055), 3)
      self.assertEqual(model._send_from(3, .0055), 4)  # one always goes, or it would never end
      self.assertEqual(self.sent, [0, 1, 2, 3])
      model.piece_s = []  # not timed yet
      self.assertEqual(model._send_from(0, 1.), 1)

  def test_stops_sending_when_sending_itself_took_the_time(self):
    model = self.model([.002] * 4)

    def slow():
      self.now += .004
    model.send = [slow] * 4
    with patch.object(gpu_models.time, 'monotonic', side_effect=lambda: self.now):
      self.assertEqual(model._send_from(0, .009), 2)


class SwitchTest(unittest.TestCase):
  def setUp(self):
    self.gate = Mock()
    self.gate.open.return_value = True
    self.model = Mock(longest_piece_s=.001)
    self.model.run.return_value = {'output0': np.ones(3), 'other': np.zeros(2)}
    self.signs = gpu_signs.GpuSigns({'detector': self.model}, self.gate)
    self.cpu = Mock()
    self.cpu.forward.return_value = 'cpu'
    self.net = gpu_signs.SwitchNet(self.cpu, self.model, self.signs)
    self.net.setInput('picture')

  def test_answers_like_the_opencv_net(self):
    np.testing.assert_array_equal(self.net.forward(), np.ones(3))
    self.assertEqual([len(v) for v in self.net.forward(['other', 'output0'])], [2, 3])
    self.cpu.forward.assert_not_called()
    self.net.getLayerId('x')
    self.cpu.getLayerId.assert_called_once_with('x')

  def test_processor_when_closed_or_stopped_part_way(self):
    self.gate.open.return_value = False
    self.assertEqual(self.net.forward(), 'cpu')
    self.model.run.assert_not_called()
    self.gate.open.return_value = True
    self.model.run.side_effect = gpu_models.GpuStopped
    self.assertEqual(self.net.forward(['a']), 'cpu')
    self.cpu.setInput.assert_called_with('picture')
    self.gate.stop.assert_not_called()

  def test_an_error_turns_it_off_and_still_answers(self):
    self.model.run.side_effect = RuntimeError('hang')
    self.assertEqual(self.net.forward(), 'cpu')
    self.assertIn('hang', self.gate.stop.call_args.args[0])


class LoadTest(unittest.TestCase):
  def setUp(self):
    folder = TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.store = Path(folder.name)
    for patcher in (patch.object(gpu_models, 'build_key', return_value='key'), patch.object(gpu_models, 'activate')):
      patcher.start()
      self.addCleanup(patcher.stop)

  def built(self, ok=True):
    (self.store / 'key').mkdir()
    (self.store / 'key/manifest.json').write_text(json.dumps({'build_s': 1, 'check': {'ok': ok}}))

  def test_nothing_built_or_wrong_answers(self):
    self.assertIsNone(gpu_signs.load(Mock(), Mock(), self.store))
    self.built(ok=False)
    with patch.object(gpu_models, 'load_models') as load:
      self.assertIsNone(gpu_signs.load(Mock(), Mock(), self.store))
    load.assert_not_called()

  def test_switching_the_car_off_does_not_count_as_dying(self):
    with TemporaryDirectory() as folder:
      trial = gpu_signs.Trial(Path(folder) / 'died')
      for stop in (KeyboardInterrupt, ValueError):
        with self.assertRaises(stop), trial:
          self.assertEqual(trial.count(), 1)  # a crash in here would leave this
          raise stop
        self.assertEqual(trial.count(), 0)
      with patch.object(gpu_signs.time, 'monotonic', side_effect=(0., gpu_signs.STUCK_S + 1.)):
        with self.assertRaises(KeyboardInterrupt), trial:  # stuck until the car was switched off
          raise KeyboardInterrupt
      self.assertEqual(trial.count(), 1)

  def test_not_used_again_after_the_process_died_twice(self):
    self.built()
    model = Mock(longest_piece_s=0.)
    model.name = 'detector'
    for step in ('load', 'first run'):
      with patch.object(gpu_models, 'load_models', side_effect=SystemExit if step == 'load' else None,
                        return_value={'detector': model}), self.assertRaises(SystemExit):
        signs = gpu_signs.load(Mock(), Mock(), self.store)
        model.run.assert_not_called()  # loading runs nothing on the chip
        signs.gate = Mock()
        model.run.side_effect = SystemExit
        signs.run(model, None)
    with patch.object(gpu_models, 'load_models', return_value={}):
      self.assertIsNone(gpu_signs.load(Mock(), Mock(), self.store))
      (self.store / 'key/died').write_text('1')
    model.run.side_effect = None
    with patch.object(gpu_models, 'load_models', return_value={'detector': model}):
      signs = gpu_signs.load(Mock(), Mock(), self.store)
      signs.gate = Mock()
      signs.run(model, None)
      self.assertFalse((self.store / 'key/died').exists())  # it works after all
      (self.store / 'off').touch()
      self.assertIsNone(gpu_signs.load(Mock(), Mock(), self.store))

  def test_build_gives_up_after_two_failures(self):
    with patch.object(gpu_models, 'build', side_effect=RuntimeError) as build:
      for _ in range(2):
        with self.assertRaises(RuntimeError):
          gpu_signs.setup(self.store)
      self.assertIsNone(gpu_signs.setup(self.store))
    self.assertEqual(build.call_count, 2)

  def test_needed_until_the_test_in_park_passed(self):
    self.assertFalse(gpu_signs.test_needed(self.store))
    folder = self.store / gpu_models.build_key()
    folder.mkdir(parents=True)
    (folder / 'manifest.json').write_text(json.dumps({'build_s': 1, 'check': {'ok': True}}))
    self.assertTrue(gpu_signs.test_needed(self.store))
    for ok, needed in ((False, True), (True, False)):
      (folder / 'parked_test.json').write_text(json.dumps({'key': folder.name, 'ok': ok, 'usual_model_s': .02}))
      self.assertEqual(gpu_signs.test_needed(self.store), needed)

  def test_what_is_said_is_heard_until_it_is_old(self):
    path = self.store / 'said'
    self.assertEqual(sign_check.heard(path), ('', 0.))
    sign_check.say('testing', 42., path)
    phase, left = sign_check.heard(path)
    self.assertEqual((phase, round(left)), ('testing', 42))
    with patch.object(sign_check.time, 'monotonic', return_value=sign_check.time.monotonic() + 6):
      self.assertEqual(sign_check.heard(path), ('', 0.))
    path.write_text('{"phase"')
    self.assertEqual(sign_check.heard(path), ('', 0.))
    sign_check.say('', path=path)
    self.assertFalse(path.exists())

  def test_the_next_drive_tells_why_the_build_failed(self):
    event = Mock()
    self.assertIsNone(gpu_signs.load(Mock(), event, self.store))
    event.assert_called_with('vision.gpu_build', ok=False, error='not built yet')
    with patch.object(gpu_models, 'MODELS', {'detector': None}), patch.object(gpu_models.sys, 'executable', 'sh'), \
         self.assertRaises(gpu_models.BuildFailed):
      gpu_signs.setup(self.store)  # sh does not know what to do with these arguments
    self.assertIsNone(gpu_signs.load(Mock(), event, self.store))
    self.assertIn('BuildFailed: detector ended with', event.call_args.kwargs['error'])


class CompilerBugTest(unittest.TestCase):
  SOURCE = '__kernel void r(__global int* a) {\n  int b = (((c+15)&15)*8);\n  bool d = (e&f);\n  int g = ((b+31)&31);\n}'

  def test_masks_keep_their_value(self):
    hidden = gpu_models.hide_masks(self.SOURCE)
    self.assertIn('int m15 = 15 | (((int)get_local_id(0))>>20);', hidden)
    self.assertIn('(((c+15)&m15)*8)', hidden)
    self.assertIn('((b+31)&m31)', hidden)
    self.assertIn('(e&f)', hidden)
    self.assertEqual({n | (local_id >> 20) for n in (15,) for local_id in range(1024)}, {15})

  def test_every_program_is_compiled_with_its_masks_hidden(self):
    class Compiler:
      seen: list[str] = []

      def compile(self, source):
        self.seen.append(source)
        return b'program'

    gpu_models.compile_with_hidden_masks(Compiler)
    for source in ('void no_masks() {}', self.SOURCE):
      self.assertEqual(Compiler().compile(source), b'program')
    self.assertEqual(Compiler.seen, ['void no_masks() {}', gpu_models.hide_masks(self.SOURCE)])


class RestAfterLookTest(unittest.TestCase):
  def test_waiting_for_the_chip_is_not_processor_work(self):
    from openpilot.starpilot.speed_limits.vision.producer import _processing_cost_ns
    gpu = Mock()
    gpu.gate.open.return_value = True
    self.assertEqual(_processing_cost_ns(450, 180, gpu), 180)
    self.assertEqual(_processing_cost_ns(-5, 180, gpu), -5)  # a clock that went back is still noticed
    gpu.gate.open.return_value = False  # the processor did the look
    self.assertEqual(_processing_cost_ns(450, 180, gpu), 450)
    self.assertEqual(_processing_cost_ns(450, 180, None), 450)


class AttachTest(unittest.TestCase):
  def test_every_net_of_the_real_reader_is_switched(self):
    from openpilot.starpilot.speed_limits.vision.plate_reader import PlateReaderCore
    core = PlateReaderCore(is_metric=False)
    frame = gpu_models.drawn_signs()[0][0]
    expected = core._collect_detector_classifier_proposals(frame)
    gate = Mock()
    gate.open.return_value = False
    models = {name: Mock() for name in gpu_models.MODELS}
    signs = gpu_signs.GpuSigns(models, gate)
    for _ in range(2):  # attaching again changes nothing
      signs.attach(core)
    nets = (core.net.net, core.classifier_net, core.night_net, core._speed_face_filter.net, core._stop_face_filter.net)
    self.assertEqual([net.model for net in nets], [models[n] for n in ('detector', 'classifier', 'night', 'identity', 'identity')])
    self.assertFalse(isinstance(nets[0].net, gpu_signs.SwitchNet))
    self.assertEqual(core._collect_detector_classifier_proposals(frame), expected)
    core.set_speed_enabled(False)
    signs.attach(core)
    core.set_speed_enabled(True)
    signs.attach(core)
    self.assertIsInstance(core.net.net, gpu_signs.SwitchNet)
    self.assertEqual(core._collect_detector_classifier_proposals(frame), expected)

  def test_drawn_signs_are_found(self):
    import cv2
    net = cv2.dnn.readNetFromONNX(str(gpu_models.ASSETS / gpu_models.MODELS['detector'][0]))
    seen = 0
    for scene, _ in gpu_models.drawn_signs():
      net.setInput(cv2.dnn.blobFromImage(scene[:623, 604:], 1 / 255., (256, 256), swapRB=True))
      seen += net.forward('output0')[0, 4].max() > .05
    self.assertGreaterEqual(seen, 8)


if __name__ == '__main__':
  unittest.main()
