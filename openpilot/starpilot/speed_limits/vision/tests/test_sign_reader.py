"""The new sign reader: adding looks up, where signs are, the pictures it gets, and what the car does with each kind."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from openpilot.starpilot.speed_limits.vision import hexagon_signs, lamps, other_road, plate_reader as P, sign_reader as R

BOX = (900, 300, 936, 346)


def look(now, what, box=BOX, doubt=0., lamp=False):
  return R.Look(now, what, doubt, box, lamp)


def wide(width, x=900):
  return x, 300, x + width, 300 + int(1.25 * width)


class VotesTest(unittest.TestCase):
  def confirmed(self, looks, gap=.15, v_ego=None):
    votes, result = R.Votes(), []
    for i, signs in enumerate(looks):
      now = 100 + i * gap
      result.append([(c.kind, c.speed) for c in votes.add([look(now, *sign) for sign in signs], now, v_ego)])
    return result

  def test_one_sure_near_look_is_enough_but_not_from_afar(self):
    self.assertEqual(self.confirmed([[({('limit', 65): .95},)]]), [[('limit', 65)]])
    self.assertEqual(self.confirmed([[({('limit', 65): .95}, wide(20))]]), [[]])
    self.assertEqual(self.confirmed([[({('limit', 65): .9}, wide(20))]] * 2), [[], [('limit', 65)]])

  def test_tiny_signs_need_more(self):
    self.assertEqual(self.confirmed([[({('limit', 65): .9}, wide(12))]] * 4), [[], [], [], [('limit', 65)]])

  def test_a_far_sign_read_wrong_three_times(self):  # drive 4d 16:06: a 40, 11 pixels wide
    wrong = [[({('limit', 45): .93}, wide(11))]] * 3
    self.assertEqual(self.confirmed(wrong)[-1], [])
    self.assertEqual(self.confirmed(wrong + wrong[:1])[-1], [('limit', 45)])

  def test_small_signs_need_three_looks_when_driving_slowly(self):  # drive 4d 13:46: a panel at a gas station, 12 mph
    panel = [[({('limit', 55): .9}, wide(17))]] * 2
    self.assertEqual(self.confirmed(panel, v_ego=5.4)[-1], [])
    self.assertEqual(self.confirmed(panel + panel[:1], v_ego=5.4)[-1], [('limit', 55)])
    for v_ego in (None, 20.):
      self.assertEqual(self.confirmed(panel, v_ego=v_ego)[-1], [('limit', 55)])
    self.assertEqual(self.confirmed([[({('limit', 55): .9}, wide(20))]] * 2, v_ego=5.4)[-1], [('limit', 55)])
    self.assertEqual(self.confirmed([[({('school', 25): .9}, wide(17))]] * 2, v_ego=5.4)[-1], [('school', 25)])

  def test_small_signs_need_steady_certainty_when_driving_slowly(self):  # drive 4e 39:50: a crosswalk button sign, 5 mph
    button = [[({('limit', 45): sure}, wide(13))] for sure in (.9, .44, .72, .42, .45, .57, .77, .89)]
    self.assertEqual(self.confirmed(button, v_ego=2.2), [[]] * 8)
    for v_ego in (None, 20.):
      self.assertEqual(self.confirmed(button, v_ego=v_ego)[-1], [('limit', 45)])
    near = [[(what, wide(20)) for what, _ in look] for look in button]
    self.assertEqual(self.confirmed(near, v_ego=2.2)[-1], [('limit', 45)])
    real = [[({('limit', 45): sure}, wide(13))] for sure in (.55, .97, .95, .95)]  # the same drive, 22:43
    self.assertEqual(self.confirmed(real, v_ego=8.5)[-1], [('limit', 45)])

  def test_doubtful_looks_never_become_a_limit(self):
    self.assertEqual(self.confirmed([[({('limit', 65): .8},)]] * 8), [[]] * 8)
    self.assertEqual(self.confirmed([[({('school', 20): .7},)]] * 3), [[], [], [('school', 20)]])

  def test_a_number_must_outweigh_the_others(self):
    self.assertEqual(self.confirmed([[({('limit', 60): .9},)], [({('limit', 65): .95},)]])[1], [])

  def test_the_sign_just_passed_does_not_speak_against_the_next(self):
    looks = [[({('limit', 60): .95}, wide(60))], [({('limit', 45): .9}, wide(20))], [({('limit', 45): .9}, wide(20))]]
    self.assertEqual(self.confirmed(looks)[-1], [('limit', 45)])

  def test_another_plate_on_the_post_does_not_speak_against_it(self):
    pair = [({('limit', 70): .9}, wide(30, 900)), ({('limit', 60): .8}, wide(30, 960))]
    self.assertEqual(self.confirmed([pair] * 2)[-1], [('limit', 70)])

  def test_looks_are_forgotten(self):
    self.assertEqual(self.confirmed([[({('limit', 65): .9}, wide(20))]] * 3, gap=3.1), [[]] * 3)

  def test_one_sign_can_end_the_school_zone_and_give_the_limit(self):
    self.assertEqual(self.confirmed([[({('limit', 40): .95, ('end', 0): .95},)]]), [[('limit', 40), ('end', 0)]])

  def test_lamp_seen_flashing_in_any_look(self):
    votes = R.Votes()
    lit = [votes.add([look(1 + .15 * i, {('school', 20): .95}, lamp=i > 0)], 1 + .15 * i)[0].lamp for i in range(3)]
    self.assertEqual(lit, [False, True, True])


class MeaningTest(unittest.TestCase):
  def test_kinds(self):
    numbers = np.zeros(15)
    numbers[R.NUMBERS.index(40)] = 1.
    for kind, expected in ((R.LIMIT, {('limit', 40): 1.}), (R.SCHOOL, {('school', 40): 1.}), (R.END, {('end', 0): 1.}),
                           (R.END_AND_LIMIT, {('limit', 40): 1., ('end', 0): 1.}), (R.MINIMUM, {}), (R.NOT, {})):
      what, doubt = R.meaning(np.eye(6)[kind], numbers)
      self.assertEqual((what, doubt), (expected, float(kind in (R.MINIMUM, R.NOT))))

  def test_ten_is_no_limit(self):
    self.assertEqual(R.meaning(np.eye(6)[R.LIMIT], np.eye(15)[0])[0], {})


class PlacesTest(unittest.TestCase):
  def test_boxes_come_back_to_the_picture_and_cut_signs_are_left_to_another_area(self):
    out = np.zeros((1, 5, 1344), np.float32)
    out[0, :, 0] = 128, 128, 20, 30, .5
    out[0, :, 1] = 250, 128, 20, 30, .5  # over the right edge of the area
    found = R.signs_in(out, (100, 50, 612, 562), (.5, 0, 0), (760, 1344))
    self.assertEqual(found, [(.5, (336, 276, 376, 336))])

  def test_one_box_a_sign(self):
    self.assertEqual(R.distinct([(.5, (0, 0, 20, 20)), (.9, (2, 0, 22, 20)), (.4, (50, 0, 70, 20))]),
                     [(.9, (2, 0, 22, 20)), (.4, (50, 0, 70, 20))])

  def test_pictures_of_a_sign(self):
    frame = np.zeros((760, 1344, 3), np.uint8)
    x1, y1, x2, y2 = BOX
    frame[y1:y2, x1:x2] = 10, 20, 230  # red
    for box in (BOX, (0, 0, 30, 40), (1310, 720, 1344, 760), (600, 100, 760, 300)):
      self.assertEqual(R.sign_views(frame, box).shape, (2, 192, 112, 3))
    first = R.sign_views(frame, BOX)[0]
    self.assertEqual(first[96, 56].tolist(), [230, 20, 10])
    inside = first[..., 0] > 128
    self.assertAlmostEqual(inside.any(1).sum(), 192 / 1.96, delta=2)
    self.assertAlmostEqual(np.flatnonzero(inside.any(1)).mean(), 95.5, delta=1)


class CoreTest(unittest.TestCase):
  """What becomes the limit, with the finder and reader answering as told."""

  def core(self):
    core = P.PlateReaderCore.__new__(P.PlateReaderCore)
    core.is_metric, core.speed_enabled, core.v_ego, core.night_net = False, True, 20., None
    core._speed_face_filter, core._stop_face_filter, core.net = None, Mock(), None
    core.votes = P.PlateVotes()
    core.sign_votes, core.lamps, core.earlier_pictures, core.lamps_cpu_ns = R.Votes(), lamps.Watch(), [], 0
    core.other_road = other_road.OtherRoad()
    core.stop_detections = ()
    core.published_speed_limit_mph = core.previous_published_speed_limit_mph = core.published_support_count = core.episode = 0
    core.published_confidence = core.last_publish_change_at = core.last_published_support_at = 0.
    core.dsp = Mock()
    core.dsp.ready.return_value = True
    self.now = 100.
    return core

  def see(self, core, kind, number, lamp=False, times=3):
    kinds, numbers = np.eye(6)[[kind] * 2] * .97 + .005, np.eye(15)[[R.NUMBERS.index(number)] * 2] * .97 + .002
    core.dsp.read.return_value = kinds, numbers
    core.sign_votes.clear()
    with patch.object(core, '_find_on_dsp', return_value=[(.9, BOX)]), patch.object(core.lamps, 'look', return_value=lamp):
      for _ in range(times):
        self.now += .15
        result = core.observe(np.zeros((760, 1344, 3), np.uint8), now=self.now)
    return result and result[0]

  def test_limits_and_repeats(self):
    core = self.core()
    self.assertEqual(self.see(core, R.LIMIT, 55), 55)
    self.assertEqual((core.episode, core.last_published_support_at), (1, self.now))
    self.assertEqual(self.see(core, R.LIMIT, 55), 55)
    self.assertEqual((core.episode, core.last_published_support_at), (1, self.now))
    self.assertEqual(self.see(core, R.LIMIT, 65), 65)
    self.assertEqual(core.episode, 2)

  def test_minimum_plates_and_other_signs_change_nothing(self):
    core = self.core()
    self.see(core, R.LIMIT, 70)
    self.assertEqual(self.see(core, R.MINIMUM, 60), 70)
    self.assertEqual(self.see(core, R.NOT, 30), 70)
    core.v_ego = 30.
    self.assertEqual(self.see(core, R.LIMIT, 40), 70)

  def test_sign_of_another_road_waits_until_the_car_drives_like_it(self):
    core = self.core()
    self.see(core, R.LIMIT, 40)
    with patch.object(core.other_road, 'doubted', return_value=True):
      self.assertEqual(self.see(core, R.LIMIT, 60), 40)
      self.assertEqual(self.see(core, R.LIMIT, 40), 40)  # the own sign again
      self.assertEqual(self.see(core, R.LIMIT, 60), 40)
      core.v_ego = 22.
      self.assertEqual(self.see(core, R.NOT, 30), 60)
      self.assertAlmostEqual(core.last_published_support_at, self.now - .3)

  def test_sign_at_an_unknown_place_counts_a_moment_later(self):
    core = self.core()
    self.see(core, R.LIMIT, 40)
    with patch.object(core.other_road, 'doubted', return_value=None):
      self.assertEqual(self.see(core, R.LIMIT, 60), 40)
      self.assertEqual(self.see(core, R.NOT, 30), 60)

  def test_trouble_with_the_other_road_rule_keeps_the_sign(self):
    core = self.core()
    self.see(core, R.LIMIT, 40)
    with patch.object(core.other_road, 'doubted', side_effect=ValueError('odd')):
      self.assertEqual(self.see(core, R.LIMIT, 60), 60)
    core.dsp.helper.stop.assert_not_called()

  def test_school_limit_only_while_its_lamps_flash_and_until_the_zone_ends(self):
    core = self.core()
    self.see(core, R.LIMIT, 40)
    self.assertEqual(self.see(core, R.SCHOOL, 20), 40)
    self.assertEqual(self.see(core, R.END, 20), 40)
    self.assertEqual(self.see(core, R.SCHOOL, 20, lamp=True), 20)
    self.assertEqual(self.see(core, R.SCHOOL, 20, lamp=True), 20)
    self.assertEqual(self.see(core, R.END, 20), 40)
    self.assertFalse(core.school_zone)
    self.see(core, R.SCHOOL, 20, lamp=True)
    self.assertTrue(core.school_zone)
    self.assertEqual(self.see(core, R.END_AND_LIMIT, 45), 45)
    self.assertFalse(core.school_zone)
    self.assertEqual(self.see(core, R.END, 20), 45)

  def test_school_limits_can_be_switched_off(self):
    core = self.core()
    self.see(core, R.LIMIT, 40)
    core.set_use_school(False)
    self.assertEqual(self.see(core, R.SCHOOL, 20, lamp=True), 40)
    self.assertFalse(core.school_zone)
    self.assertEqual(self.see(core, R.END, 20), 40)
    self.assertEqual(self.see(core, R.END_AND_LIMIT, 45), 45)
    core.set_use_school(True)
    self.assertEqual(self.see(core, R.SCHOOL, 20, lamp=True), 20)
    core.set_use_school(False)  # inside the zone
    self.assertEqual((core.published_speed_limit_mph, core.school_zone), (45, False))

  def test_zone_end_without_a_known_limit_before_it(self):
    core = self.core()
    self.assertEqual(self.see(core, R.SCHOOL, 25, lamp=True), 25)
    self.assertIsNone(self.see(core, R.END, 25))

  def test_any_trouble_loses_one_look_and_goes_back_to_the_usual_reader(self):
    for error in (hexagon_signs.DspStopped('no answer'), ValueError('odd')):
      core = self.core()
      self.see(core, R.LIMIT, 55)
      with patch.object(core, '_find_on_dsp', side_effect=error):
        self.assertEqual(core.observe(np.zeros((760, 1344, 3), np.uint8), now=self.now + .15)[0], 55)
      self.assertEqual(core.dsp.helper.stop.called, isinstance(error, ValueError))
      core.dsp.ready.return_value = False
      with patch.object(core, 'infer') as usual:
        core.observe(np.zeros((760, 1344, 3), np.uint8), now=self.now + .3)
      usual.assert_called_once()

  def test_a_limit_from_the_usual_reader_ends_the_school_limit(self):
    core = self.core()
    core._reads, core._in_view, core.night = [], False, False
    self.see(core, R.LIMIT, 40)
    self.see(core, R.SCHOOL, 20, lamp=True)
    core.dsp.ready.return_value = False
    for speed, school in ((20, True), (45, False)):
      with patch.object(core, 'infer'), patch.object(core.votes, 'add', return_value=(speed, .9, 2)):
        self.assertEqual(core.observe(np.zeros((760, 1344, 3), np.uint8), now=self.now + 1.)[0], speed)
      self.assertEqual(core.school_zone, school)
    core.dsp.ready.return_value = True
    self.assertEqual(self.see(core, R.END, 20), 45)

  def test_kilometers_and_stop_signs_alone_stay_with_the_usual_reader(self):
    core = self.core()
    core.is_metric = True
    self.assertFalse(core.on_dsp())
    core.is_metric, core.speed_enabled = False, False
    self.assertFalse(core.on_dsp())


class WholeReaderTest(unittest.TestCase):
  """The real reader with every net loaded; only the DSP's answers are made up."""

  def setUp(self):
    self.core = P.PlateReaderCore(is_metric=False)
    self.dsp = hexagon_signs.SignDsp(hexagon_signs.Helper())
    self.dsp.helper.sizes = (28224, 21)
    hexagon_signs.attach(self.core, self.dsp)
    self.asked = []

  def run_helper(self, model, pictures):
    self.asked.append((model, pictures.shape))
    if model == hexagon_signs.READER:
      answer = np.full((len(pictures), 21), 60, np.uint8)
      answer[:, [R.LIMIT, 6 + R.NUMBERS.index(55)]] = 200
      return answer
    parts = self.dsp.parts
    answers = []
    for picture in pictures:
      layers = [np.full(shape, zero, np.uint8) for shape, zero in zip(parts['shape'], parts['zero'], strict=True)]
      for i in (3, 4, 5, 7, 8):
        layers[i][:] = 0
      if picture.max() > 250:  # the white sign is in this area
        y, x = (int(np.median(v)) // 8 for v in np.nonzero(picture[..., 0] > 250))
        layers[0][y, x] = parts['zero'][0] + np.rint(1.5 / parts['step'][0])
        layers[3][y, x] = 255
      answers.append(np.concatenate([layer[::-1, ::-1].ravel() for layer in layers]))
    return np.stack(answers)

  def test_a_sign_in_the_picture_becomes_the_limit(self):
    frame = np.full((760, 1344, 3), 90, np.uint8)
    frame[300:345, 1000:1036] = 255
    with patch.object(self.dsp.helper, 'run', side_effect=self.run_helper):
      for i in range(3):
        result = self.core.observe(frame, now=100 + .15 * i)
    self.assertEqual(result[0], 55)
    self.assertEqual(self.asked[:3], [(0, (1, 256, 256, 3)), (0, (4, 256, 256, 3)), (1, (2, 192, 112, 3))])
    self.core.reset()
    self.assertFalse(self.core.sign_votes.recent)

  def test_attached_once_and_again_after_the_nets_are_swapped(self):
    first = self.core.net.net
    hexagon_signs.attach(self.core, self.dsp)
    self.assertIs(self.core.net.net, first)
    self.core.set_speed_enabled(False)
    hexagon_signs.attach(self.core, self.dsp)
    self.assertNotIsInstance(self.core.net.net, hexagon_signs.DspNet)
    self.core.set_speed_enabled(True)
    hexagon_signs.attach(self.core, self.dsp)
    self.assertIsInstance(self.core.net.net, hexagon_signs.DspNet)

  def test_without_the_dsp_the_usual_net_answers(self):
    self.dsp.helper.sizes, self.dsp.helper.starts = None, hexagon_signs.STARTS
    self.assertFalse(self.core.on_dsp())
    self.assertIsNone(self.core.observe(np.full((760, 1344, 3), 90, np.uint8), now=100.))


class IntervalTest(unittest.TestCase):
  def test_looks_come_at_the_tested_rate_on_the_dsp(self):
    from openpilot.starpilot.speed_limits.vision import producer
    core = SimpleNamespace(last_detection_at=0., confirming=False, dark=False)
    self.assertEqual(producer._look_interval_ns(core, 0, 10**12, coexistence=True, on_dsp=True), producer.DSP_INTERVAL_NS)
    self.assertEqual(producer._look_interval_ns(core, 0, 10**12, coexistence=True, on_dsp=False), producer.COEXISTENCE_INTERVAL_NS)
    self.assertEqual(producer._processing_cost_ns(80, 30, True), 30)
    self.assertEqual(producer._processing_cost_ns(80, 30, False), 80)


if __name__ == '__main__':
  unittest.main()
