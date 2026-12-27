from collections import deque
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.starpilot.speed_limits.vision import plate_reader as P

BOX = (100, 100, 130, 138)


def reads(speed, certainty=.99, count=4):
  return [(speed, certainty)] * count + [(0, 0.)] * (4 - count)


def frame(plate, scene, box=BOX):
  image = np.full((240, 240, 3), scene, np.uint8)
  x1, y1, x2, y2 = box
  image[y1:y2, x1:x2] = plate
  image[y1 + 14:y2 - 8, x1 + 6:x2 - 6:2] = np.array(plate) // 4
  return image


class TestPlateColors(unittest.TestCase):
  def look_alike(self, plate, scene, night=False):
    return P.plate_colors(frame(plate, scene), BOX).look_alike(night)

  def test_white_plate_in_sun_or_blue_shade_is_a_limit(self):
    self.assertFalse(self.look_alike((220, 220, 220), (150, 120, 90)))
    self.assertFalse(self.look_alike((105, 88, 75), (150, 120, 90)))

  def test_exit_speed_is_yellow_even_in_shade(self):
    self.assertTrue(self.look_alike((40, 190, 220), (150, 120, 90)))
    self.assertTrue(self.look_alike((55, 84, 92), (150, 120, 90)))

  def test_night_white_is_tan_and_exit_speed_is_vivid(self):
    self.assertFalse(self.look_alike((95, 150, 185), (8, 8, 8), night=True))
    self.assertTrue(self.look_alike((95, 150, 185), (8, 8, 8)))
    self.assertTrue(self.look_alike((5, 120, 200), (8, 8, 8), night=True))

  def test_marker_on_a_green_board_is_not_a_limit(self):
    self.assertTrue(self.look_alike((220, 220, 220), (60, 120, 10)))


class TestJudge(unittest.TestCase):
  def test_crops_must_agree(self):
    self.assertEqual(P.judge(reads(65), BOX).speed, 65)
    self.assertTrue(P.judge(reads(65), BOX).strong)
    self.assertFalse(P.judge(reads(65, count=3), BOX).strong)
    self.assertIsNone(P.judge(reads(65, count=2), BOX))
    self.assertIsNone(P.judge(reads(65, certainty=.5), BOX))
    self.assertIsNone(P.judge(reads(5), BOX))

  def test_small_and_night_plates_need_more_certainty(self):
    small = (100, 100, 118, 124)
    self.assertIsNone(P.judge(reads(70, .85), small))
    self.assertEqual(P.judge(reads(70, .85), BOX).speed, 70)
    self.assertIsNone(P.judge(reads(70, .62), BOX, night=True))
    self.assertTrue(P.judge(reads(70, .75), BOX, night=True).faint)
    self.assertFalse(P.judge(reads(70, .85), BOX, night=True).faint)
    self.assertFalse(P.judge(reads(70, .75), BOX).faint)
    self.assertEqual(P.judge(reads(75, .85), BOX, night=True).speed, 75)
    self.assertFalse(P.judge(reads(75, .85), BOX, night=True).strong)
    self.assertTrue(P.judge(reads(75, .96), BOX, night=True).strong)
    self.assertIsNone(P.judge(reads(70, count=3), BOX, night=True))
    self.assertEqual(P.judge(reads(70), BOX, night=True).speed, 70)

  def test_tiny_night_plates_are_not_read(self):
    tiny = (100, 100, 116, 120)
    self.assertEqual(P.judge(reads(55), tiny).speed, 55)
    self.assertIsNone(P.judge(reads(55), tiny, night=True))

  def test_night_sixty_and_seventy_need_a_second_look(self):
    self.assertTrue(P.judge(reads(55), BOX, night=True).strong)
    self.assertFalse(P.judge(reads(60), BOX, night=True).strong)
    self.assertFalse(P.judge(reads(70), BOX, night=True).strong)
    self.assertTrue(P.judge(reads(60), BOX).strong)

  def test_minimum_plate_gives_the_limit_above_it(self):
    read = P.judge(reads(40), BOX, above=((0, 0.), (65, .98)))
    self.assertEqual((read.speed, read.strong), (65, False))
    self.assertEqual(P.judge(reads(40), BOX, above=((25, .98),)).speed, 40)

  def test_limit_cannot_equal_the_minimum_below_it(self):
    self.assertIsNone(P.judge(reads(60), BOX, night=True, below=((60, .9),)))
    self.assertEqual(P.judge(reads(65), BOX, night=True, below=((40, .9),)).speed, 65)

  def test_lit_neighbor_plate_must_make_sense(self):
    self.assertIsNone(P.judge(reads(60), BOX, night=True, lit=(True, False)))
    self.assertIsNone(P.judge(reads(60), BOX, night=True, lit=(False, True)))
    self.assertEqual(P.judge(reads(60), BOX, night=True, above=((75, .97),), lit=(True, False)).speed, 75)
    self.assertEqual(P.judge(reads(55), BOX, night=True, below=((40, .9),), lit=(False, True)).speed, 55)

  def test_a_taillight_under_a_certain_slow_limit_is_not_a_plate(self):
    under = (False, True)
    self.assertEqual(P.judge(((25, .999), (25, 1.), (25, .995), (25, 1.)), BOX, night=True, lit=under).speed, 25)
    self.assertEqual(P.judge(((55, .97), (55, .97), (55, .88), (55, .97)), BOX, night=True, lit=under).speed, 55)
    self.assertIsNone(P.judge(((25, .97), (25, .97), (25, .78), (25, .97)), BOX, night=True, lit=under))
    self.assertIsNone(P.judge(((60, 1.),) * 4, BOX, night=True, lit=under))  # may be a blurred 80
    self.assertIsNone(P.judge(((25, 1.),) * 4, BOX, night=True, below=((40, .9),), lit=under))

  def test_finds_lit_plates_above_and_below(self):
    image = np.full((240, 240, 3), 8, np.uint8)
    image[100:138, 100:130] = 180
    self.assertEqual(P.lit_neighbors(image, BOX), (False, False))
    image[140:178, 100:130] = 170
    self.assertEqual(P.lit_neighbors(image, BOX), (False, True))
    self.assertEqual(P.lit_neighbors(image, (100, 140, 130, 178)), (True, False))

  def test_minimum_plate_under_a_dark_electronic_limit_is_never_the_limit(self):
    image = np.full((240, 240, 3), 8, np.uint8)
    image[100:138, 100:130] = image[62:98, 100:130] = 180
    image[70:92, 107:123] = 8  # only the frame of the electronic sign is lit
    lit = P.lit_neighbors(image, BOX)
    self.assertEqual(lit, (True, False))
    self.assertIsNone(P.judge(reads(40), BOX, night=True, lit=lit))

  def test_upper_of_two_plates_wins(self):
    upper, lower = P.PlateRead(60, .9, True, (100, 100, 130, 138)), P.PlateRead(40, .95, True, (100, 140, 132, 180))
    self.assertIs(P.best_read([lower, upper]), upper)
    self.assertIsNone(P.best_read([]))


class TestVotes(unittest.TestCase):
  def setUp(self):
    self.votes = P.PlateVotes()
    self.weak, self.strong = P.PlateRead(65, .9, False, BOX), P.PlateRead(65, .95, True, BOX)

  def test_one_clear_look_or_two_agreeing(self):
    self.assertEqual(self.votes.add(self.strong, 1., 0, None), (65, .95, 1))
    self.votes.clear()
    self.assertIsNone(self.votes.add(self.weak, 1., 0, None))
    self.assertEqual(self.votes.add(self.weak, 1.8, 0, None), (65, .9, 2))
    self.assertIsNone(self.votes.add(self.weak, 9., 0, None))

  def test_disagreeing_looks_publish_nothing(self):
    self.votes.add(self.weak, 1., 0, None)
    self.assertIsNone(self.votes.add(P.PlateRead(60, .95, True, BOX), 1.4, 0, None))

  def test_minimum_40_is_ignored_at_freeway_speed_only(self):
    forty = P.PlateRead(40, .95, True, BOX)
    self.assertIsNone(self.votes.add(forty, 1., 70, 30.))
    self.assertIsNotNone(self.votes.add(forty, 1., 45, 30.))
    self.assertIsNotNone(self.votes.add(forty, 1., 70, 18.))

  def test_three_faint_looks_make_a_limit_only_when_none_differs(self):
    def faint(speed):
      return P.PlateRead(speed, .7, False, BOX, True)
    self.assertIsNone(self.votes.add(faint(55), 10., 65, 25.))
    self.assertIsNone(self.votes.add(faint(55), 10.5, 65, 25.))
    self.assertEqual(self.votes.add(faint(55), 11., 65, 25.)[0], 55)
    self.votes.clear()
    for t, speed in ((20., 55), (20.5, 50), (21., 55), (21.5, 55)):
      self.assertIsNone(self.votes.add(faint(speed), t, 65, 25.))

  def test_the_sign_just_passed_does_not_argue_with_the_next_one(self):
    near, far = (100, 100, 130, 138), (100, 100, 118, 124)
    for t in (10., 10.4, 10.8):
      self.votes.add(P.PlateRead(35, .9, False, near), t, 45, 15.)
    self.assertIsNone(self.votes.add(P.PlateRead(25, .9, False, far), 11.6, 35, 15.))
    self.assertEqual(self.votes.add(P.PlateRead(25, .9, False, far), 11.9, 35, 15.)[0], 25)
    self.votes.clear()
    for t in (20., 20.4, 20.8):
      self.votes.add(P.PlateRead(75, .9, False, near), t, 75, 25.)
    for t in (21.2, 21.6):  # the same size: the same sign, read differently
      self.assertIsNone(self.votes.add(P.PlateRead(70, .9, False, near), t, 75, 25.))

  def test_faint_looks_do_not_stop_clear_ones(self):
    for t in (10., 10.4):
      self.assertIsNone(self.votes.add(P.PlateRead(60, .7, False, BOX, True), t, 70, 25.))
    self.assertIsNone(self.votes.add(P.PlateRead(65, .85, False, BOX), 10.8, 70, 25.))
    self.assertEqual(self.votes.add(P.PlateRead(65, .85, False, BOX), 11.2, 70, 25.)[0], 65)


class TestCore(unittest.TestCase):
  def core(self, metric=False):
    core = P.PlateReaderCore.__new__(P.PlateReaderCore)
    core.is_metric, core.stop_detections, core.history, core.v_ego = metric, (), deque(), None
    core.votes = P.PlateVotes()
    core.reset()
    return core

  def look(self, core, now, read, in_view=True):
    def infer(_frame):
      core._read, core._in_view = read, in_view
    with patch.object(core, 'infer', side_effect=infer):
      return core.observe(np.zeros((2, 2, 3), np.uint8), now=now)

  def test_publishes_holds_and_changes(self):
    core = self.core()
    self.assertIsNone(self.look(core, 5., None, False))
    self.assertEqual(self.look(core, 6., P.PlateRead(65, .95, True, BOX)), (65, .95, 1, 1))
    self.assertEqual(self.look(core, 20., None, False), (65, .95, 1, 1))
    self.assertEqual(core.last_published_support_at, 6.)
    self.assertEqual(self.look(core, 30., P.PlateRead(75, .94, True, BOX)), (75, .94, 1, 2))
    self.assertEqual(core.previous_published_speed_limit_mph, 65)
    core.reset()
    self.assertIsNone(self.look(core, 31., None, False))

  def test_faster_looks_start_with_a_plate_and_stop_when_parked(self):
    core = self.core()
    self.look(core, 5., None)
    self.assertEqual(core.last_detection_at, 5.)
    for i in range(1, 40):
      self.look(core, 5. + i / 2, None)
    self.assertLessEqual(core.last_detection_at, 5. + P.VIEW_MAX_S)
    self.look(core, 60., None)
    self.assertEqual(core.last_detection_at, 60.)

  def test_faster_looks_last_longer_only_when_moving_after_dark(self):
    for dark, v_ego, longest in ((True, 30., P.VIEW_MAX_DARK_S), (True, 0., P.VIEW_MAX_S), (True, None, P.VIEW_MAX_S), (False, 30., P.VIEW_MAX_S)):
      core = self.core()
      core.dark, core.v_ego = dark, v_ego
      for i in range(80):
        self.look(core, 5. + i / 2, None)
      self.assertEqual(core.last_detection_at, 5. + longest)

  def test_a_new_number_asks_for_a_second_look_but_not_forever(self):
    core, weak = self.core(), P.PlateRead(60, .95, False, BOX)
    self.assertIsNone(self.look(core, 5., weak))
    self.assertTrue(core.confirming)
    self.assertEqual(self.look(core, 5.8, weak)[0], 60)
    self.assertFalse(core.confirming)
    self.look(core, 10., weak)  # already the limit
    self.assertFalse(core.confirming)
    asked = []
    for i in range(6):  # looks that never agree
      self.look(core, 20. + i, P.PlateRead((55, 65, 75)[i % 3], .95, False, BOX))
      asked.append(core.confirming)
    self.assertEqual(asked[P.MAX_CONFIRM_LOOKS:], [False] * (6 - P.MAX_CONFIRM_LOOKS))
    self.look(core, 40., weak)
    core.reset()
    self.assertFalse(core.confirming)

  def test_school_limit_only_counts_with_its_lamp_lit(self):
    image, box = np.full((400, 400, 3), 120, np.uint8), (200, 150, 240, 220)
    image[150:220, 200:240] = 170
    image[180:205, 207:233:2] = 30
    core = self.core()
    with patch.object(core, '_classify_speed_limit_from_model', return_value=(25, .99)):
      self.assertIsNone(core._read_plates(image, [(.8, 0, box)]))
      image[125:140, 212:227] = (0, 170, 255)
      self.assertEqual(core._read_plates(image, [(.8, 0, box)]).speed, 25)

  def night_scores(self, speed, certainty=.99):
    scores = np.full(19, (1 - certainty) / 18)
    scores[P.model.US_CLASSIFIER_SPEED_VALUES.index(speed) if speed else 18] = certainty
    return scores

  def test_after_dark_only_the_night_reader_reads(self):
    core, crop = self.core(), np.zeros((40, 30, 3), np.uint8)
    core.night_net = object()
    with patch.object(core, '_classify_speed_limit_from_model', return_value=(70, .99)) as day, \
         patch.object(core, '_night_scores', return_value=self.night_scores(75)) as night:
      self.assertEqual(core._read_crop(crop, night=True), (75, .99))
      day.assert_not_called()
      self.assertEqual(core._read_crop(crop), (70, .99))
      night.assert_called_once()
      night.return_value = self.night_scores(0)
      self.assertEqual(core._read_crop(crop, night=True), (0, 0.))
      core.night_net = None  # without its model the first reader keeps reading at night
      self.assertEqual(core._read_crop(crop, night=True), (70, .99))

  def test_by_day_both_readers_must_see_the_number(self):
    core, image = self.core(), frame((200, 200, 200), 120)
    core.night_net = object()
    with patch.object(core, '_classify_speed_limit_from_model', return_value=(75, .99)), \
         patch.object(core, '_night_scores', return_value=self.night_scores(75, .82)) as night:
      self.assertIsNone(core._read_plate(image, BOX, False))  # a US-75 marker, route 34
      self.assertEqual(night.call_count, len(P.CROPS))
      night.side_effect = [self.night_scores(70), self.night_scores(75)]  # one clear crop is enough
      self.assertEqual(core._read_plate(image, BOX, False).speed, 75)

  def test_by_day_the_second_look_goes_to_the_plate_that_gave_the_limit(self):
    core, image = self.core(), np.full((240, 240, 3), 120, np.uint8)
    image[:100] = 200  # the limit; the MINIMUM plate is BOX
    core.night_net = object()
    with patch.object(core, '_classify_speed_limit_from_model', side_effect=lambda c: (65 if c[len(c) // 2, 0, 0] == 200 else 40, .99)), \
         patch.object(core, '_night_scores', side_effect=lambda c: self.night_scores(65 if c[len(c) // 2, 0, 0] == 200 else 40)):
      self.assertEqual(core._read_plate(image, (100, 101, 130, 139), False).speed, 65)

  def test_box_around_a_minimum_plate_and_half_the_limit_is_never_the_limit(self):
    core, image = self.core(), np.full((240, 240, 3), 12, np.uint8)
    image[60:101, 100:130], image[101:138, 100:130] = 180, 150  # route 35, 39:17: 65 over MINIMUM 40, the box starts at row 85
    core.night_net = object()

    def scores(crop):
      if len(crop) < 40 and crop[0, 0, 0] == 180:
        return self.night_scores(65)
      return self.night_scores(40 if crop[len(crop) // 2, len(crop[0]) // 2, 0] == 150 else 0)
    with patch.object(core, '_night_scores', side_effect=scores), patch.object(P, 'lit_neighbors', return_value=(False, False)):
      self.assertIsNone(core._read_plate(image, (100, 85, 130, 138), True))
      image[60:101] = 12  # a 40 on its own
      self.assertEqual(core._read_plate(image, (100, 101, 130, 138), True).speed, 40)

  def test_a_60_on_bright_red_posts_is_not_trusted_but_a_55_is(self):
    core, image = self.core(), np.full((240, 240, 3), 12, np.uint8)
    image[100:138, 100:130] = 200
    image[138:200, 100:130] = (30, 40, 230)  # route 2d, 50:53: a 65 with a washed out last digit
    core.night_net = object()
    for speed, expected in ((60, None), (55, 55)):
      with patch.object(core, '_night_scores', side_effect=lambda c, v=speed: self.night_scores(v if c[len(c) // 2, len(c[0]) // 2, 0] == 200 else 0)):
        read = core._read_plate(image, BOX, True)
        self.assertEqual(read and read.speed, expected)

  def test_a_dim_plate_above_is_still_a_plate(self):
    image = np.full((240, 240, 3), 12, np.uint8)
    image[100:138, 100:130] = 58  # route 28, 20:16
    self.assertEqual(P.lit_neighbors(image, BOX), (False, False))
    image[62:100, 100:130] = 34
    self.assertEqual(P.lit_neighbors(image, BOX), (True, False))
    image[62:100, 100:130] = (20, 12, 58)  # the red panel above a reduced limit
    self.assertEqual(P.lit_neighbors(image, BOX), (False, False))

  def test_a_number_seen_in_plain_darkness_does_not_reject_a_25(self):
    core, image = self.core(), np.full((240, 240, 3), 12, np.uint8)
    image[100:138, 100:130] = 150
    core.night_net = object()

    def scores(crop):
      return self.night_scores(25, .98) if crop[len(crop) // 2, len(crop[0]) // 2, 0] == 150 else self.night_scores(35, .7)
    with patch.object(core, '_night_scores', side_effect=scores):  # route 1b, 87:22
      self.assertEqual(core._read_plate(image, BOX, True).speed, 25)
      image[138:180, 100:130] = 140  # a real plate below that says 35
      self.assertIsNone(core._read_plate(image, BOX, True))

  def test_tan_plate_at_dusk_is_read_by_the_night_reader_only(self):
    core, tan, yellow = self.core(), (110, 160, 200), (20, 160, 230)
    core.night_net = object()
    with patch.object(core, '_classify_speed_limit_from_model', return_value=(70, .99)) as day, \
         patch.object(core, '_night_scores') as night:
      for sky, plate, certainty, expected in ((90, tan, .97, 75), (90, tan, .82, None), (90, yellow, .97, None), (140, tan, .97, None)):
        night.side_effect = lambda c, p=plate, q=certainty: self.night_scores(75 if tuple(c[2, len(c[0]) // 2]) == p else 0, q)
        image, box = np.full((300, 300, 3), sky, np.uint8), (100, 80, 140, 130)
        image[70:140, 90:150] = plate
        image[100:122, 107:133:2] = np.array(plate) // 4
        read = core._read_plates(image, [(.8, 0, box)])
        self.assertEqual(read and read.speed, expected, (sky, plate, certainty))
        self.assertEqual(core.dark, sky < P.DUSK_BRIGHTNESS)
      day.assert_not_called()

  def test_small_plate_at_night_needs_the_night_certainty_only(self):
    core = self.core()
    core.night_net = object()
    image, box = np.zeros((300, 300, 3), np.uint8), (100, 80, 120, 105)
    image[80:105, 100:120] = 200
    with patch.object(core, '_night_scores', side_effect=lambda c: self.night_scores(70, .86)):
      self.assertEqual(core._read_plate(image, box, True).speed, 70)

  def test_night_model_reads_a_drawn_sign_as_a_probability(self):
    core = self.core()
    core.night_net, core.last_classifier_forward_count, core.last_classifier_forward_duration_s = core._load_night_net(), 0, 0.
    scores = core._night_scores(frame((200, 200, 200), 20)[95:145, 95:135])
    self.assertEqual(scores.shape, (19,))
    self.assertAlmostEqual(float(scores.sum()), 1.)
    self.assertIsNone(self.core(metric=True)._load_night_net())

  def test_kilometer_signs_keep_the_shared_reader(self):
    core = self.core(metric=True)
    with patch.object(P.TrafficSignModelCore, 'observe', return_value=(100, .9, 2, 1)) as observe:
      self.assertEqual(core.observe(np.zeros((2, 2, 3), np.uint8), now=5.), (100, .9, 2, 1))
    observe.assert_called_once()


if __name__ == '__main__':
  unittest.main()
