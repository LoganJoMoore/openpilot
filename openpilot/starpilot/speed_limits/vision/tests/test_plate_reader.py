from collections import deque
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.starpilot.speed_limits.vision import plate_reader as P

BOX = (100, 100, 130, 138)
FAR = (100, 100, 118, 124)
SPEEDS = P.model.US_CLASSIFIER_SPEED_VALUES


def look(speed, certainty=.9, box=BOX, worst=None, not_a_limit=0.):
  return P.PlateRead(speed, certainty, certainty if worst is None else worst, not_a_limit, box)


def scores(speed, certainty=.97):
  row = np.full(19, (1 - certainty) / 18)
  row[SPEEDS.index(speed) if speed else 18] = certainty
  return row


def frame(plate, scene, box=BOX):
  image = np.full((240, 240, 3), scene, np.uint8)
  x1, y1, x2, y2 = box
  image[y1:y2, x1:x2] = plate
  image[y1 + 14:y2 - 8, x1 + 6:x2 - 6:2] = np.array(plate) // 4
  return image


class TestPlates(unittest.TestCase):
  def test_marker_on_a_green_board_is_not_a_limit(self):
    self.assertGreater(P.green_and_contrast(frame((220, 220, 220), (60, 120, 10)), BOX)[0], P.MAX_GREEN)
    green, contrast = P.green_and_contrast(frame((105, 88, 75), (150, 120, 90)), BOX)
    self.assertLess(green, P.MAX_GREEN)
    self.assertGreater(contrast, P.MIN_CONTRAST)

  def test_finds_lit_plates_above_and_below(self):
    image = np.full((240, 240, 3), 8, np.uint8)
    image[100:138, 100:130] = 180
    self.assertEqual(P.lit_neighbors(image, BOX), (False, False))
    image[140:178, 100:130] = 170
    self.assertEqual(P.lit_neighbors(image, BOX), (False, True))
    self.assertEqual(P.lit_neighbors(image, (100, 140, 130, 178)), (True, False))

  def test_a_dim_plate_above_is_still_a_plate(self):
    image = np.full((240, 240, 3), 12, np.uint8)
    image[100:138, 100:130] = 58  # route 28, 20:16
    self.assertEqual(P.lit_neighbors(image, BOX), (False, False))
    image[62:100, 100:130] = 34
    self.assertEqual(P.lit_neighbors(image, BOX), (True, False))
    image[62:100, 100:130] = (20, 12, 58)  # the red panel above a reduced limit
    self.assertEqual(P.lit_neighbors(image, BOX), (False, False))


class TestVotes(unittest.TestCase):
  def setUp(self):
    self.votes = P.PlateVotes()

  def add(self, reads, now, published=0, v_ego=25., night=True):
    return self.votes.add(reads if isinstance(reads, list) else [reads], now, published, v_ego, night)

  def test_one_sure_look_near_by_or_enough_looks_added_up(self):
    self.assertEqual(self.add(look(65, .96), 1.), (65, .95, 1))
    self.votes.clear()
    self.assertIsNone(self.add(look(65, .96, FAR), 1.))  # sure, but far away
    self.assertTrue(self.votes.waiting)
    self.assertEqual(self.add(look(65, .7, FAR), 1.4), (65, .95, 2))
    self.assertFalse(self.votes.waiting)
    self.votes.clear()
    self.assertIsNone(self.add(look(65, .96, worst=.6), 1.))  # one crop is not sure

  def test_looks_are_forgotten(self):
    self.assertIsNone(self.add(look(65, .9), 1.))
    self.assertIsNone(self.add(look(65, .9), 1. + P.WINDOW_S + .1))

  def test_unsure_looks_need_one_clear_one(self):
    for i in range(6):
      self.assertIsNone(self.add(look(55, .45), 1. + i * .3))
    self.assertEqual(self.add(look(55, .6), 2.9)[0], 55)

  def test_by_day_leaves_and_markers_are_not_enough(self):
    for i in range(6):
      self.assertIsNone(self.add(look(35, .8), 1. + i * .3, night=False))
    self.assertEqual(self.add(look(35, .9), 2.9, night=False)[0], 35)

  def test_a_number_must_outweigh_the_others(self):
    self.assertIsNone(self.add(look(60, .8), 1.))
    self.assertIsNone(self.add(look(65, .9), 1.3))
    self.assertIsNone(self.add(look(65, .9), 1.6))
    self.assertEqual(self.add(look(65, .9), 1.9)[0], 65)

  def test_near_looks_overrule_far_ones(self):
    # route 2f, 32:45: a 45 read as 65 six times while it was far away
    for i in range(3):
      self.add(look(65, .7, FAR), 1. + i * .3)
    self.assertIsNone(self.add(look(45, .96, (100, 100, 135, 149)), 2.))
    self.assertEqual(self.add(look(45, .96, (100, 100, 153, 170)), 2.3)[0], 45)

  def test_plates_that_look_like_no_limit_count_against(self):
    self.assertIsNone(self.add(look(65, .6, not_a_limit=.4), 1.))
    self.assertIsNone(self.add(look(65, .6, not_a_limit=.4), 1.3))
    self.assertIsNone(self.add(look(65, .6, not_a_limit=.4), 1.6))

  def test_a_school_limit_that_is_not_flashing_speaks_against_itself(self):
    for i in range(5):
      self.assertIsNone(self.add(look(0, .85), 1. + i * .3, night=False))
    self.assertIsNone(self.add(look(25, .92), 2.6, night=False))

  def test_the_sign_just_passed_does_not_argue_with_the_next_one(self):
    for i in range(3):
      self.add(look(35, .9), 10. + i * .3, 45)
    self.assertIsNone(self.add(look(25, .9, FAR), 11., 35))
    self.assertEqual(self.add(look(25, .9, FAR), 11.3, 35)[0], 25)

  def test_a_side_road_sign_seen_once_does_not_replace_the_limit(self):
    for i in range(3):  # route 26, 53:33
      self.add(look(60, .96), 10. + i * .3, 70)
    self.assertIsNone(self.add(look(45, .96, FAR), 11.2, 60))

  def test_minimum_40_is_ignored_at_freeway_speed_only(self):
    self.assertIsNone(self.add(look(40, .96), 1., 70, 30.))
    self.assertFalse(self.votes.waiting)
    self.assertIsNotNone(self.add(look(40, .96), 1., 45, 30.))
    self.votes.clear()
    self.assertIsNotNone(self.add(look(40, .96), 1., 70, 18.))
    self.votes.clear()
    self.assertIsNotNone(self.add(look(40, .96), 1., 70, None))


class TestCore(unittest.TestCase):
  def core(self, metric=False):
    core = P.PlateReaderCore.__new__(P.PlateReaderCore)
    core.is_metric, core.stop_detections, core.history, core.v_ego = metric, (), deque(), None
    core.votes = P.PlateVotes()
    core.reset()
    return core

  def look(self, core, now, read, in_view=True):
    def infer(_frame):
      core._reads, core._in_view = [read] if read else [], in_view
    with patch.object(core, 'infer', side_effect=infer):
      return core.observe(np.zeros((2, 2, 3), np.uint8), now=now)

  def test_publishes_holds_and_changes(self):
    core = self.core()
    self.assertIsNone(self.look(core, 5., None, False))
    self.assertEqual(self.look(core, 6., look(65, .95)), (65, .95, 1, 1))
    self.assertEqual(self.look(core, 20., None, False), (65, .95, 1, 1))
    self.assertEqual(core.last_published_support_at, 6.)
    self.assertEqual(self.look(core, 30., look(75, .94)), (75, .94, 1, 2))
    self.assertEqual(core.previous_published_speed_limit_mph, 65)
    core.reset()
    self.assertIsNone(self.look(core, 31., None, False))

  def test_faster_looks_last_longer_while_moving_and_stop_when_parked(self):
    for v_ego, longest in ((30., P.VIEW_MAX_S), (0., P.VIEW_MAX_STOPPED_S), (None, P.VIEW_MAX_STOPPED_S)):
      core = self.core()
      core.v_ego = v_ego
      for i in range(80):
        self.look(core, 5. + i / 2, None)
      self.assertEqual(core.last_detection_at, 5. + longest)
      self.look(core, 100., None)
      self.assertEqual(core.last_detection_at, 100.)

  def test_a_new_number_asks_for_a_second_look_but_not_forever(self):
    core, weak = self.core(), look(60, .9)
    self.assertIsNone(self.look(core, 5., weak))
    self.assertTrue(core.confirming)
    self.assertEqual(self.look(core, 5.8, weak)[0], 60)
    self.assertFalse(core.confirming)
    self.look(core, 10., weak)  # already the limit
    self.assertFalse(core.confirming)
    asked = []
    for i in range(6):  # looks that never agree
      self.look(core, 20. + i, look((55, 65, 75)[i % 3]))
      asked.append(core.confirming)
    self.assertEqual(asked[P.MAX_CONFIRM_LOOKS:], [False] * (6 - P.MAX_CONFIRM_LOOKS))
    self.look(core, 40., weak)
    core.reset()
    self.assertFalse(core.confirming)

  def test_school_limit_only_counts_with_its_lamp_lit_or_when_it_is_a_plain_25(self):
    image, box = np.full((400, 400, 3), 120, np.uint8), (200, 150, 240, 220)
    image[150:220, 200:240] = 170
    image[180:205, 207:233:2] = 30
    core = self.core()
    with patch.object(core, '_night_scores', return_value=scores(25, .9)) as read:
      self.assertEqual([r.speed for r in core._read_plates(image, [(.8, 0, box)])], [0])
      read.return_value = scores(25, .97)  # "BEGIN" above a 25: route 33, 11:48
      self.assertEqual([r.speed for r in core._read_plates(image, [(.8, 0, box)])], [25])
      read.return_value = scores(25, .9)
      image[125:140, 212:227] = (0, 170, 255)
      self.assertEqual([r.speed for r in core._read_plates(image, [(.8, 0, box)])], [25])

  def test_school_limit_in_a_box_that_cuts_through_its_yellow_header(self):
    image, box = np.full((400, 400, 3), 120, np.uint8), (200, 150, 240, 200)
    image[150:200, 200:240] = 170
    image[170:192, 207:233:2] = 30
    core = self.core()
    with patch.object(core, '_night_scores', return_value=scores(25, .9)):
      self.assertEqual([r.speed for r in core._read_plates(image, [(.8, 0, box)])], [25])
      image[140:155, 200:240] = (20, 150, 170)  # route 25, 3:40
      self.assertEqual([r.speed for r in core._read_plates(image, [(.8, 0, box)])], [0])

  def test_speed_limit_ahead_on_a_yellow_diamond(self):
    image, box = np.full((400, 400, 3), 120, np.uint8), (200, 150, 260, 230)
    image[150:230, 200:260] = 110
    image[190:222, 210:250:2] = 30
    core = self.core()
    with patch.object(core, '_night_scores', return_value=scores(65, .97)):
      self.assertEqual([r.speed for r in core._read_plates(image, [(.8, 0, box)])], [65])
      beside = image.copy()
      beside[110:270, 150:200] = (20, 109, 148)  # yellow on one side only
      self.assertEqual([r.speed for r in core._read_plates(beside, [(.8, 0, box)])], [65])
      grass = image.copy()
      grass[110:270, 150:200] = grass[110:270, 260:310] = (20, 48, 62)
      self.assertEqual([r.speed for r in core._read_plates(grass, [(.8, 0, box)])], [65])
      beside[110:270, 260:310] = (20, 109, 148)  # route 32, 61:04
      self.assertEqual([r.speed for r in core._read_plates(beside, [(.8, 0, box)])], [0])

  def test_speed_limit_ahead_on_an_orange_diamond(self):
    image, box = np.full((400, 400, 3), 120, np.uint8), (200, 150, 260, 230)
    image[150:230, 200:260] = 110
    image[190:222, 210:250:2] = 30
    core = self.core()
    with patch.object(core, '_night_scores', return_value=scores(55, .97)):
      panel = image.copy()
      panel[110:148, 195:265] = panel[235:300, 205:215] = panel[235:300, 245:255] = (20, 60, 200)  # a work-zone limit: panel above, posts below
      self.assertEqual([r.speed for r in core._read_plates(panel, [(.8, 0, box)])], [55])
      for orange in ((12, 80, 190), (52, 62, 130)):  # route 26, 49:58 and route 2f, 32:04
        image[110:270, 150:200] = image[110:270, 260:310] = orange
        self.assertEqual([r.speed for r in core._read_plates(image, [(.8, 0, box)])], [0])

  def test_a_clear_number_costs_few_crops(self):
    core, image = self.core(), np.full((240, 240, 3), 12, np.uint8)
    image[100:138, 100:130] = 180

    def cost(certainty):
      with patch.object(core, '_night_scores', side_effect=lambda c: scores(
          55 if c[len(c) // 2, len(c[0]) // 2, 0] == 180 else 0, certainty)) as read, patch.object(P, 'lit_neighbors', return_value=(False, False)):
        self.assertEqual(core._read_plate(image, BOX, True).speed, 55)
        return read.call_count
    self.assertEqual(cost(.97), P.QUICK_CROPS + 1 + len(P.NEIGHBOR_SHIFTS) + 1)  # below, above, and across the upper edge
    self.assertEqual(cost(.75), len(P.CROPS) + 2 * len(P.NEIGHBOR_SHIFTS) + 1)

  def test_a_plate_without_any_number_costs_two_crops(self):
    core, image = self.core(), frame((200, 200, 200), 120)
    with patch.object(core, '_night_scores', return_value=scores(0, .99)) as read:
      self.assertIsNone(core._read_plate(image, BOX, False))
      self.assertEqual(read.call_count, P.QUICK_CROPS)
      read.return_value = scores(75)
      self.assertEqual(core._read_plate(image, BOX, False).speed, 75)

  def test_minimum_plate_gives_the_limit_above_it(self):
    core, image = self.core(), np.full((240, 240, 3), 120, np.uint8)
    image[62:100, 100:130] = 200  # the limit; the MINIMUM plate is BOX
    with patch.object(core, '_night_scores', side_effect=lambda c: scores(65 if c[len(c) // 2, len(c[0]) // 2, 0] == 200 else 40)):
      read = core._read_plate(image, BOX, False)  # route 34, 15:49: only the lower plate was found
      self.assertEqual((read.speed, read.worst), (65, 0.))  # never enough on its own
      self.assertEqual(core._read_plate(image, (100, 62, 130, 100), False).speed, 65)
    with patch.object(core, '_night_scores', side_effect=lambda c: scores(65, .7) if c[len(c) // 2, len(c[0]) // 2, 0] == 200 else scores(40)):
      self.assertIsNone(core._read_plate(image, BOX, False))

  def test_limit_and_minimum_plate_in_one_box_give_the_limit(self):
    core, image = self.core(), np.full((300, 240, 3), 12, np.uint8)
    image[60:100, 100:130], image[100:140, 100:130] = 200, 150
    values = {200: scores(65), 150: scores(40), 12: scores(0)}
    with patch.object(core, '_night_scores', side_effect=lambda c: values[int(c[len(c) // 2 - 3, len(c[0]) // 2, 0])]):
      for night in (True, False):
        self.assertEqual(core._read_plate(image, (100, 60, 130, 140), night).speed, 65)

  def test_box_around_a_minimum_plate_and_half_the_limit_is_never_the_limit(self):
    core, image = self.core(), np.full((240, 240, 3), 12, np.uint8)
    image[60:101, 100:130], image[101:138, 100:130] = 180, 150  # route 35, 39:17: 65 over MINIMUM 40, the box cuts through the limit

    def read(crop):
      if len(crop) < 40 and crop[0, 0, 0] == 180:
        return scores(65)
      return scores(40 if crop[len(crop) // 2, len(crop[0]) // 2, 0] == 150 else 0)
    with patch.object(core, '_night_scores', side_effect=read), patch.object(P, 'lit_neighbors', return_value=(False, False)):
      self.assertIsNone(core._read_plate(image, (100, 90, 130, 138), True))
      image[60:101] = 12  # a 40 on its own
      self.assertEqual(core._read_plate(image, (100, 101, 130, 138), True).speed, 40)

  def test_work_zone_panel_above_a_limit_does_not_reject_it(self):
    core, image = self.core(), np.full((240, 240, 3), 120, np.uint8)
    image[100:138, 100:130], image[70:100, 100:130] = 200, (40, 90, 220)
    for certainty, expected in ((.82, 55), (.96, None)):  # route 2f, 7:13 and a real plate cut in half
      with patch.object(core, '_night_scores', side_effect=lambda c, q=certainty: scores(
          65 if len(c) < 25 else 55 if c[len(c) // 2, len(c[0]) // 2, 0] == 200 else 0, q if len(c) < 25 else .97)):
        read = core._read_plate(image, BOX, False)
        self.assertEqual(read and read.speed, expected)

  def test_minimum_plate_under_a_dark_electronic_limit_is_never_the_limit(self):
    image = np.full((240, 240, 3), 8, np.uint8)
    image[100:138, 100:130] = image[62:98, 100:130] = 180
    image[70:92, 107:123] = 8  # only the frame of the electronic sign is lit
    core = self.core()
    self.assertEqual(P.lit_neighbors(image, BOX), (True, False))
    with patch.object(core, '_night_scores', side_effect=lambda c: scores(40 if c[len(c) // 2, len(c[0]) // 2, 0] == 180 else 0)):
      self.assertIsNone(core._read_plate(image, BOX, True))

  def test_small_and_green_plates_are_not_read(self):
    core = self.core()
    with patch.object(core, '_night_scores', return_value=scores(65)) as read:
      self.assertEqual(core._read_plates(frame((200, 200, 200), 120), [(.8, 0, (100, 100, 114, 120))]), [])
      self.assertEqual(core._read_plates(frame((220, 220, 220), (60, 120, 10)), [(.8, 0, BOX)]), [])
      read.assert_not_called()
      self.assertTrue(core._in_view)

  def test_brightness_decides_night_and_dusk(self):
    core = self.core()
    for sky, night, dark in ((20, True, True), (90, False, True), (140, False, False)):
      core._read_plates(np.full((300, 300, 3), sky, np.uint8), [])
      self.assertEqual((core.night, core.dark), (night, dark))

  def test_night_model_reads_a_drawn_sign_as_a_probability(self):
    core = self.core()
    core.night_net, core.last_classifier_forward_count, core.last_classifier_forward_duration_s = core._load_night_net(), 0, 0.
    drawn = core._night_scores(frame((200, 200, 200), 20)[95:145, 95:135])
    self.assertEqual(drawn.shape, (19,))
    self.assertAlmostEqual(float(drawn.sum()), 1.)
    self.assertIsNone(self.core(metric=True)._load_night_net())

  def test_kilometer_signs_keep_the_shared_reader(self):
    core = self.core(metric=True)
    with patch.object(P.TrafficSignModelCore, 'observe', return_value=(100, .9, 2, 1)) as observe:
      self.assertEqual(core.observe(np.zeros((2, 2, 3), np.uint8), now=5.), (100, .9, 2, 1))
    observe.assert_called_once()


class TestLeftSide(unittest.TestCase):
  """A sign on the left shoulder is outside the detector's usual region."""

  def look(self, x, look_left):
    scene = np.full((1208, 1928, 3), (150, 140, 125), np.uint8)
    scene[300:350, x:x + 40] = 235
    scene[312:340, x + 8:x + 32:3] = 25

    def finder(core, region, origin_x, origin_y, width, height, minimum, min_x_ratio=P.model.MODEL_PROPOSAL_MIN_X_RATIO):
      rows, columns = np.nonzero(region[:, :, 0] == 235)
      if not len(rows):
        return []
      box = (origin_x + columns.min(), origin_y + rows.min(), origin_x + columns.max() + 1, origin_y + rows.max() + 1)
      return [(.8, 0, tuple(map(int, box)))] if (box[0] + box[2]) / 2 >= min_x_ratio * width else []

    core = P.PlateReaderCore(is_metric=False)
    core.look_left, core.v_ego = look_left, 20.
    with patch.object(P.model.VisionModelCore, '_collect_detector_classifier_proposals_from_region', finder), \
         patch.object(P.TrafficSignModelCore, '_collect_detector_classifier_proposals_from_region', finder), \
         patch.object(core, '_read_plate', side_effect=lambda frame, box, night: look(35, box=box)):
      core._detect_sign_from_detector_classifier(scene)
    return [read.box for read in core._reads]

  def test_finds_a_left_sign_only_when_looking_left(self):
    self.assertEqual(self.look(300, False), [])
    self.assertEqual(self.look(300, True), [(300, 300, 340, 350)])

  def test_a_sign_is_read_once_and_whole_wherever_it_is(self):
    # the usual region starts at 867, the left one ends at 925
    for x in (0, 300, 700, 826, 866, 867, 868, 880, 884, 886, 910, 1300, 1880):
      with self.subTest(x=x):
        boxes = self.look(x, True)
        self.assertEqual(len(boxes), 1)
        if not 826 < x < 867:
          self.assertEqual(boxes[0], (x, 300, x + 40, 350))


if __name__ == '__main__':
  unittest.main()
