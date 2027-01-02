import math
import unittest

import numpy as np

from openpilot.starpilot.speed_limits.vision import other_road
from openpilot.starpilot.speed_limits.vision.other_road import OtherRoad
from openpilot.starpilot.speed_limits.vision.sign_reader import Look

MPH = .44704
FOCAL, SIZE = 1141.5, (1344, 760)
AHEAD = np.arange(0., 130., 4.)


def drive(signs, mph, *, turning=0., yaw=-.06, edges=(-6., 6.), seconds=2., start=70., step=.15):
  """signs: (number, m to the right of the car's lane, which bends as the car turns). The car drives toward them
  -> the rule, fed as in the car, and the looks."""
  road, looks, v = OtherRoad(), [], mph * MPH
  road.camera_yaw = yaw
  x = y = heading = 0.
  bend = turning / v
  around = bend * start
  post = (math.sin(around) / bend, (1 - math.cos(around)) / bend) if turning else (start, 0.)
  curve = bend * AHEAD ** 2 / 2
  for i in range(int(seconds / .01)):
    t = 100 + i * .01
    if i % 5 == 0:
      road.add_motion(t, v, turning)
    if i % round(step * 100) == 0:
      road.add_edges(other_road.Edges(t, (AHEAD, edges[0] + curve), (AHEAD, edges[1] + curve)))
      for number, side in signs:
        dx, dy = post[0] - side * math.sin(around) - x, post[1] + side * math.cos(around) - y
        direction = math.atan2(dy, dx) - heading - yaw
        center = SIZE[0] / 2 + FOCAL * math.tan(direction)
        width = .9 * FOCAL / max(math.hypot(dx, dy), 5)
        if 0 < center < SIZE[0]:
          left, right = round(center - width / 2), round(center + width / 2)
          looks.append(Look(t, {('limit', number): .9}, .02, (left, 300, right, 300 + round(width * 1.25))))
    x, y, heading = x + v * .01 * math.cos(heading), y + v * .01 * math.sin(heading), heading + turning * .01
  return road, looks, v


class TestOtherRoad(unittest.TestCase):
  def doubted(self, signs, mph, number=None, **how):
    road, looks, v = drive(signs, mph, **how)
    return road.doubted(number or signs[0][0], looks, *SIZE, v)

  def test_highway_sign_seen_from_the_frontage_road(self):
    self.assertTrue(self.doubted([(60, -15.)], 40, start=50))

  def test_side_road_sign_seen_from_the_highway(self):
    self.assertTrue(self.doubted([(25, 20.)], 70, start=90))

  def test_sign_of_the_own_road(self):
    for mph, side in ((40, 9.), (40, -9.), (60, 8.)):
      self.assertFalse(self.doubted([(25 if mph < 50 else 40, side)], mph))
      self.assertFalse(self.doubted([(80, side)], mph))

  def test_far_sign_near_the_own_speed_is_taken(self):
    self.assertFalse(self.doubted([(55, 20.)], 67, start=90))
    self.assertFalse(self.doubted([(25, 17.)], 38, start=50))

  def test_a_lower_limit_has_to_be_further_out(self):
    self.assertFalse(self.doubted([(25, 15.5)], 45, start=60))
    self.assertTrue(self.doubted([(65, 15.5)], 45, start=60))

  def test_place_is_right_in_a_bend(self):
    for turning in (-.1, .1):
      road, looks, _ = drive([(60, 15.)], 40, turning=turning, start=80)
      self.assertAlmostEqual(road._outside(looks, SIZE[0], FOCAL)[0], 9., delta=1.5)
      self.assertFalse(self.doubted([(25, 6.)], 45, turning=turning, start=60))

  def test_one_near_sign_with_the_number_is_enough(self):
    self.assertFalse(self.doubted([(60, -17.), (60, 8.)], 40, start=50))

  def test_slow_car_may_be_turning_there(self):
    self.assertFalse(self.doubted([(60, 20.)], 15, start=30))

  def test_anything_unknown_keeps_the_sign(self):
    road, looks, v = drive([(60, -15.)], 40, start=50)
    self.assertTrue(road.doubted(60, looks, *SIZE, v))
    self.assertFalse(road.doubted(60, looks, *SIZE, None))
    self.assertFalse(road.doubted(60, looks, 1000, 760, v))
    self.assertFalse(road.doubted(60, [], *SIZE, v))
    road.camera_yaw = None
    self.assertFalse(road.doubted(60, looks, *SIZE, v))
    road.camera_yaw = -.06
    motion, edges = road.motion.copy(), road.edges.copy()
    road.edges.clear()
    self.assertFalse(road.doubted(60, looks, *SIZE, v))
    road.edges = edges
    road.motion = type(motion)(m for m in motion if not 100.5 < m[0] < 101.2)
    self.assertFalse(road.doubted(60, looks, *SIZE, v))
    road.clear()
    self.assertFalse(road.doubted(60, looks, *SIZE, v))

  def test_held_limit_is_taken_when_the_car_speeds_up_to_it(self):
    road = OtherRoad()
    road.hold(60, .9, 5, 100.)
    self.assertIsNone(road.take_after_all(40 * MPH, 101.))
    held = road.take_after_all(47.5 * MPH, 110.)
    self.assertEqual(held.speed, 60)
    self.assertIsNone(road.take_after_all(60 * MPH, 111.))

  def test_held_limit_is_taken_when_the_car_slows_down_to_it(self):
    road = OtherRoad()
    road.hold(45, .9, 5, 100.)
    self.assertIsNone(road.take_after_all(58 * MPH, 101.))
    self.assertEqual(road.take_after_all(54 * MPH, 110.).speed, 45)

  def test_a_limit_far_below_the_speed_is_held_wherever_the_sign_stands(self):
    for mph, number in ((77, 30), (60, 35), (73, 25)):  # an exit, a side road, a road next to the highway
      self.assertTrue(self.doubted([(number, 5.)], mph))
      road, looks, v = drive([(number, 5.)], mph)
      road.camera_yaw = None
      self.assertTrue(road.doubted(number, looks[-1:], *SIZE, v))
    for mph, number in ((64, 45), (74, 45), (58, 35), (48, 25), (40, 20)):
      self.assertFalse(self.doubted([(number, 5.)], mph))
    road = OtherRoad()
    road.hold(30, .9, 5, 100.)
    self.assertIsNone(road.take_after_all(55 * MPH, 105.))
    self.assertEqual(road.take_after_all(39 * MPH, 112.).speed, 30)

  def test_two_looks_are_not_enough_to_know(self):
    road, looks, v = drive([(60, -15.)], 40, start=50)
    self.assertIsNone(road.doubted(60, looks[-2:], *SIZE, v))
    self.assertFalse(road.doubted(50, [Look(look.time, {('limit', 50): .9}, .02, look.box) for look in looks[-2:]], *SIZE, v))

  def test_looks_that_read_another_number_help_to_place_the_sign(self):
    road, looks, v = drive([(25, 20.)], 70, start=90)
    mixed = [look if i % 3 == 2 else Look(look.time, {('limit', 75): .6}, .02, look.box) for i, look in enumerate(looks)]
    self.assertTrue(road.doubted(25, mixed, *SIZE, v))
    self.assertFalse(road.doubted(45, mixed, *SIZE, v))

  def test_waiting_ends_with_the_limit(self):
    road = OtherRoad()
    road.wait(60, .9, 2, 100.)
    road.wait(60, .95, 3, 100.3)
    self.assertIsNone(road.waited(100.5))
    self.assertEqual(road.waited(100.75).confidence, .95)
    self.assertIsNone(road.waited(101.))

  def test_a_held_sign_stays_held_when_the_speed_dips_a_little(self):
    road, looks, v = drive([(45, 22.)], 60, start=70)
    self.assertFalse(road.doubted(45, looks, *SIZE, v - 2 * MPH))
    self.assertTrue(road.doubted(45, looks, *SIZE, v))
    road.hold(45, .9, 5, 102.)
    self.assertTrue(road.doubted(45, looks, *SIZE, v - 2 * MPH))
    self.assertFalse(road.doubted(45, looks, *SIZE, v - 6 * MPH))

  def test_held_limit_is_forgotten(self):
    road = OtherRoad()
    road.hold(60, .9, 5, 100.)
    self.assertIsNone(road.take_after_all(58 * MPH, 121.))
    self.assertIsNone(road.held)


if __name__ == '__main__':
  unittest.main()
