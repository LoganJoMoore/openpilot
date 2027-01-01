import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from openpilot.starpilot.speed_limits.vision import lamps as L, producer
from openpilot.starpilot.speed_limits.vision.model import cv2

BOX = (380, 300, 440, 400)
BLACK, YELLOW = (30, 30, 30), (60, 155, 205)
ON, DIM, OFF = (20, 150, 250), (38, 62, 97), (40, 45, 50)
SKY = (150, 140, 120)


def sign(lens, housing=BLACK, sky=SKY, behind=None, box=BOX):
  image = np.full((720, 960, 3), sky, np.uint8)
  x1, y1, x2, y2 = box
  w = x2 - x1
  if behind is not None:
    x, color = behind
    image[y1 - 60:y1 - 30, x:x + 24] = color
  image[y1:y2, x1:x2] = 190
  image[y1 + 40:y2 - 20, x1 + 12:x2 - 12:3] = 40
  cv2.rectangle(image, (x1 + w // 2 - 24, y1 - 54), (x1 + w // 2 + 24, y1 - 6), housing, -1)
  cv2.circle(image, (x1 + w // 2, y1 - 30), 11, lens, -1)
  return image


def moved(n):
  return tuple(value + 3 * n for value in BOX)


class LampsTest(unittest.TestCase):
  def looks(self, pictures, step=.15):
    watch = L.Watch()
    return [watch.look(picture, BOX, 10 + step * i) for i, picture in enumerate(pictures)]

  def test_a_lamp_that_goes_on_and_off(self):
    for lens in (ON, DIM):
      with self.subTest(lens=lens):
        self.assertTrue(self.looks([sign(OFF), sign(lens), sign(OFF), sign(lens)])[-1])

  def test_sun_on_the_housing_never_blinks(self):
    self.assertFalse(any(self.looks([sign(OFF, YELLOW)] * 20)))  # route 4c, 32:33
    self.assertFalse(any(self.looks([sign(ON)] * 20)))  # nor does anything else that is always there

  def test_something_bright_passing_behind(self):
    pictures = [sign(OFF, behind=(300 + 40 * i, YELLOW)) for i in range(6)]
    self.assertFalse(any(self.looks(pictures)))

  def test_lights_of_cars_at_night(self):
    dark = (8, 8, 8)
    for light in ((40, 60, 200), (30, 60, 90)):  # a brake light, and a far one
      with self.subTest(light=light):
        self.assertFalse(any(self.looks([sign(dark, dark, dark), sign(light, dark, dark)] * 4)))

  def test_a_flash_between_two_looks_while_the_sign_moves(self):
    def picture(n):
      return sign(ON if n in (4, 5) else OFF, box=moved(n))

    def run(earlier):
      watch = L.Watch()
      return [watch.look(picture(n), moved(n), 10 + .05 * n,
                         [(10 + .05 * m, lambda *_, m=m: picture(m)) for m in range(max(0, n - 4), n)] if earlier else ()) for n in (0, 3, 6, 9)]

    self.assertFalse(any(run(False)))
    self.assertEqual(run(True), [False, False, True, True])

  def test_a_flash_just_before_the_first_look(self):
    watch = L.Watch()
    earlier = [(10 + .05 * m, lambda *_, m=m: sign(ON if m < 2 else OFF, box=moved(m))) for m in range(4)]
    self.assertTrue(watch.look(sign(OFF, box=moved(4)), moved(4), 10.2, earlier))

  def test_an_overwritten_picture_is_skipped(self):
    self.assertFalse(L.Watch().look(sign(OFF), BOX, 10., [(9.95, lambda *_: None), (9.9, lambda *_: sign(OFF))]))

  def test_the_next_sign_starts_over(self):
    watch = L.Watch()
    for i, lens in enumerate((OFF, ON, OFF, ON)):
      flashing = watch.look(sign(lens), BOX, 10 + .15 * i)
    self.assertTrue(flashing)
    self.assertFalse(watch.look(sign(OFF), BOX, 12.))


class RecentPicturesTest(unittest.TestCase):
  def test_collects_what_came_since_and_follows_the_camera(self):
    waiting = [('a', 1_000_000_000, 1), ('b', 1_050_000_000, 2), ('c', 1_100_000_000, 3)]
    clients = []

    def connect():
      clients.append(SimpleNamespace(connect=lambda block: None, is_connected=lambda: True))
      return clients[-1]

    recent, camera = producer.RecentPictures(), object()
    with patch.object(producer, '_camera_buffer', side_effect=lambda client, wait: waiting.pop(0) if waiting else None), \
         patch.object(producer, '_convert_camera_buffer', side_effect=lambda info, rows: (info[0], info[1], info[2])), \
         patch.object(producer, 'clock_pair_ns', return_value=(0, 1_680_000_000)):
      recent.collect(camera, connect)
      earlier = recent.before(1_100_000_000, 500_000_000)
      self.assertEqual([time for time, _ in earlier], [.5, .55])
      self.assertEqual([picture(0, 9) for _, picture in earlier], [None, 'b'])  # the first is too old to trust its memory
      recent.collect(camera, connect)
      self.assertEqual(len(clients), 1)
      recent.collect(object(), connect)
      self.assertEqual((len(clients), len(recent.infos)), (2, 0))

  def test_far_behind_starts_again_at_the_newest(self):
    recent = producer.RecentPictures()
    client = SimpleNamespace(connect=lambda block: None, is_connected=lambda: True)
    with patch.object(producer, '_camera_buffer', return_value=('a', 1_000_000_000, 1)):
      recent.collect(object(), lambda: client)
    self.assertEqual((recent.client, len(recent.infos)), (None, 0))

  def test_some_rows_are_the_same_as_in_the_whole_picture(self):
    width, height, stride = 64, 48, 80
    data = np.random.default_rng(1).integers(0, 255, stride * height * 3 // 2, np.uint8)
    info = SimpleNamespace(data=data), 5, 1, stride, width, height, stride * height
    whole = producer._convert_camera_buffer(info)[0]
    for rows, first, last in (((11, 21), 10, 22), ((-9, 7), 0, 8), ((40, 99), 40, 48), ((60, 70), 0, 0)):
      part = producer._convert_camera_buffer(info, rows)[0]
      np.testing.assert_array_equal(part[first:last], whole[first:last])
      self.assertFalse(part[:first].any() or part[last:].any())

  def test_without_a_connection_there_are_none(self):
    recent = producer.RecentPictures()
    recent.collect(object(), lambda: SimpleNamespace(connect=lambda block: None, is_connected=lambda: False))
    self.assertEqual(recent.before(1_000_000_000, 0), [])


if __name__ == '__main__':
  unittest.main()
