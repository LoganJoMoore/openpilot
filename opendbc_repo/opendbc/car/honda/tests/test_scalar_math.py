import math
import random
import unittest
from unittest.mock import patch

import numpy as np

from opendbc.car.honda import stock_aol
from opendbc.car.honda.scalar_math import clip, interp

TABLES = (
  ([0.0, 13.4, 22.4, 31.3, 40.2], [0.0, 0.049, 0.136, 0.267, 0.441]),
  ([-0.2, 2.0], [0, 1600]),
  ((5., 15., 25.), (2.4, .6, .31)),
)


def same(a, b):
  return type(a) is type(b) and np.asarray(a).tobytes() == np.asarray(b).tobytes()


class TestScalarMath(unittest.TestCase):
  def test_interp_matches_numpy_exactly(self):
    rng = random.Random(0)
    for xp, fp in TABLES:
      xs = [rng.uniform(xp[0] - 3, xp[-1] + 3) for _ in range(2000)] + [float(x) for x in xp] + [math.inf, -math.inf, math.nan, 7]
      for x in xs + [np.float64(x) for x in xs]:
        self.assertTrue(same(interp(x, xp, fp), np.interp(x, xp, fp)), (x, xp))
    self.assertTrue(same(interp(np.array([1., 2.]), *TABLES[0]), np.interp(np.array([1., 2.]), *TABLES[0])))

  def test_clip_matches_numpy_exactly(self):
    rng = random.Random(0)
    values = [0.0, -0.0, 1.0, math.inf, -math.inf, math.nan, 3] + [rng.uniform(-6, 6) for _ in range(300)]
    bounds = [0, 0.0, -0.0, 1, 5.0, -5.0, math.inf, np.float64(2.5)] + [rng.uniform(-6, 6) for _ in range(8)]
    for v in values + [np.float64(v) for v in values]:
      for lo in bounds:
        for hi in bounds:
          self.assertTrue(same(clip(v, lo, hi), np.clip(v, lo, hi)), (v, lo, hi))


class TestQualificationCycle(unittest.TestCase):
  def test_asked_once_per_cycle_and_fresh_in_the_next(self):
    cp, other = object(), object()
    with patch.object(stock_aol, '_qualified', side_effect=lambda cp, marked_only: marked_only) as check:
      for cycle in (1, 2):
        with stock_aol.qualification_cycle(cp):
          for _ in range(5):
            self.assertTrue(stock_aol.qualified(cp, marked_only=True))
            self.assertFalse(stock_aol.qualified(cp))
        self.assertEqual(check.call_count, 2 * cycle)
      with stock_aol.qualification_cycle(cp):
        stock_aol.qualified(other)
        stock_aol.qualified(other)
      self.assertEqual(check.call_count, 6)
      stock_aol.qualified(cp)
      stock_aol.qualified(cp)
      self.assertEqual(check.call_count, 8)

  def test_cycle_ends_after_an_error(self):
    cp = object()
    with self.assertRaises(RuntimeError), stock_aol.qualification_cycle(cp):
      raise RuntimeError
    self.assertIsNone(stock_aol._cycle.get())


if __name__ == '__main__':
  unittest.main()
