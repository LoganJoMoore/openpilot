"""np.clip and np.interp for one number at a time, without NumPy's per-call overhead.

Same result, same np.float64 type. Anything unusual (arrays, NaN, infinities, ties with a bound) goes to NumPy.
"""
import math
from bisect import bisect_right

import numpy as np

_FLOAT = (float, np.float64)
_NUMBER = (float, np.float64, int)


def clip(value, lower, upper):
  if type(value) in _FLOAT and type(lower) in _NUMBER and type(upper) in _NUMBER and lower < upper and math.isfinite(value):
    if lower < value < upper:
      return np.float64(value)
    if value < lower and lower != 0:
      return np.float64(lower)
    if value > upper and upper != 0:
      return np.float64(upper)
  return np.clip(value, lower, upper)


def interp(x, xp, fp):
  if type(x) in _FLOAT and type(xp) in (list, tuple) and len(xp) == len(fp) and len(xp) > 1 and math.isfinite(x):
    if x >= xp[-1]:
      return np.float64(fp[-1])
    if x <= xp[0]:
      return np.float64(fp[0])
    j = bisect_right(xp, x) - 1
    left = xp[j]
    if x == left:
      return np.float64(fp[j])
    return np.float64((fp[j + 1] - fp[j]) / (xp[j + 1] - left) * (x - left) + fp[j])
  return np.interp(x, xp, fp)
