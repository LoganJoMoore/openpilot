import re
from pathlib import Path

import numpy as np

from opendbc.car.honda.angle_profiles import MAX_ANGLE_PROFILE, ANGLE_PROFILES, CAR_ROWS, OWN_GEOMETRY, PANDA_ROWS, own_angle_limit, vm_angle_limit

HONDA_H = Path(__file__).parents[3] / "safety" / "modes" / "honda.h"
SPEEDS = np.linspace(5., 40., 71)


def test_rows_match_panda():
  rows = re.findall(r"\{\.slip_factor = (-?[\d.]+), \.steer_ratio = ([\d.]+), \.wheelbase = ([\d.]+)\}", HONDA_H.read_text())
  assert 1 <= len(rows) <= MAX_ANGLE_PROFILE   # 4-bit field (bits 15:13 + bit 8)
  assert sorted(PANDA_ROWS) == list(range(1, len(rows) + 1))
  for index, (slip, sr, wb) in enumerate(rows, start=1):
    row = PANDA_ROWS[index]
    assert row.index == index
    assert (row.slip_factor, row.steer_ratio, row.wheelbase) == (float(slip), float(sr), float(wb))


def test_every_platform_has_its_own_model_and_a_row():
  assert set(CAR_ROWS) == set(OWN_GEOMETRY) == set(ANGLE_PROFILES)
  assert set(CAR_ROWS.values()) == set(PANDA_ROWS)   # no unused rows


def test_shared_rows_never_looser_and_at_most_10_percent_tighter():
  for car, geometry in OWN_GEOMETRY.items():
    row = ANGLE_PROFILES[car]
    ratio = np.array([vm_angle_limit(v, row, accel=3.6) / own_angle_limit(v, geometry, accel=3.6) for v in SPEEDS])
    assert ratio.max() <= 1.0 + 1e-9, (car, ratio.max())
    assert ratio.min() >= 0.90, (car, ratio.min())


def test_eps_clamp_at_least_1_1_x_panda():
  # each EPS clamp is its own model at 4.0 m/s^2; panda is the row at 3.6
  for car, geometry in OWN_GEOMETRY.items():
    row = ANGLE_PROFILES[car]
    ratio = np.array([own_angle_limit(v, geometry) / vm_angle_limit(v, row) for v in SPEEDS])
    assert ratio.min() >= 1.1, (car, ratio.min())


# The Clarity's panda rule before it had a row (honda.h honda_angle_accel_limit_linear, removed): 0.9 x its EPS's 4.0 m/s^2
# clamp table in the linear unit, deg, held as 1/v^2 past 80 m/s, times the car-to-car spread (K_us 0.00049 / 0.00062).
_CLARITY_V = [1.0, 4.13, 4.25, 4.5, 4.75, 5., 8., 10., 12., 16., 20., 25., 30., 32.5, 35., 37.5, 40., 45., 50., 60., 80.]
_CLARITY_LIM = [578.36, 578.30, 546.10, 486.34, 434.20, 390.11, 156.61, 102.65, 73.63, 44.91, 31.47, 22.85, 18.15,
                15.45, 13.35, 11.64, 10.22, 8.05, 6.52, 4.53, 2.56]


def test_clarity_row_near_its_old_rule():
  # the row is the Clarity's measured geometry (SR 17.38), like every row, not a fit under the rule it replaced. 5-30 m/s,
  # at the table's knots (between knots the table interpolated linearly, which overstated its own 3.6 m/s^2: 1/v^2 is
  # convex): within -10 % / +3 % of that rule (+2.3 % at 5-12 m/s, where the measured ratio is above the old fit). Past
  # 30 m/s the old table stopped growing (its EPS clamp table ends at 30 m/s) and the row is the vehicle model's
  # 3.6 m/s^2. Everywhere from 5 to 40 m/s the EPS's own clamp (the table / 0.9, no spread) stays wider.
  from opendbc.car.honda.values import CAR
  row = ANGLE_PROFILES[CAR.HONDA_CLARITY]
  assert row.steer_ratio == OWN_GEOMETRY[CAR.HONDA_CLARITY].steer_ratio == 17.38
  for v, lim in zip(_CLARITY_V, _CLARITY_LIM, strict=True):
    if 5. <= v <= 30.:
      old = lim * (1 + 0.00049 * v * v) / (1 + 0.00062 * v * v)
      assert 0.90 <= vm_angle_limit(v, row) / old <= 1.03, v
  for v in np.linspace(5., 40., 71):
    assert vm_angle_limit(v, row) <= float(np.interp(v, _CLARITY_V, _CLARITY_LIM)) / 0.9, v
