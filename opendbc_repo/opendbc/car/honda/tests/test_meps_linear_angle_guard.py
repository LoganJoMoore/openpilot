"""openpilot's backstop cross-check of the EPS linear angle (0x6A2 bytes 0-1) against the published angle of the same frame.

Biscuit-Labs#149: the Fit's 0x15 image published theta = -1.0 x 0x156; the gross check refuses to steer while the two
disagree. Fit route 00000022 (12-04): the EPS latched its reference ~29 deg off at boot and re-aligned itself 22 s later; the
check must follow that re-align, never outlast it (the removed mirror latch refused the rest of the drive).
"""
import numpy as np
import pytest

from opendbc.car.honda.meps.linear_angle import LinearAngle, MSG, MISMATCH_FRAMES, GROSS_DEG, GROSS_REL


class CP:
  def __init__(self):
    self.ts_nanos = {MSG: {"COUNTER": 0}}
    self.vl = {MSG: {}}
    self.t = 0

  def frame(self, linear, published, ref_latched=1):
    self.t += 10_000_000
    self.ts_nanos[MSG]["COUNTER"] = self.t
    self.vl[MSG] = {"LINEAR_ANGLE": linear, "PUBLISHED_ANGLE": published, "REF_LATCHED": ref_latched}
    return self


def feed(la, cp, frames):
  reason = ""
  for linear, published in frames:
    reason = la.update(cp.frame(linear, published), 0x15)
  return reason


def test_sign_error_refuses_while_it_lasts():
  la, cp = LinearAngle(True), CP()
  assert feed(la, cp, [(1.0, 1.0)] * 5) == "" and la.steer_ok
  # the 12-01 Fit: published turns left while the EPS's linear angle turns right
  assert feed(la, cp, [(-14.0, 16.7)] * MISMATCH_FRAMES) == "linear_angle_mismatch"
  assert not la.steer_ok
  # a sign error keeps tripping across the range, both directions
  for pub in (-200.0, -30.0, -8.0, 8.0, 30.0, 200.0):
    assert feed(la, cp, [(-pub, pub)] * MISMATCH_FRAMES) == "linear_angle_mismatch" and not la.steer_ok, pub


def test_boot_offset_then_eps_realign_steers_again():
  # Fit route 00000022: linear - published ~ +29 deg from boot, the wheel crosses center (opposite signs), then the EPS's
  # own guard re-aligns its reference near center and the angles agree
  la, cp = LinearAngle(True), CP()
  drive = [(p + 29.0, p) for p in [x / 2 for x in range(-60, 61)]]     # -30 .. +30 deg published, through center
  assert feed(la, cp, drive) == "linear_angle_mismatch" and not la.steer_ok
  assert feed(la, cp, [(4.6, 4.3)]) == "" and la.steer_ok              # 22.31 s: the EPS re-aligned
  assert feed(la, cp, [(p * 0.98, p) for p in range(-90, 91)]) == "" and la.steer_ok


def test_short_mismatch_blip_does_not_trip():
  la, cp = LinearAngle(True), CP()
  pub = 20.0
  bad = pub + GROSS_DEG + pub * GROSS_REL + 1.0
  assert feed(la, cp, [(bad, pub)] * (MISMATCH_FRAMES - 1) + [(pub, pub)]) == "" and la.steer_ok


def test_small_angles_of_opposite_sign_are_not_a_fault():
  la, cp = LinearAngle(True), CP()
  assert feed(la, cp, [(-4.5, 4.5)] * 300) == "" and la.steer_ok


def test_gross_mismatch_is_temporary():
  la, cp = LinearAngle(True), CP()
  pub = 40.0
  bad = pub + GROSS_DEG + pub * GROSS_REL + 1.0
  assert feed(la, cp, [(bad, pub)] * MISMATCH_FRAMES) == "linear_angle_mismatch" and not la.steer_ok
  assert feed(la, cp, [(pub, pub)]) == "" and la.steer_ok


def test_pre_latch_frames_are_not_checked():
  la, cp = LinearAngle(True), CP()
  for _ in range(50):
    la.update(cp.frame(-20.0, 20.0, ref_latched=0), 0x15)
  assert la.gross_frames == 0 and la.fault_reason == "linear_angle_not_aligned"


# Two of the fleet's variable racks, as published angle -> rack-linear angle (deg, published >= 0):
#  - RDX 39990-TJB-A220: no table in the image; the 0x18F rate word per deg/s of published angle, measured on the road.
#    The published angle runs 23 % fast at lock, the most of any rack read.
#  - Insight 39990-TXM-A040: the firmware's position table (X raw 0.1 deg, Y Q14 divisor), published = raw * 2**14 / Y.
_RDX_RATE_WORD_BP = [0, 15, 30, 45, 60, 75, 90, 105, 480]
_RDX_RATE_WORD = [7.80, 7.83, 7.94, 8.24, 8.64, 9.06, 9.41, 9.60, 9.58]
_INSIGHT_X = [0, 43, 88, 130, 175, 219, 263, 306, 351, 441, 671, 914, 1166, 1297, 1348, 1401, 1454, 1507, 1559, 1613,
              1664, 1718, 1771, 1823, 2217, 2610, 3005, 3402, 3798, 5515]
_INSIGHT_Y = [17613, 17613, 18022, 17886, 17971, 17981, 17988, 17964, 18022, 18084, 18269, 18631, 19026, 19226, 19313,
              19387, 19442, 19523, 19583, 19636, 19692, 19745, 19798, 19839, 20113, 20317, 20474, 20593, 20702, 20989]


def _rdx_linear(published):
  steps = int(published * 20)  # integrate d(linear)/d(published) = word / word(0) in 0.05 deg steps
  return sum(np.interp((i + 0.5) / 20, _RDX_RATE_WORD_BP, _RDX_RATE_WORD) / _RDX_RATE_WORD[0] / 20 for i in range(steps))


def _insight_linear(published):
  raws = np.linspace(0, _INSIGHT_X[-1], 20001)
  pubs = raws * (1 << 14) / np.interp(raws, _INSIGHT_X, _INSIGHT_Y) / 10
  return float(np.interp(published, pubs, raws * (1 << 14) / _INSIGHT_Y[0] / 10))


@pytest.mark.parametrize("rack", [_rdx_linear, _insight_linear], ids=["rdx_tjb_a220", "insight_txm_a040"])
def test_every_linear_angle_rack_passes_across_its_range(rack):
  # published -> linear on a variable rack never flips sign and stays inside the gross limit, out to lock
  table = {p / 2: rack(p / 2) for p in range(0, 961)}
  la, cp = LinearAngle(True), CP()
  sweep = [p / 2 for p in range(-960, 961)] + [p / 2 for p in range(960, -961, -1)]
  for published in sweep:
    linear = float(np.copysign(table[abs(published)], published))
    for _ in range(MISMATCH_FRAMES):
      assert la.update(cp.frame(linear, published), 0x15) == "", published
  assert la.steer_ok
