"""Native-first brake race while the driver is steering: an ordinary disengage, never controlsMismatch.

Route 0000010b--3262412ce5 at 2743.629 s (Accord, safety word 2083): the driver is on the wheel
(steeringPressed, steerOverride) when the brake frame reaches the panda ahead of Card's CAN batch.
A Honda openpilot-long grant withdraws only LONG when controls_allowed is withdrawn, and steering
does not cause that drop, so the withdrawal is ordinary and the disengage is the ordinary
pedalPressed user disable. The negative case pins the boundary: a real authority loss (a hardware
denial withdrawing the LAT grant with LONG) must keep raising controlsMismatch during steering.
Same full parser/Card/SelfdriveD/Controls/native harness as the recovery lifecycle.
"""
import unittest
from typing import cast

from opendbc.car.honda.values import CAR
from openpilot.starpilot.aol.tests.honda_native_fixture import honda_native_pair
from openpilot.starpilot.aol.tests import test_honda_recovery_lifecycle as lifecycle


class TestHondaBrakeNativeFirstSteering(unittest.TestCase):
  # Borrows the caller through its module: importing or subclassing the class would re-run every recovery case.
  run_current_caller = lifecycle.TestHondaCurrentCaller.run_current_caller

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.honda_native_origins = cls.enterClassContext(honda_native_pair())

  def run_crv(self, **kwargs):
    # the borrowed method only uses TestCase asserts and honda_native_origins, which this class has too
    caller = cast(lifecycle.TestHondaCurrentCaller, self)
    lifecycle.TestHondaCurrentCaller.run_current_caller(caller, candidate=CAR.HONDA_CRV_5G, word=2083, alpha=True,
                                                        alternate_brake=True, **kwargs)

  # The steering override (50-56) overlaps the brake race: the panda's brake frame lands at tick 50 and Card's
  # parser first sees the brake at 52-56. With the unpatched withdrawal classification the LONG-only denial reads
  # as an unexplained authority loss: critical + controlsMismatch for the one frame between the two reads.
  def test_steering_override_during_native_first_brake(self):
    self.run_crv(brake_race=True, override=True, override_window=(50, 57), pedal_tick=52)

  # A relay denial withdraws the LAT grant with LONG. Unlike the brake race that is a real authority loss: the
  # ordinary withdrawal is refused (the LAT grant is gone) and the controlsMismatch must survive the driver
  # steering. The CR-V script is engaged from 21 to the brake at 50: steering 35-49, relay fault at 40, the
  # mismatch read at 41, and the drive ends there.
  def test_relay_fault_during_steering_override(self):
    self.run_crv(fault='relay', relay_tick=40, override=True, override_window=(35, 50), mismatch_tick=41)
