"""A classic Bosch Honda found on the normal bus 1 wiring is fingerprinted there, without switching panda CAN1 to the
OBD port.

The OBD switch latches the panda's interruptRateCan2 fault on every boot, and panda_faults.py gives an Alpha Long
classic-Bosch car no exemption for it, so the car could not engage (Insight, 2026-12-11). StarPilot testing (4363daf5)
reads a classic Bosch car on the normal bus only; this is that path. Anything short of one exact classic-Bosch match
falls back to CAN fingerprinting on the normal bus; only an Accord whose EPS answers solely over OBD switches.
"""
from unittest.mock import patch

from opendbc.car import car_helpers, structs
from opendbc.car.can_definitions import CanData
from opendbc.car.honda.discovery import NORMAL_BUS_LAYOUT
from opendbc.car.honda.fingerprints import FW_VERSIONS
from opendbc.car.honda.hondacan import honda_checksum
from opendbc.car.honda.values import CAR
from opendbc.car.vin import VIN_UNKNOWN


def frame(bus, address, length, counter=0):
  dat = bytearray(length)
  dat[-1] = (counter & 0x3) << 4
  dat[-1] |= honda_checksum(address, None, dat)
  return CanData(address, bytes(dat), bus)


def car_fw(car):
  # One recorded version of every ECU this platform lists, as the normal bus 1 (non-OBD) query returns them
  return [structs.CarParams.CarFw(ecu=ecu, fwVersion=versions[0], address=address, subAddress=sub_address or 0,
                                  bus=1, brand='honda')
          for (ecu, address, sub_address), versions in FW_VERSIONS[car].items()]


class BoschBus:
  """Classic Bosch traffic: PT on bus 1, the stock ACC camera on bus 2."""
  def __init__(self):
    self.clock = 10.
    self.counter = 0
    self.switches = []

  def recv(self, wait_for_one=False):
    self.clock += .01
    self.counter += 1
    return [[frame(bus, address, length, self.counter) for (bus, address), length in NORMAL_BUS_LAYOUT.items()]]

  def send(self, rows):
    pass


def discover(fw):
  bus = BoschBus()
  with patch.dict(car_helpers.os.environ, {'FINGERPRINT': '', 'SKIP_FW_QUERY': '', 'DISABLE_FW_CACHE': ''}), \
       patch.object(car_helpers.time, 'monotonic', side_effect=lambda: bus.clock), \
       patch.object(car_helpers.time, 'sleep', side_effect=lambda seconds: setattr(bus, 'clock', bus.clock + seconds)), \
       patch.object(car_helpers, 'get_vin', return_value=(-1, -1, VIN_UNKNOWN)), \
       patch.object(car_helpers, 'get_fw_versions', return_value=fw) as normal, \
       patch.object(car_helpers, 'get_present_ecus', return_value=set()) as present, \
       patch.object(car_helpers, 'get_fw_versions_ordered', return_value=[]) as full:
    result = car_helpers.fingerprint(bus.recv, bus.send, bus.switches.append, None)
  return result, bus, normal, present, full


def test_insight_is_fingerprinted_on_the_normal_bus_without_obd_multiplexing():
  (candidate, _, _, _, source, exact), bus, normal, present, full = discover(car_fw(CAR.HONDA_INSIGHT))
  assert candidate == CAR.HONDA_INSIGHT and source == structs.CarParams.FingerprintSource.fw and exact
  assert bus.switches and set(bus.switches) == {False}, 'panda CAN1 must never be switched to the OBD port'
  normal.assert_called_once()
  assert normal.call_args.kwargs == {'query_brand': 'honda', 'normal_bus_only': True}
  present.assert_not_called()
  full.assert_not_called()


def test_bosch_without_an_exact_match_stays_on_the_normal_bus():
  # StarPilot 7.1 testing keeps a Honda found on the normal bus off the OBD port even without a firmware match: the
  # car is then fingerprinted from CAN, and the OBD switch (and its interruptRateCan2 latch) never happens.
  _, bus, normal, present, full = discover([])
  normal.assert_called_once()
  assert set(bus.switches) == {False}
  present.assert_not_called()
  full.assert_not_called()


def test_accord_without_its_obd_only_eps_reads_the_eps_over_obd():
  # The Accord EPS answers only through the OBD port, and its firmware family picks angle or torque steering
  fw = [fw for fw in car_fw(CAR.HONDA_ACCORD) if fw.ecu != 'eps']
  _, bus, normal, _, _ = discover(fw)
  assert True in bus.switches
  assert normal.call_count == 2 and normal.call_args.kwargs == {'query_brand': 'honda'}
