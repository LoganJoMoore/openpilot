"""Clear Dashboard Faults (HondaClearDashFaults, ported from nrdr-development's NrdrClearDashFaults) through the real controller.

A Nidec car with openpilot longitudinal sends its own ACC_HUD and copies the radar's fault fields into it; a failed LKAS
camera makes the radar set FCM_PROBLEM / ICONS, which then light the CMBS and brake-system lamps. With the setting on the
four fields go out as 0; off (or no setting attached) the frame is byte-identical to before.
"""
import pytest

from opendbc.can import CANParser
from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.honda import hondacan
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, DBC, HondaFlags

ACC_HUD_ADDR = 0x30C
# the tester Clarity's radar ACC_HUD (bus 2, 12-07): FCM_PROBLEM 1, ICONS 3; FCM_OFF bits set too to cover every field
RADAR_FAULTS = {'FCM_OFF': 1, 'FCM_OFF_2': 1, 'FCM_PROBLEM': 1, 'ICONS': 3}


class Setting:
  def __init__(self, value):
    self.value = value

  def current(self):
    return self.value


def acc_hud_frame(identity, setting, faults=RADAR_FAULTS, enabled=True):
  cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
  assert cp.openpilotLongitudinalControl
  ci = CarInterface(cp)
  ci.update([])
  ci.CS.out = structs.CarState(vEgo=20.0)
  ci.CS.out.cruiseState.available = True
  ci.CS.acc_hud = {**dict(ci.CS.acc_hud), **faults}
  if setting is not None:
    ci.CC.dash_fault_settings = setting
  cc = structs.CarControl(enabled=enabled, longActive=enabled, latActive=enabled)
  _, frames = ci.apply(cc.as_reader(), 10_000_000_000)
  acc = [f for f in frames if f[0] == ACC_HUD_ADDR and f[2] == ci.CC.CAN.pt]
  assert len(acc) == 1
  decoder = CANParser(DBC[identity][Bus.pt], [("ACC_HUD", 10)], ci.CC.CAN.pt)
  assert decoder.update([(10_000_000_000, frames)])
  return bytes(acc[0][1]), dict(decoder.vl["ACC_HUD"]), cp


@pytest.mark.parametrize("enabled", (False, True))
def test_clarity_off_copies_the_radar_faults_unchanged(enabled):
  raw_none, decoded, cp = acc_hud_frame(CAR.HONDA_CLARITY, None, enabled=enabled)
  assert not cp.flags & HondaFlags.BOSCH
  for name, value in RADAR_FAULTS.items():
    assert decoded[name] == value, name
  raw_off, _, _ = acc_hud_frame(CAR.HONDA_CLARITY, Setting(False), enabled=enabled)
  assert raw_off == raw_none, "setting off must be byte-identical to no setting"


@pytest.mark.parametrize("enabled", (False, True))
def test_clarity_on_clears_only_the_fault_fields(enabled):
  _, off, _ = acc_hud_frame(CAR.HONDA_CLARITY, Setting(False), enabled=enabled)
  _, on, _ = acc_hud_frame(CAR.HONDA_CLARITY, Setting(True), enabled=enabled)
  for name in hondacan.NIDEC_DASH_FAULT_FIELDS:
    assert on[name] == 0, name
  ignore = {*hondacan.NIDEC_DASH_FAULT_FIELDS, 'CHECKSUM'}
  assert {k: v for k, v in on.items() if k not in ignore} == {k: v for k, v in off.items() if k not in ignore}
  # fields openpilot never copied from the radar stay 0 either way
  assert on['ACC_PROBLEM'] == off['ACC_PROBLEM'] == 0
  assert on['BRAKE_SYSTEM_ICON'] == off['BRAKE_SYSTEM_ICON'] == 0


def test_clarity_on_with_a_healthy_radar_is_unchanged():
  healthy = dict.fromkeys(RADAR_FAULTS, 0)
  raw_off, _, _ = acc_hud_frame(CAR.HONDA_CLARITY, Setting(False), faults=healthy)
  raw_on, _, _ = acc_hud_frame(CAR.HONDA_CLARITY, Setting(True), faults=healthy)
  assert raw_on == raw_off


def test_setting_follows_a_change_mid_drive():
  setting = Setting(False)
  cp = CarInterface.get_params(CAR.HONDA_CLARITY, gen_empty_fingerprint(), [], True, False, False)
  ci = CarInterface(cp)
  ci.update([])
  ci.CS.out = structs.CarState(vEgo=20.0)
  ci.CS.acc_hud = {**dict(ci.CS.acc_hud), **RADAR_FAULTS}
  ci.CC.dash_fault_settings = setting
  decoder = CANParser(DBC[CAR.HONDA_CLARITY][Bus.pt], [("ACC_HUD", 10)], ci.CC.CAN.pt)
  seen = []
  t = 10_000_000_000
  for frame in range(40):
    setting.value = frame >= 20
    _, frames = ci.apply(structs.CarControl(enabled=True, longActive=True).as_reader(), t)
    t += 10_000_000
    if any(f[0] == ACC_HUD_ADDR for f in frames):
      decoder.update([(t, frames)])
      seen.append((setting.value, decoder.vl["ACC_HUD"]["FCM_PROBLEM"]))
  assert seen and all(problem == (0 if on else 1) for on, problem in seen)
  assert {on for on, _ in seen} == {False, True}


@pytest.mark.parametrize("identity", (CAR.HONDA_CIVIC_BOSCH, CAR.HONDA_ACCORD))
def test_bosch_acc_hud_ignores_the_setting(identity):
  cp = CarInterface.get_params(identity, gen_empty_fingerprint(), [], True, False, False)
  assert cp.flags & HondaFlags.BOSCH
  hud = structs.CarControl.HUDControl()
  args = (None, 0, cp, True, 10.0, 50, hud, 100, False, RADAR_FAULTS)
  from opendbc.can import CANPacker
  # a fresh packer each, so both frames carry the same counter
  assert (hondacan.create_acc_hud(CANPacker(DBC[identity][Bus.pt]), *args[1:], clear_dash_faults=True) ==
          hondacan.create_acc_hud(CANPacker(DBC[identity][Bus.pt]), *args[1:], clear_dash_faults=False))
