"""RDX 3G (TJB) angle mode on the carry build (39990+TJB+A220-Angle-ATM-*-15-A-carry2), angle profile row 10 (the RDX's
own geometry, angle_profiles.py).

The RDX gateway drops 0x6A2-0x6A4, so the EPS carries the low byte of the linear angle in every 0x18F and openpilot / panda
take the high bits from 0x156 (meps/carry_18f.py, honda.h honda_angle_carry_resolve). The whole openpilot side runs as on
the car: CarInterface on the angle PTM image, carState from the 0x156 / 0x18F frames the car would send (CarryCar), the
real CarController and packer (Bosch STEERING_CONTROL), and every 0xE4 it builds goes through panda's own safety code
(libsafety, hondaBosch with the angle bit and profile 10) on the bus it is sent on.

Car (0x6A2 every frame, 0x6A4 every other) is the shared harness of the cars whose EPS frames reach openpilot."""
import numpy as np
import pytest

from opendbc.can import CANPacker
from opendbc.car import Bus, structs
from opendbc.car.honda import honda_meps_angle_mode as cam
from opendbc.car.honda.angle_profiles import ANGLE_PROFILES, OWN_GEOMETRY, safety_param_bits, vm_angle_limit
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.meps import carry_18f, protocol as meps_protocol
from opendbc.car.honda.meps.linear_angle import SEND_FRAMES, STALE_FRAMES
from opendbc.car.honda.modified_eps import OVERRIDE_LOCKOUT_RELEASE_S, RELEASE_HOLD_S
from opendbc.car.honda.tests.test_eps_cal_status import honda_checksum, v4
from opendbc.car.honda.tests.test_modified_eps import eps, params
from opendbc.car.honda.values import CAR, DBC, HondaFlags, HondaSafetyFlags
from opendbc.safety.tests.libsafety import libsafety_py

ANGLE_FW = b'39990+TJB+A220\x00\x00'   # angle PTM (build 0x15)
TORQUE_FW = b'39990-TJB,A220\x00\x00'  # torque PTM (FadeMatch)
STOCK_FW = b'39990-TJB-A220\x00\x00'
PROFILE = ANGLE_PROFILES[CAR.ACURA_RDX_3G]
LIN, STATUS = 0x6A2, 0x6A4
PROFILE_BITS = 0xE100   # bits 15:13 + bit 8 (profile bit 3, Bosch only)
SAFETY = libsafety_py.libsafety


def rdx(fw=ANGLE_FW, angle=True, candidate=CAR.ACURA_RDX_3G):
  # card: CarParams from the interface (car_helpers sets carFw), then the pre-create hook applies the setting
  cp = params(candidate, [eps(fw)])
  cp.carFw = [eps(fw)]
  return CarInterface(cam.apply_angle_mode(cp, angle))


def lin_frame(lin_deg, pub_deg, counter, loop=1, ref_latched=1):
  b = bytearray(8)
  b[0:2] = (int(round(-10 * lin_deg)) & 0xFFFF).to_bytes(2, "big")   # STEER_ANGLE sign (raw = -10 x deg)
  b[2:4] = (int(round(-10 * pub_deg)) & 0xFFFF).to_bytes(2, "big")
  b[6] = loop | (ref_latched << 1)
  b[7] = (counter & 3) << 4
  b[7] |= honda_checksum(bytes(b), LIN)
  return bytes(b)


class Car:
  """The EPS side of the bus at 100 Hz (0x6A2 every frame, 0x6A4 every other), openpilot's CarInterface, and panda."""
  def __init__(self, ci, v=10.0, wheel=0.0, send_lin=True, build=0x15):
    self.ci, self.v, self.wheel, self.send_lin, self.build = ci, float(v), float(wheel), send_lin, build
    self.ref_latched = 1
    self.bus = CanBus(ci.CP)
    self.k, self.t = 0, 1_000_000_000
    self.packer = CANPacker(DBC[ci.CP.carFingerprint][Bus.pt])     # the platform's own DBC (any profile car)
    self.rate = 0.0
    SAFETY.set_safety_hooks(ci.CP.safetyConfigs[-1].safetyModel.raw, int(ci.CP.safetyConfigs[-1].safetyParam))   # hondaBosch / hondaNidec
    SAFETY.set_controls_allowed(True)
    self.set_speed(v)

  def set_speed(self, v):
    self.v = float(v)
    for _ in range(6):   # panda: vehicle_speed.min over the last 6 samples
      msg = self.packer.make_can_msg("ENGINE_DATA", self.bus.pt, {"XMISSION_SPEED": self.v * 3.6})
      SAFETY.safety_rx_hook(libsafety_py.make_CANPacket(msg[0], msg[2], msg[1]))

  def frames(self):
    out = []
    if self.k % 2 == 0:
      out.append((STATUS, v4(build=self.build, counter=(self.k // 2) % 4), self.bus.pt))
    if self.send_lin:
      out.append((LIN, lin_frame(self.wheel, 0.97 * self.wheel, self.k % 4, ref_latched=self.ref_latched), self.bus.pt))
    return out

  def step(self, lat, desired, pressed=False, torque=0.0):
    """One 10 ms frame: the EPS frames reach panda and carState, openpilot builds its 0xE4, panda checks it."""
    self.k += 1
    self.t += 10_000_000
    SAFETY.set_timer((self.t // 1000) & 0xFFFFFFFF)
    frames = self.frames()
    for addr, dat, bus in frames:
      SAFETY.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat))
    cs = self.ci.update([(self.t, frames)])
    # what the rest of carState would say (no wheel-speed or torque frames here); the angle is carState's own (0x6A2)
    self.ci.CS.out = structs.CarState(vEgo=self.v, steeringAngleDeg=cs.steeringAngleDeg, steeringRateDeg=self.rate,
                                      steeringPressed=bool(pressed), steeringTorque=float(torque)).as_reader()
    cc = structs.CarControl(latActive=lat)
    cc.actuators.steeringAngleDeg = float(desired)
    _, sends = self.ci.apply(cc.as_reader(), self.t)
    e4 = [(bytes(d), b) for a, d, b in sends if a == 0xE4]
    assert len(e4) == 1
    dat, bus = e4[0]
    assert bus == self.bus.lkas
    ok = SAFETY.safety_tx_hook(libsafety_py.make_CANPacket(0xE4, bus, dat))
    target = int.from_bytes(dat[0:2], "big", signed=True) / -10.
    return cs, dat, ok, target


def raw156_for(theta_raw: int, jitter: int = 0) -> int:
  """a 0x156 raw (0.1 deg) whose G() is theta_raw, plus jitter: the column angle the car would show for that linear angle"""
  a = abs(theta_raw)
  bp, lin = carry_18f.G_BP, carry_18f.G_LIN
  if a <= lin[-1]:
    raw = float(np.interp(a, lin, bp))
  else:
    raw = bp[-1] + (a - lin[-1]) * (bp[-1] - bp[-2]) / (lin[-1] - lin[-2])
  return int(round(raw if theta_raw >= 0 else -raw)) + jitter


class CarryCar(Car):
  """The RDX side of the bus at 100 Hz: 0x156 STEERING_SENSORS then 0x18F STEER_STATUS every frame, no 0x6A2-0x6A4 (the
  gateway drops them). In angle mode with the reference latched every 0x18F carries P = theta[7:0] (carry2); send_lin False
  or ref_latched 0 is the frame the firmware sends then: the 9 bits clear. 0x156 is G^-1(theta) off by up to +-7 deg (the
  map error on the car is p99 2 deg, worst 7.5 deg), seeded, so the high bits really come from the resolve."""
  JITTER = 70

  def __init__(self, *args, **kwargs):
    self.rng = np.random.default_rng(7)
    self.theta_raw = 0
    self.torque = 0.0
    self.status = 0   # 0x18F STEER_STATUS as the EPS reports it
    super().__init__(*args, **kwargs)

  def step(self, lat, desired, pressed=False, torque=0.0):
    self.torque = float(torque) if pressed else 0.0   # a press is on the wire too (0x18F torque sensor): carState sees it
    return super().step(lat, desired, pressed=pressed, torque=torque)

  def frames(self):
    self.theta_raw = int(round(-10 * self.wheel))
    raw156 = raw156_for(self.theta_raw, int(self.rng.integers(-self.JITTER, self.JITTER + 1)))
    s156 = self.packer.make_can_msg("STEERING_SENSORS", self.bus.pt, {"STEER_ANGLE": raw156 / -10.})
    carry = self.send_lin and self.ref_latched
    p = self.theta_raw & 0xFF if carry else 0
    s18f = self.packer.make_can_msg("STEER_STATUS", self.bus.pt, {
      "STEER_TORQUE_SENSOR": self.torque, "STEER_STATUS": self.status, "ANGLE_CARRY": int(carry), "CARRY_P7": p >> 7, "CARRY_P6_3": (p >> 3) & 0xF, "CARRY_P2_0": p & 7})
    return [(s156[0], s156[1], s156[2]), (s18f[0], s18f[1], s18f[2])]


DRIVE, YIELD = meps_protocol.V3_DRIVE, 0x0C   # YIELD: the prototype builds' frame, never sent


def request(dat):
  """Protocol v3: 'steering' is an angle frame, DRIVE (0x4C: byte 2 bits 3:2 = 3, request bit 0); never steering is
  STANDBY with a zero target. Byte 3 is always 0."""
  assert dat[3] == 0 and not dat[2] & 0x80
  if not meps_protocol.is_v3_angle(dat[2]):
    assert dat[0:2] == bytes(2) and dat[2] == meps_protocol.V3_STANDBY, dat.hex()
    return False
  return True


# --- startup selection ---

def test_angle_image_selects_angle_mode_with_profile_10():
  ci = rdx()
  assert ci.CP.flags & HondaFlags.MEPS_ANGLE_MODE and ci.CP.steerControlType == structs.CarParams.SteerControlType.angle
  param = ci.CP.safetyConfigs[-1].safetyParam
  assert PROFILE.index == 10 and param & HondaSafetyFlags.ANGLE
  assert (param & PROFILE_BITS) == safety_param_bits(PROFILE) == (2 << 13) | (1 << 8)   # profile bit 3 = safety param bit 8
  assert ci.CP.steerRatio == pytest.approx(OWN_GEOMETRY[CAR.ACURA_RDX_3G].steer_ratio) == pytest.approx(16.79)         # paramsd starts at the on-center ratio, not 11.95
  assert ci.CP.maxLateralAccel == 3.0                               # the torque bar's angle-mode scale (ISO)
  assert ci.CC.angle_sender.profile is PROFILE
  assert ci.CS.eps_cal_status.enabled
  assert ci.CS.eps_cal_status.carry and ci.CS.linear_angle.from_carry and not ci.CS.linear_angle.from_14a


@pytest.mark.parametrize("fw,angle", [(TORQUE_FW, True), (ANGLE_FW, False), (STOCK_FW, True)],
                         ids=["torque_ptm", "setting_off", "stock"])
def test_other_images_and_setting_off_keep_torque_mode(fw, angle):
  ci = rdx(fw, angle)
  assert not ci.CP.flags & HondaFlags.MEPS_ANGLE_MODE and ci.CP.steerControlType == structs.CarParams.SteerControlType.torque
  assert not ci.CP.safetyConfigs[-1].safetyParam & (HondaSafetyFlags.ANGLE | 0xE000)
  assert not ci.CS.linear_angle.from_carry
  assert ci.CC.angle_sender is None
  assert not ci.CS.eps_cal_status.enabled and not ci.CS.linear_angle.enabled


def test_mmr_shares_the_profile():
  ci = rdx(candidate=CAR.ACURA_RDX_3G_MMR)
  assert ci.CC.angle_sender.profile == PROFILE
  assert (ci.CP.safetyConfigs[-1].safetyParam & PROFILE_BITS) == safety_param_bits(PROFILE)
  assert ci.CS.linear_angle.from_carry


def test_bosch_stock_aol_still_qualifies_in_angle_mode():
  # panda compares the Bosch word with the angle bits masked out (honda.h); openpilot's AOL qualifier does the same
  from opendbc.car.honda import stock_aol
  for angle in (False, True):
    cp = rdx(angle=angle).CP
    cp.alternativeExperience = 32
    assert stock_aol.qualified(cp), angle
  cp = rdx().CP
  cp.alternativeExperience = 32
  cp.safetyConfigs[-1].safetyParam = (cp.safetyConfigs[-1].safetyParam & ~PROFILE_BITS) | (1 << 13)   # wrong profile (row 1)
  assert not stock_aol.qualified(cp)


# --- the carry: linear from the start ---

def test_carstate_angle_is_the_linear_angle():
  car = CarryCar(rdx(), wheel=12.5)
  for _ in range(6):
    cs, *_ = car.step(False, 0.)
  assert car.ci.CS.linear_angle.latched and not cs.steerFaultTemporary and car.ci.CS.eps_cal_status.angle_ready
  assert cs.steeringAngleDeg == pytest.approx(12.5, abs=0.05)                   # the linear angle, exactly (0x156 is off by up to 7 deg)
  assert car.ci.CS.linear_angle.published_deg == pytest.approx(12.5, abs=8.5)


@pytest.mark.parametrize("wheel", [-468.7, -200.3, -12.8, -0.1, 0., 0.1, 12.7, 25.6, 199.9, 468.7])
def test_carry_resolves_the_whole_rack(wheel):
  # every low byte and both signs, out to the RDX lock (468.7 deg linear), with 0x156 up to +-7 deg off
  car = CarryCar(rdx(), wheel=wheel)
  car.step(False, 0.)   # the first update: CANParser has no valid frame yet
  for _ in range(20):
    cs, *_ = car.step(False, 0.)
    assert car.ci.CS.linear_angle.latched and cs.steeringAngleDeg == pytest.approx(wheel, abs=0.05)


@pytest.mark.parametrize("build", [0x15, 0x0B])
def test_no_linear_angle_never_steers(build):
  # 0x18F without the carry (the A build, stock, the '+' re-ident, or angle mode not reached): never steers, never a
  # silent fallback to the published angle
  car = CarryCar(rdx(), send_lin=False, build=build)
  for _ in range(20):
    cs, dat, ok, _ = car.step(True, 5.)
    assert ok and not request(dat)
  assert cs.steerFaultTemporary and not car.ci.CS.linear_angle.latched
  assert car.ci.CS.linear_angle.fault_reason == "no_linear_angle"


def test_reference_not_latched_is_not_ready():
  # before the EPS latches its reference from 0x156 the carry build clears the 9 bits (no carry): openpilot faults
  # (temporary) and never requests; the latch then brings steering in like an engage
  car = CarryCar(rdx(), wheel=7.0)
  car.ref_latched = 0
  for i in range(30):
    cs, dat, ok, _ = car.step(True, 3.)
    assert ok and not request(dat), i
  assert cs.steerFaultTemporary and car.ci.CS.linear_angle.fault_reason == "no_linear_angle"
  car.ref_latched = 1
  for i in range(30):
    cs, dat, ok, target = car.step(True, 3.)
    assert ok, i
    car.wheel = target
  assert request(dat) and not cs.steerFaultTemporary
  # a later drop of the latch (EPS re-aligning) is a carry gap: the request stops within SEND_FRAMES, the fault follows
  car.ref_latched = 0
  for i in range(STALE_FRAMES + 3):
    cs, dat, ok, _ = car.step(True, 3.)
    assert ok and request(dat) == (i < SEND_FRAMES), i
  assert cs.steerFaultTemporary and car.ci.CS.linear_angle.fault_reason == "linear_angle_lost"


def test_stale_linear_angle_faults_and_drops_the_request():
  car = CarryCar(rdx())
  for _ in range(20):
    _, dat, ok, _ = car.step(True, 2.)
    assert ok
  assert request(dat)
  car.send_lin = False
  for i in range(STALE_FRAMES + 3):
    cs, dat, ok, _ = car.step(True, 2.)
    assert ok, i                                   # the request drops (SEND_FRAMES) before panda's 50 ms block
    assert request(dat) == (i < SEND_FRAMES), i
  assert cs.steerFaultTemporary and not request(dat)


def test_a_loop_that_does_not_steer_faults():
  # no STEER_CONTROL_ACTIVE check on the RDX (stock_status.LOOP_START None), so the tracking monitor arms on the request:
  # the wheel never moves, STEER_CONTROL_ACTIVE never rises, and openpilot still faults (temporary) and drops the request
  car = CarryCar(rdx(), v=10.)
  faulted = None
  for i in range(300):
    cs, dat, ok, _ = car.step(True, 10.)
    assert ok, i
    if cs.steerFaultTemporary and car.ci.CS.eps_cal_status.fault == "not_following":
      faulted = i
      break
  assert faulted is not None and faulted < 250, faulted   # stock_status.TRACK_FRAMES (1.5 s) after the first frames
  _, dat, ok, _ = car.step(True, 10.)
  assert ok and not request(dat)


def test_a_loop_that_steers_never_trips_tracking():
  car = CarryCar(rdx(), v=10.)
  for i in range(600):
    cs, dat, ok, target = car.step(True, 10. if (i // 150) % 2 else -10.)
    assert ok and (i < 2 or not cs.steerFaultTemporary), i
    car.wheel += 0.3 * (target - car.wheel)   # the rack lags the target a little
  assert request(dat)


# --- the sender: limits from the profile, every frame through panda ---

def test_sender_limit_is_the_profile_row():
  for v in (1., 3., 5., 10., 20., 30., 40.):
    assert cam.std_angle_limit(v, profile=PROFILE) == pytest.approx(vm_angle_limit(v, PROFILE))
    assert cam.angle_limit(v, profile=PROFILE) == pytest.approx(vm_angle_limit(v, PROFILE))
  assert vm_angle_limit(20., PROFILE) == pytest.approx(31.0, abs=0.1) and vm_angle_limit(30., PROFILE) == pytest.approx(17.9, abs=0.1)


@pytest.mark.parametrize("v", [3., 10., 20., 30., 40.])
@pytest.mark.parametrize("sign", [1., -1.])
def test_sender_at_its_clamp_passes_panda(v, sign):
  # openpilot asks for more than the 3.6 m/s^2 angle with the wheel following the target: every frame passes, and the
  # target walks up to the clamp (byte 2 = DRIVE 0x4C, byte 3 = 0, via the Bosch DBC signals)
  car = CarryCar(rdx(), v=v)
  desired = sign * 1.2 * vm_angle_limit(v, PROFILE)
  for i in range(700):
    _, dat, ok, target = car.step(True, desired)
    assert ok, (v, i, target)
    car.wheel = target
  assert request(dat) and dat[2] == DRIVE
  assert abs(target) > 0.98 * vm_angle_limit(v, PROFILE)
  assert abs(target) <= vm_angle_limit(max(v - 1., 1.), PROFILE) + 0.1


@pytest.mark.parametrize("v", [2.2, 10., 20.])
def test_sender_through_an_override_passes_panda(v):
  # build 0x15 override: DRIVE (0x4C) through the whole press (the driver turns the wheel away at 350 deg/s), the target on
  # the plan, never YIELD; panda passes every frame (a wheel beyond its lateral-accel angle: test_press_beyond_the_limit_passes_panda)
  car = CarryCar(rdx(), v=v)
  plan = 0.5 * vm_angle_limit(v, PROFILE)
  wheel_max = 0.9 * vm_angle_limit(v, PROFILE)
  b2, tg = [], []
  for i in range(700):
    pressed = 150 <= i < 400
    car.wheel = min(car.wheel + 3.5, wheel_max) if pressed else car.wheel + 0.2 * (car.ci.CC.angle_sender.out_angle - car.wheel)
    _, dat, ok, target = car.step(True, plan, pressed=pressed, torque=3000. if pressed else 0.)
    assert ok, (v, i, target)
    if i > 20:
      assert request(dat) and dat[2] == DRIVE, (i, hex(dat[2]))
    b2.append(dat[2])
    tg.append(target)
  assert set(b2[21:]) == {DRIVE}   # DRIVE through the press too: the EPS owns the override law
  assert tg[399] == pytest.approx(plan, abs=0.06)                       # the target stayed on the plan through the press
  assert target == pytest.approx(plan, abs=0.06)                        # and still on it after the release


def test_press_beyond_the_limit_passes_panda():
  # the wheel goes far past panda's lateral-accel angle while pressed: the target stays on the plan, every frame passes
  v = 20.
  car = CarryCar(rdx(), v=v)
  for i in range(700):
    pressed = 150 <= i < 400
    car.wheel = min(car.wheel + 3.5, 450.) if pressed else car.wheel + 0.2 * (car.ci.CC.angle_sender.out_angle - car.wheel)
    _, dat, ok, target = car.step(True, 0.5 * vm_angle_limit(v, PROFILE), pressed=pressed, torque=3000. if pressed else 0.)
    assert ok, (i, target)


@pytest.mark.parametrize("v", [10., 20., 30.])
@pytest.mark.parametrize("rate", [20., 60.])
def test_engage_with_the_wheel_moving_passes_panda(v, rate):
  car = CarryCar(rdx(), v=v)
  for i in range(10):            # the EPS frames first, not engaged
    car.step(False, 0.)
  for i in range(160):
    if i < 30:
      car.wheel += rate * 0.01
      car.rate = rate
    else:
      car.rate = 0.
    _, dat, ok, target = car.step(True, 0.)
    assert ok, (v, rate, i, target)
    if i >= 30:
      car.wheel = target         # after 0.3 s the wheel follows what passes


def test_waits_for_the_wheel_inside_the_limit():
  # engaging with the wheel beyond the 3.6 m/s^2 angle: no request until it is inside, then every frame passes
  v = 20.
  lim = vm_angle_limit(v, PROFILE)
  car = CarryCar(rdx(), v=v, wheel=lim + 20.)
  for i in range(60):
    _, dat, ok, _ = car.step(True, 0.)
    assert ok and not request(dat), i
  steered = False
  for i in range(300):
    car.wheel = max(car.wheel - 0.5, 0.)   # the driver unwinds
    _, dat, ok, target = car.step(True, 0.)
    assert ok, (i, car.wheel, target)
    if request(dat):
      steered = True
      assert abs(car.wheel) <= lim + 0.5
  assert steered


def test_torque_mode_frames_unchanged_on_the_torque_ptm():
  # the torque PTM image on the same Bosch DBC: no payload bit, byte 3 zero
  ci = rdx(TORQUE_FW)
  ci.update([(1_000_000_000, [])])
  ci.CS.out = structs.CarState(vEgo=10.).as_reader()
  cc = structs.CarControl(latActive=True)
  cc.actuators.torque = 0.3
  _, sends = ci.apply(cc.as_reader(), 1_000_000_000)
  dat = [bytes(d) for a, d, b in sends if a == 0xE4][0]
  assert dat[2] & 0x20 == 0 and dat[3] == 0
  assert np.int16(int.from_bytes(dat[0:2], "big", signed=True)) != 0


def run_status(car, seq):
  """seq: (frames, EPS status, pressed) -> carState.steerFaultTemporary per frame"""
  out = []
  for n, status, pressed in seq:
    car.status = status
    for _ in range(n):
      cs, _, _, _ = car.step(False, 0.0, pressed=pressed, torque=3000.0)
      out.append(cs.steerFaultTemporary)
  return out


# the RDX 12-07 drive: a hard press, EPS status 2 for 5 frames then 4 (its hard-press latch). Upstream ignores 4, so the
# fault cleared, openpilot re-armed the angle loop inside the press and the EPS shut its power stage down
PRESS_1207 = [(50, 0, False), (5, 2, True), (5, 4, True), (20, 0, True), (60, 0, False)]


def test_hard_press_latch_holds_the_fault_until_release():
  car = CarryCar(rdx(), v=4.0)
  f = run_status(car, PRESS_1207)
  assert not any(f[5:50])                  # (the first frames: the carry angle is not latched yet)
  assert all(f[50:80])                      # status 2, status 4, and status 0 with the wheel still held
  hold = OVERRIDE_LOCKOUT_RELEASE_S + RELEASE_HOLD_S
  n = int(round(hold / 0.01))
  assert all(f[80:80 + n - 2]) and not any(f[80 + n + 2:])   # released: the press detector's hold, then 0.3 s


def test_status_2_alone_does_not_hold():
  # the light-press blips (12-07 at 240 s: status 2 <-> 0 under a press, no fault): unchanged, the fault follows the status
  car = CarryCar(rdx(), v=4.0)
  f = run_status(car, [(50, 0, False), (5, 2, True), (20, 0, True)])
  assert all(f[50:55]) and not any(f[56:])


def test_torque_mode_ignores_the_latch():
  # Angle Mode off: stock handling, NO_TORQUE_ALERT_2 is not a fault and nothing is held
  car = CarryCar(rdx(TORQUE_FW, angle=False), v=4.0)
  f = run_status(car, PRESS_1207)
  assert all(f[50:55]) and not any(f[55:])
