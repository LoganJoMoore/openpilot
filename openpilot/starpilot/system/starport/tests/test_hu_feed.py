"""The head unit's cluster map gets openpilot's mode, the turn and the car's position, and only when it asks."""

import base64
import json
import math

from openpilot.starpilot.system.starport import hu_feed as hf

HU = ('10.122.0.20', 40000)
FIX = (1_000_000_000, 33.0, -117.0, 90.0)  # heading east


class Sock:
  def __init__(self):
    self.inbox, self.sent = [], []
  def setblocking(self, flag): pass
  def recvfrom(self, size):
    if not self.inbox:
      raise BlockingIOError
    return self.inbox.pop(0)
  def sendto(self, data, address): self.sent.append((json.loads(data), address))
  def close(self): pass
  def hello(self, address=HU, **body):
    self.inbox.append((json.dumps({'v': hf.VERSION, 't': 'h', **body}).encode(), address))
  def kinds(self, to=HU): return [message['t'] for message, address in self.sent if address == to]


def snapshot(**changes):
  value = {'mode': 'exp', 'metric': False, 'nav': None, 'route': None, 'fix': FIX, 'speed': 20., 'yaw_rate': 0.}
  value.update(changes)
  return value


def make(value=None, tiles=None, cover=None):
  sock, now, reads = Sock(), [100.], []
  def read():
    reads.append(1)
    return value if value is not None else snapshot()
  feed = hf.HeadUnitFeed(read=read, sock=sock, broadcasts=lambda: ['10.122.0.255'], tiles=tiles or (lambda key: None),  # ty: ignore[invalid-argument-type]
                         around=lambda lat, lon: ['1/1', '1/2'], clock=lambda: now[0], clock_ns=lambda: FIX[0] + 100_000_000,
                         cover=cover or (lambda url: None))
  return feed, sock, now, reads


def test_mode_follows_what_openpilot_drives():
  assert hf.mode_of(True, True, True, None) == 'exp'
  assert hf.mode_of(True, False, True, None) == 'chill'
  assert hf.mode_of(False, True, True, None) == 'aol'           # lateral alone, selfdrive off
  assert hf.mode_of(True, True, True, False) == 'aol'           # AOL keeps selfdrive on for lateral alone
  assert hf.mode_of(True, False, True, True) == 'chill'
  assert hf.mode_of(False, True, False, None) == 'off'
  assert hf.mode_of(True, True, False, False) == 'off'


def test_no_head_unit_means_only_a_beacon_and_no_reads():
  feed, sock, now, reads = make()
  assert feed.tick() is True
  assert sock.sent == [({'v': 1, 't': 'b', 'port': hf.PORT}, ('10.122.0.255', hf.PORT))]
  now[0] += 0.5
  feed.tick()
  assert len(sock.sent) == 1 and not reads   # one beacon a second, and the drive is never read


def test_hello_gets_state_route_and_pose_sent_to_that_head_unit_only():
  route = ('s:1', [(33.0 + i * 1e-4, -117.0) for i in range(130)])
  nav = {'road': 'Bolsa Ave', 'type': 'turn', 'modifier': 'left', 'distance': 150.0}
  feed, sock, now, _ = make(snapshot(nav=nav, route=route))
  sock.hello()
  assert feed.tick() is False
  assert sock.kinds() == ['s', 'r', 'r', 'r', 'p']  # 130 points in three
  state = sock.sent[1][0]
  assert state['mode'] == 'exp' and state['nav']['road'] == 'Bolsa Ave'
  parts = [message for message, _ in sock.sent if message['t'] == 'r']
  assert [p['i'] for p in parts] == [0, 1, 2] and {p['n'] for p in parts} == {3} and len({p['id'] for p in parts}) == 1
  assert sum(len(p['pts']) for p in parts) == 130


def test_state_on_change_and_once_a_second_route_every_five():
  value = snapshot(route=('s:1', [(33.0, -117.0), (33.1, -117.0)]))
  feed, sock, now, _ = make(value)
  sock.hello()
  feed.tick()
  sock.sent.clear()
  now[0] += 0.05
  feed.tick()
  assert sock.kinds() == ['p']
  value['mode'] = 'chill'
  now[0] += 0.05
  feed.tick()
  assert sock.kinds() == ['p', 's', 'p']
  sock.sent.clear()
  now[0] += hf.ROUTE_EVERY
  sock.hello()
  feed.tick()
  assert 'r' in sock.kinds()


def test_head_unit_gone_after_its_hellos_stop():
  feed, sock, now, _ = make()
  sock.hello()
  feed.tick()
  now[0] += hf.PEER_TIMEOUT + 0.1
  sock.sent.clear()
  assert feed.tick() is True
  assert sock.kinds() == [] and feed.peer is None


def test_hello_from_outside_the_lan_is_ignored():
  feed, sock, _, reads = make()
  sock.hello(address=('8.8.8.8', 40000))
  assert feed.tick() is True and not reads and feed.peer is None


def test_pose_carries_the_fix_forward_at_speed():
  pose = hf.carry(FIX, 20., 0., FIX[0] + 500_000_000)
  assert pose['hdg'] == 90.0 and pose['age'] == 0.5  # ty: ignore[not-subscriptable]
  east = (pose['lon'] - FIX[2]) * hf.METERS_PER_DEG * math.cos(math.radians(FIX[1]))  # ty: ignore[not-subscriptable]
  assert abs(east - 10.) < 0.05 and abs(pose['lat'] - FIX[1]) < 1e-7  # ty: ignore[not-subscriptable]
  assert hf.carry(FIX, 20., 10., FIX[0] + 500_000_000)['hdg'] == 95.0   # ty: ignore[not-subscriptable]  # right turn: compass heading grows
  assert hf.carry(FIX, 20., 0., FIX[0] + int((hf.MAX_CARRY + 0.1) * 1e9)) is None


def test_brake_lights_follow_the_pedal_or_openpilots_firm_braking():
  from types import SimpleNamespace as NS
  def cs(pressed): return NS(brakePressed=pressed)
  def cc(active, accel): return NS(longActive=active, actuators=NS(accel=accel))
  assert hf.brake_of(cs(True), None)
  assert hf.brake_of(cs(True), cc(True, 1.0))
  assert not hf.brake_of(cs(False), None) and not hf.brake_of(None, None)
  assert hf.brake_of(cs(False), cc(True, -0.6))
  assert not hf.brake_of(cs(False), cc(True, -0.5))       # gentle slowing is not a brake light
  assert not hf.brake_of(cs(False), cc(False, -2.0))      # stock ACC's command is not ours to read
  assert not hf.brake_of(None, cc(True, float('nan')))


def test_pose_carries_a_brake_flag_only_while_braking():
  feed, sock, now, _ = make(snapshot(brake=True))
  sock.hello()
  feed.tick()
  poses = [m for m, a in sock.sent if m['t'] == 'p']
  assert poses and poses[-1]['b'] == 1
  feed, sock, now, _ = make(snapshot(brake=False))
  sock.hello()
  feed.tick()
  poses = [m for m, a in sock.sent if m['t'] == 'p']
  assert poses and 'b' not in poses[-1]                    # the old pose body, byte for byte
  feed, sock, now, _ = make(snapshot())                     # a reader without the key
  sock.hello()
  feed.tick()
  assert 'b' not in [m for m, a in sock.sent if m['t'] == 'p'][-1]


def test_blind_of_is_car_or_vasm_per_side():
  from types import SimpleNamespace as NS
  def cs(l, r): return NS(leftBlindspot=l, rightBlindspot=r)
  for car_l in (False, True):
    for car_r in (False, True):
      for vl in (False, True):
        for vr in (False, True):
          assert hf.blind_of(cs(car_l, car_r), (vl, vr)) == (car_l or vl, car_r or vr)
  assert hf.blind_of(None, (True, False)) == (True, False)       # no carState yet: V-ASM alone
  assert hf.blind_of(cs(False, True), None) == (False, True)     # no V-ASM: the car alone
  assert hf.blind_of(None, None) == (False, False)


def test_pose_carries_blind_flags_only_for_the_warning_side():
  def pose(**kw):
    feed, sock, now, _ = make(snapshot(**kw))
    sock.hello()
    feed.tick()
    return [m for m, a in sock.sent if m['t'] == 'p'][-1]
  both = pose(blind=(True, True))
  assert both['bl'] == 1 and both['br'] == 1
  left = pose(blind=(True, False))
  assert left['bl'] == 1 and 'br' not in left
  right = pose(blind=(False, True))
  assert right['br'] == 1 and 'bl' not in right
  quiet = pose(blind=(False, False))
  assert 'bl' not in quiet and 'br' not in quiet
  assert 'bl' not in pose() and 'br' not in pose()               # a reader without the key


def test_blinkers_of_reads_the_two_signals():
  from types import SimpleNamespace as NS
  for l in (False, True):
    for r in (False, True):
      assert hf.blinkers_of(NS(leftBlinker=l, rightBlinker=r)) == (l, r)
  assert hf.blinkers_of(None) == (False, False)                   # no fresh carState


def test_pose_carries_turn_flags_only_for_the_signalling_side():
  def pose(**kw):
    feed, sock, now, _ = make(snapshot(**kw))
    sock.hello()
    feed.tick()
    return [m for m, a in sock.sent if m['t'] == 'p'][-1]
  hazards = pose(turn=(True, True))
  assert hazards['tl'] == 1 and hazards['tr'] == 1
  left = pose(turn=(True, False))
  assert left['tl'] == 1 and 'tr' not in left
  right = pose(turn=(False, True))
  assert right['tr'] == 1 and 'tl' not in right
  quiet = pose(turn=(False, False))
  assert 'tl' not in quiet and 'tr' not in quiet
  assert 'tl' not in pose() and 'tr' not in pose()                # a reader without the key


def test_blind_tuple_and_pose_sent_are_logged_once_per_change():
  logs = []
  feed, sock, now, _ = make(snapshot(blind=(False, False)))
  feed.log = lambda name, **kw: logs.append((name, kw))
  sock.hello()
  feed.tick()
  feed.tick()
  assert [kw for n, kw in logs if n == 'hu_feed_blind'] == [{'left': False, 'right': False, 'pose_sent': True}]
  feed._read = lambda: snapshot(blind=(True, False))
  feed.tick()
  feed.tick()
  feed._read = lambda: snapshot(blind=(True, False), fix=None)    # same tuple, but no pose to carry it
  feed.tick()
  assert [kw for n, kw in logs if n == 'hu_feed_blind'][1:] == [
    {'left': True, 'right': False, 'pose_sent': True}, {'left': True, 'right': False, 'pose_sent': False}]


def test_vasm_logs_its_gate_once_per_change_and_the_swallowed_error_rate_limited():
  from types import SimpleNamespace as NS
  logs = []
  reader = object.__new__(hf.CerealReader)
  reader._vasm_source, reader._vasm_saved, reader._vasm_read, reader.params = None, None, -math.inf, None  # ty: ignore[invalid-assignment]
  reader._vasm_log = lambda name, **kw: logs.append((name, kw))
  def gates(): return [kw['gate'] for n, kw in logs if n == 'hu_feed_vasm_gate']
  reader.vasm(False, NS(canValid=True), 100.)
  reader.vasm(False, NS(canValid=True), 100.1)                    # unchanged: not logged again
  reader.vasm(True, NS(canValid=False), 100.2)
  assert gates() == ['not_fresh', 'can_invalid']
  class Broken:
    @property
    def canValid(self): raise RuntimeError('boom')
  assert reader.vasm(True, Broken(), 200.) == (False, False)
  assert reader.vasm(True, Broken(), 210.) == (False, False)      # within 30 s: quiet
  assert reader.vasm(True, Broken(), 231.) == (False, False)
  errors = [kw for n, kw in logs if n == 'hu_feed_vasm_error']
  assert [e['error'] for e in errors] == ['RuntimeError: boom'] * 2 and errors[0]['where'] == 'vasm'
  reader.close()


def test_pip_warning_source_hands_its_swallowed_error_to_on_error(monkeypatch):
  import sys
  import types
  # pip_warning only needs the messaging module's names at import; stub it so this runs without capnp (macOS)
  cereal, messaging = types.ModuleType('openpilot.cereal'), types.ModuleType('openpilot.cereal.messaging')
  cereal.messaging = messaging
  monkeypatch.setitem(sys.modules, 'openpilot.cereal', cereal)
  monkeypatch.setitem(sys.modules, 'openpilot.cereal.messaging', messaging)
  monkeypatch.delitem(sys.modules, 'openpilot.starpilot.ui.pip_warning', raising=False)
  from openpilot.starpilot.ui.pip_warning import PiPWarningSource
  seen = []
  def boom(): raise OSError('no socket')
  source = PiPWarningSource(subscribe=boom, receive=lambda s: None)
  assert source.sample(enabled=True, settings_fingerprint='0' * 64, now_mono_ns=1, now_boot_ns=1,
                       on_error=seen.append) == (False, False)
  assert [type(e).__name__ for e in seen] == ['OSError']
  assert source.sample(enabled=True, settings_fingerprint='0' * 64, now_mono_ns=1, now_boot_ns=1) == (False, False)  # UI path unchanged


def test_vasm_failure_is_quiet_not_fatal():
  from types import SimpleNamespace as NS
  reader = object.__new__(hf.CerealReader)
  reader._vasm_source, reader._vasm_saved, reader._vasm_read, reader.params = None, None, -math.inf, None  # ty: ignore[invalid-assignment]
  class Broken:
    @property
    def canValid(self): raise RuntimeError('boom')
  assert reader.vasm(True, Broken(), 100.) == (False, False)      # exception path
  assert reader.vasm(False, NS(canValid=True), 100.) == (False, False)   # stale carState
  assert reader.vasm(True, NS(canValid=False), 100.) == (False, False)   # CAN not valid
  reader.close()


def test_road_tiles_go_only_to_head_units_that_take_them_and_lack_them():
  raw = bytes(range(256)) * 9   # 2304 bytes: three datagrams
  feed, sock, now, _ = make(tiles=lambda key: raw if key == '1/2' else None)
  sock.hello()
  feed.tick()
  assert 'm' not in sock.kinds()          # no "have": this head unit takes no tiles
  sock.hello(have=['1/1'])
  now[0] += 0.05
  feed.tick()
  parts = [message for message, _ in sock.sent if message['t'] == 'm']
  assert [p['i'] for p in parts] == [0, 1, 2] and {p['k'] for p in parts} == {'1/2'}
  assert b''.join(base64.b64decode(p['b']) for p in parts) == raw
  sock.sent.clear()
  now[0] += hf.TILE_SCAN_EVERY
  sock.hello(have=['1/1'])
  feed.tick()
  assert 'm' not in sock.kinds()          # not again straight away
  now[0] += hf.TILE_RETRY
  sock.hello(have=['1/1'])
  feed.tick()
  assert 'm' in sock.kinds()              # still missing: a datagram was lost, so it goes again
  sock.sent.clear()
  now[0] += hf.TILE_RETRY
  sock.hello(have=['1/1', '1/2'])
  feed.tick()
  assert 'm' not in sock.kinds()


def test_tiles_go_as_is_to_new_head_units_and_in_the_format_each_older_app_reads():
  import numpy as np
  from openpilot.starpilot.navigation.road_tiles import MAJOR, decode_road_tile, encode_road_tile, TileKey
  roads, names = {MAJOR: [np.array([[0, 0], [400, 0]])]}, {MAJOR: ['Bolsa Ave']}
  raw = encode_road_tile(roads, names)

  def received(sock):
    return b''.join(base64.b64decode(m['b']) for m, _ in sock.sent if m['t'] == 'm')

  feed, sock, now, _ = make(tiles=lambda key: raw if key == '1/2' else None)
  sock.hello(have=['1/1'])                 # an app from before street names: no "rt"
  feed.tick()
  old = received(sock)
  assert old[4] == 1 and old == encode_road_tile(roads, version=1), "an old app would drop format 2 and get it resent forever"
  feed, sock, now, _ = make(tiles=lambda key: raw if key == '1/2' else None)
  sock.hello(have=['1/1'], rt=2)          # the app of 2026-10-30: names, no bridge flags
  feed.tick()
  assert received(sock) == encode_road_tile(roads, names, version=2)
  assert decode_road_tile(TileKey(14, 1, 2), received(sock)).name_of(MAJOR, 0) == 'Bolsa Ave'
  feed, sock, now, _ = make(tiles=lambda key: raw if key == '1/2' else None)
  sock.hello(have=['1/1'], rt=3)          # the app of 2026-10-31 before signals: bridge flags, no signal points
  feed.tick()
  assert received(sock) == encode_road_tile(roads, names, version=3)
  assert decode_road_tile(TileKey(14, 1, 2), received(sock)).version == 3
  feed, sock, now, _ = make(tiles=lambda key: raw if key == '1/2' else None)
  sock.hello(have=['1/1'], rt=4)          # the app of 2026-10-31 with signals: no layers, lanes or sidewalks
  feed.tick()
  assert received(sock) == encode_road_tile(roads, names, version=4)
  feed, sock, now, _ = make(tiles=lambda key: raw if key == '1/2' else None)
  sock.hello(have=['1/1'], rt=5)          # the app of 2026-11-01 before railroad crossings: no rails or crossings
  feed.tick()
  assert received(sock) == encode_road_tile(roads, names, version=5)
  feed, sock, now, _ = make(tiles=lambda key: raw if key == '1/2' else None)
  sock.hello(have=['1/1'], rt=6)
  feed.tick()
  assert received(sock) == raw and decode_road_tile(TileKey(14, 1, 2), received(sock)).version == 6
  feed, sock, now, _ = make(tiles=lambda key: b'SPRT\x02\x01broken' if key == '1/2' else None)
  sock.hello(have=['1/1'])
  feed.tick()
  assert 'm' not in sock.kinds()           # a broken file is skipped, not sent to be dropped


def test_free_drive_at_70_mph_has_the_tiles_ahead_long_before_the_car_gets_there():
  # Peter 2026-10-31: off navigation the dash map sometimes did not load ahead until the car got close. The comma side
  # is not why: with no route it sends the 3x3 tiles around the car (each about 2 km across), so a tile reaches the head
  # unit about a tile's drive before the car does. The head unit dropped them (MapView kept 700 m; FreeView now).
  from openpilot.starpilot.navigation.road_tiles import world_xy
  mph70, lead = 70 * 0.44704, 30.
  for bearing in (90., 45., 0., 200.):   # east along a row of tiles, across corners, north, and back south-west
    lat, lon = 33.0, -117.0
    value = snapshot(speed=mph70)
    clock = [100.]
    sock = Sock()
    feed = hf.HeadUnitFeed(read=lambda value=value: value, sock=sock, broadcasts=list,  # ty: ignore[invalid-argument-type]
                           tiles=lambda key: bytes(30_000), clock=lambda clock=clock: clock[0],
                           clock_ns=lambda clock=clock: int(clock[0] * 1e9), cover=lambda url: None)
    have: list[str] = []      # what the head unit holds, newest last (Feed.MAX_TILES 25)
    parts: dict[str, set] = {}
    arrived: dict[str, float] = {}
    entered: dict[str, float] = {}
    c, s = math.cos(math.radians(bearing)), math.sin(math.radians(bearing))
    for tick in range(int(600 / 0.05)):  # 10 minutes at the comma's 20 Hz
      t = clock[0] = 100. + tick * 0.05
      lat += mph70 * 0.05 * c / hf.METERS_PER_DEG
      lon += mph70 * 0.05 * s / (hf.METERS_PER_DEG * math.cos(math.radians(lat)))
      value['fix'] = (int(t * 1e9), lat, lon, bearing)
      if tick % 20 == 0:
        sock.hello(have=have[-64:], rt=3)
      sock.sent.clear()
      feed.tick()
      for message, _ in sock.sent:
        if message['t'] == 'm':
          got = parts.setdefault(message['k'], set())
          got.add(message['i'])
          if len(got) == message['n']:
            got.clear()
            have = [key for key in have if key != message['k']][-24:] + [message['k']]
            arrived.setdefault(message['k'], t)
      x, y = world_xy(lat, lon)
      entered.setdefault(f'{int(x)}/{int(y)}', t)
      if t < 112.:   # the first nine go one a second (TILE_SCAN_EVERY)
        continue
      # the free-drive view at 70 mph reaches about 800 m ahead and 1250 m to each side at its far edge: all held
      for ahead, side in ((800, 0), (800, -1250), (800, 1250), (0, 0)):
        north, east = ahead * c - side * s, ahead * s + side * c
        vx, vy = world_xy(lat + north / hf.METERS_PER_DEG, lon + east / (hf.METERS_PER_DEG * math.cos(math.radians(lat))))
        assert f'{int(vx)}/{int(vy)}' in have, f'bearing {bearing}: a tile in view missing at {t - 100:.1f} s'
    # the tiles sent as the car moves, not the nine around where it started
    later = {key: when for key, when in entered.items() if when > 112. and arrived.get(key, 1e9) > 112.}
    assert len(later) >= 4, f'bearing {bearing}: the drive should cross several tiles'
    for key, when in later.items():
      assert arrived[key] <= when - lead, f'bearing {bearing}: tile {key} came {when - arrived[key]:.0f} s ahead, want {lead:.0f}'


def test_datagrams_fit_one_frame():
  feed, sock, now, _ = make(snapshot(route=('s:1', [(-33.123456, -117.123456)] * 300)),
                            tiles=lambda key: bytes(5000))
  sock.hello(have=[])
  feed.tick()
  assert max(len(json.dumps(message, separators=(',', ':'))) for message, _ in sock.sent) < 1472


def test_private_addresses():
  assert hf.private('10.122.1.2') and hf.private('192.168.43.5') and hf.private('172.20.0.1')
  assert not hf.private('8.8.8.8') and not hf.private('172.32.0.1') and not hf.private('bogus')


def test_a_stop_keeps_the_heading_it_arrived_with():
  heading, second = hf.HeadingFilter(), 1_000_000_000
  assert heading(92.0, 8.0, 0., second) == 92.0
  assert heading(None, 0.0, 0., 2 * second) == 92.0     # stopped: GPS has no bearing
  assert heading(120.0, 0.0, 0., 3 * second) == 92.0    # nor a real one when it reports one
  assert hf.HeadingFilter()(None, 0.0, 0., second) is None
  assert heading(None, 5.0, 0., 4 * second) == 92.0     # rolling off before the GPS has a bearing: the gyro carries it
  for t in range(5, 14):
    assert heading(None, 5.0, 0., t * second) == 92.0
  assert heading(None, 5.0, 0., 14 * second) is None    # moving MAX_BEARING_GAP without a bearing: the old one is stale


def test_creeping_to_a_stop_without_a_bearing_keeps_the_heading():
  # Route 00000079--c1010e535e at 13:19:39: the head unit's GPS has no bearing under 1.2 m/s, vEgo touched exactly
  # STOPPED_SPEED (not "stopped") on a fix without one, the heading went to None and no pose went out while parked.
  heading, tenth = hf.HeadingFilter(), 100_000_000
  assert heading(180.0, 3.0, 0., tenth) == 180.0
  assert heading(None, hf.STOPPED_SPEED, 2.0, 2 * tenth) == 180.2   # the gyro still turns it
  for t in range(3, 1000):
    assert heading(None, 0.0, 0., t * tenth) == 180.2              # and the stop holds it for as long as it lasts
  assert heading(None, 2.0, 0., 1000 * tenth) == 180.2              # driving off before a bearing comes back


def test_a_bearing_gap_is_carried_by_the_gyro():
  heading, tenth = hf.HeadingFilter(), 100_000_000
  heading(90.0, 10.0, 0., tenth)
  assert math.isclose(heading(None, 10.0, 10.0, 6 * tenth), 95.0)   # ty: ignore[invalid-argument-type]  # 0.5 s at 10 deg/s
  assert math.isclose(heading(None, 10.0, 0., 16 * tenth), 95.0)  # ty: ignore[invalid-argument-type]
  assert heading(None, 10.0, 0., 28 * tenth) is None                 # a gap over MAX_GYRO_GAP: nothing to carry


def test_a_standstill_holds_the_last_pose_when_the_fix_goes():
  hold, tenth = hf.StopHold(), 100_000_000
  pose = {'lat': 33.0, 'lon': -117.0, 'hdg': 90.0, 'spd': 0.4, 'age': 0.3}
  assert hold(pose, 0.4, tenth) is pose
  held = hold(None, 0.0, 2 * tenth)
  assert held == {**pose, 'spd': 0., 'age': 0., 'held': 1}
  for t in range(3, 6000):                                     # ten minutes parked
    assert hold(None, 0.0, t * tenth) == held
  assert hold(None, None, 6000 * tenth) is None                # carState went stale: nothing says the car stands
  assert hold(None, 0.0, 6001 * tenth) is None                 # and it does not come back without a real pose


def test_a_moving_car_never_gets_a_held_pose():
  pose, tenth = {'lat': 33.0, 'lon': -117.0, 'hdg': 90.0, 'spd': 5.0, 'age': 0.}, 100_000_000
  hold = hf.StopHold()
  hold(pose, 5.0, tenth)
  assert hold(None, hf.STOPPED_SPEED, 2 * tenth) is None       # moving: carry()'s MAX_CARRY is the only limit
  hold = hf.StopHold()
  hold(pose, 0.9, tenth)
  for t in range(2, 57):                                       # creeping at 0.9 m/s rolls 5 m in about 5.6 s
    assert hold(None, 0.9, t * tenth) is not None
  assert hold(None, 0.9, 57 * tenth) is None
  hold = hf.StopHold()
  hold(pose, 0.0, tenth)
  assert hold(None, 0.0, 30 * tenth) is None                   # ticks too far apart to know the car stayed put


def test_a_parked_car_keeps_sending_its_pose_with_no_fix():
  value = snapshot(speed=0., still_speed=0.)
  feed, sock, now, _ = make(value)
  sock.hello()
  feed.tick()
  first = [m for m, a in sock.sent if m['t'] == 'p'][-1]
  assert 'held' not in first
  value['fix'] = None
  now[0] += 0.05
  feed.tick()
  held = [m for m, a in sock.sent if m['t'] == 'p'][-1]
  assert held['held'] == 1 and held['age'] == 0. and held['spd'] == 0.
  assert (held['lat'], held['lon'], held['hdg']) == (first['lat'], first['lon'], first['hdg'])
  value['still_speed'] = None                                  # an older reader, or no carState: no hold
  count = sock.kinds().count('p')
  now[0] += 0.05
  feed.tick()
  assert sock.kinds().count('p') == count


def test_heading_noise_is_damped_and_the_gyro_carries_turns():
  heading, tenth = hf.HeadingFilter(), 100_000_000
  heading(90.0, 20.0, 0., tenth)
  assert heading(95.0, 20.0, 0., 2 * tenth) == 91.5       # a noisy bearing moves it 30 percent
  assert round(heading(92.5, 20.0, 10., 3 * tenth), 6) == 92.5  # ty: ignore[no-matching-overload]  # a 10 deg/s right turn over 0.1 s
  wrap = hf.HeadingFilter()
  wrap(359.0, 20.0, 0., tenth)
  assert round(wrap(9.0, 20.0, 0., 2 * tenth), 6) == 2.0  # ty: ignore[no-matching-overload]  # across north the short way


def test_the_route_goes_again_as_soon_as_nav_comes_back():
  nav = {'icon': 'turn_left', 'distance': 400}
  value = snapshot(nav=nav, route=('s:1', [(33.0, -117.0), (33.0, -116.99)]))
  feed, sock, now, reads = make(value)
  sock.hello()
  feed.tick()
  assert sock.kinds().count('r') == 1
  value.update(nav=None, route=None)  # the head unit drops its route
  now[0] += 1
  feed.tick()
  value.update(nav=nav, route=('s:1', [(33.0, -117.0), (33.0, -116.99)]))
  now[0] += 1
  feed.tick()
  assert sock.kinds().count('r') == 2  # not five seconds later


def test_sign_shows_the_accepted_limit_then_the_one_seen_and_nothing_unknown():
  from types import SimpleNamespace as N
  assert hf.posted_limit(N(hasAccepted=True, acceptedSpeedLimit=13.4112, observationKind='unknown', speedLimit=0)) == 13.41
  assert hf.posted_limit(N(hasAccepted=False, acceptedSpeedLimit=0, observationKind='valid', speedLimit=15.6464)) == 15.65
  assert hf.posted_limit(N(hasAccepted=False, acceptedSpeedLimit=0, observationKind='unknown', speedLimit=15.6)) is None


def test_limit_detail_names_the_source_and_the_new_limit_waiting_for_the_driver():
  from types import SimpleNamespace as N
  base = {'hasAccepted': True, 'acceptedSpeedLimit': 13.4112, 'acceptedSource': 'map', 'observationKind': 'valid',
          'speedLimit': 15.6464, 'source': 'vision', 'hasPending': False, 'pendingSpeedLimit': 0., 'presentationId': 0,
          'pendingSource': '', 'automaticAdoptionPending': False}
  assert hf.limit_detail(N(**base)) == {'src': 'map', 'pend': None, 'psrc': '', 'auto': 0}
  waiting = {**base, 'hasPending': True, 'pendingSpeedLimit': 15.6464, 'presentationId': 7, 'pendingSource': 'vision'}
  assert hf.limit_detail(N(**waiting)) == {'src': 'map', 'pend': 15.65, 'psrc': 'vision', 'auto': 0}
  assert hf.limit_detail(N(**{**waiting, 'automaticAdoptionPending': True}))['auto'] == 1  # ty: ignore[not-subscriptable]
  assert hf.limit_detail(N(**{**waiting, 'presentationId': 0}))['pend'] is None  # ty: ignore[not-subscriptable]  # the comma shows it as unavailable
  seen = {**base, 'hasAccepted': False, 'acceptedSpeedLimit': 0.}
  assert hf.limit_detail(N(**seen))['src'] == 'vision'  # ty: ignore[not-subscriptable]
  assert hf.limit_detail(N(**{**seen, 'observationKind': 'unknown'})) is None
  assert hf.limit_detail(N(**{**seen, 'observationKind': 'unknown', **{k: waiting[k] for k in (
    'hasPending', 'pendingSpeedLimit', 'presentationId', 'pendingSource')}})) == {
    'src': '', 'pend': 15.65, 'psrc': 'vision', 'auto': 0}


def test_state_carries_limit_detail_only_when_there_is_one():
  feed, sock, now, value = make(snapshot(sl={'src': 'vision', 'pend': None, 'psrc': '', 'auto': 0}))
  sock.hello()
  feed.tick()
  assert next(message for message, _ in sock.sent if message['t'] == 's')['sl']['src'] == 'vision'
  feed, sock, now, value = make(snapshot())
  sock.hello()
  feed.tick()
  assert 'sl' not in next(message for message, _ in sock.sent if message['t'] == 's')


ART = 'https://i.scdn.co/image/ab67616d0000b273abc'
SONG = {'source': 'spotify', 'status': 'playing', 'title': 'Another Life', 'artist': 'RÜFÜS DU SOL', 'album': 'Surrender',
        'durationMs': 200000, 'position': {'ms': 1000, 'at': 1, 'speed': 1.0}, 'artwork': ART}


def tick_and_wait(feed):
  feed.tick()
  if feed._cover_thread is not None:
    feed._cover_thread.join(2)


def test_the_song_rides_in_the_state_without_its_position():
  feed, sock, now, _ = make(snapshot(media=dict(SONG)))
  sock.hello()
  feed.tick()
  state = next(message for message, _ in sock.sent if message['t'] == 's')
  assert state['media'] == {'status': 'playing', 'title': 'Another Life', 'artist': 'RÜFÜS DU SOL', 'source': 'spotify',
                            'art': hf.cover_id(ART), 'dur': 200000}
  assert state['pos'] == 200000  # anchored long ago: held at the end
  assert hf.elapsed_of({**SONG, 'position': {'ms': 1000, 'at': 0, 'speed': 1.0}}, 30000) == 31000
  assert hf.elapsed_of({**SONG, 'status': 'paused'}, 30000) == 1000
  assert hf.elapsed_of({**SONG, 'position': None}, 30000) is None
  assert hf.cover_id(ART) != 0 and hf.cover_id('') == 0


def test_no_song_no_card():
  feed, sock, now, _ = make()
  sock.hello()
  feed.tick()
  assert next(message for message, _ in sock.sent if message['t'] == 's')['media'] is None
  assert hf.media_of({**SONG, 'status': 'stopped'}) is None and hf.media_of({**SONG, 'title': ''}) is None
  assert hf.media_of({**SONG, 'artwork': ''})['art'] == 0  # ty: ignore[not-subscriptable]
  decomposed = 'Tha\u0301c Ni\u0303ng'  # a + combining acute, i + combining tilde
  assert hf.media_of({**SONG, 'title': decomposed})['title'] == 'Th\u00e1c N\u0129ng'  # ty: ignore[not-subscriptable]


def test_the_song_moving_on_does_not_resend_the_state():
  value = snapshot(media=dict(SONG))
  feed, sock, now, _ = make(value)
  sock.hello()
  feed.tick()
  sock.sent.clear()
  value['media'] = {**SONG, 'position': {'ms': 5000, 'at': 2, 'speed': 1.0}}
  now[0] += 0.05
  feed.tick()
  assert 's' not in sock.kinds()
  value['media'] = {**SONG, 'status': 'paused'}
  now[0] += 0.05
  feed.tick()
  assert 's' in sock.kinds()


def test_cover_is_fetched_once_then_sent_in_chunks_and_repeated():
  raw, fetched = bytes(range(256)) * 9, []   # 2304 bytes: three datagrams
  def cover(url):
    fetched.append(url)
    return raw
  feed, sock, now, _ = make(snapshot(media=dict(SONG)), cover=cover)
  sock.hello()
  tick_and_wait(feed)
  now[0] += 0.05
  feed.tick()
  parts = [message for message, _ in sock.sent if message['t'] == 'a']
  assert [p['i'] for p in parts] == [0, 1, 2] and {p['n'] for p in parts} == {3} and {p['id'] for p in parts} == {hf.cover_id(ART)}
  assert b''.join(base64.b64decode(p['b']) for p in parts) == raw
  assert max(len(json.dumps(message, separators=(',', ':'))) for message, _ in sock.sent) < 1472
  sock.sent.clear()
  now[0] += 1
  sock.hello()
  feed.tick()
  assert 'a' not in sock.kinds()            # not again straight away
  now[0] += hf.COVER_EVERY
  sock.hello()
  feed.tick()
  assert sock.kinds().count('a') == 3       # every COVER_EVERY s while the song is on
  assert fetched == [ART]                   # downloaded once
  sock.sent.clear()
  sock.hello(address=('10.122.0.21', 40000))
  now[0] += 1
  feed.tick()
  assert sock.kinds(('10.122.0.21', 40000)).count('a') == 3   # a new head unit gets it at once


def test_no_cover_sent_without_a_song_or_when_the_download_fails():
  value = snapshot(media={**SONG, 'artwork': ''})
  fetched = []
  feed, sock, now, _ = make(value, cover=lambda url: fetched.append(url))
  sock.hello()
  tick_and_wait(feed)
  assert not fetched and 'a' not in sock.kinds()
  value['media'] = dict(SONG)
  now[0] += 0.05
  tick_and_wait(feed)
  now[0] += 0.05
  feed.tick()
  assert fetched == [ART] and 'a' not in sock.kinds()   # the download came back empty


def test_a_new_song_drops_the_old_cover():
  value = snapshot(media=dict(SONG))
  feed, sock, now, _ = make(value, cover=lambda url: url.encode())
  sock.hello()
  tick_and_wait(feed)
  other = ART + 'def'
  value['media'] = {**SONG, 'title': 'Innerbloom', 'artwork': other}
  sock.sent.clear()
  now[0] += 0.05
  tick_and_wait(feed)
  now[0] += 0.05
  feed.tick()
  parts = [message for message, _ in sock.sent if message['t'] == 'a']
  assert {p['id'] for p in parts} == {hf.cover_id(other)} and base64.b64decode(parts[0]['b']) == other.encode()


def test_fetch_cover_shrinks_to_a_small_jpeg(monkeypatch):
  import io
  from PIL import Image
  big = io.BytesIO()
  Image.new('RGB', (640, 640), (200, 80, 40)).save(big, 'JPEG')
  class Response(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *_): pass  # ty: ignore[incompatible-method-override]
  monkeypatch.setattr(hf.urllib.request, 'urlopen', lambda url, timeout: Response(big.getvalue()))
  out = hf.fetch_cover(ART)
  assert out[:2] == b'\xff\xd8' and Image.open(io.BytesIO(out)).size == (hf.COVER_PX, hf.COVER_PX) and len(out) < 4000  # ty: ignore[invalid-argument-type, not-subscriptable]
  monkeypatch.setattr(hf.urllib.request, 'urlopen', lambda url, timeout: Response(bytes(hf.COVER_MAX_BYTES + 1)))
  assert hf.fetch_cover(ART) is None
  def down(url, timeout):
    raise OSError('no network')
  monkeypatch.setattr(hf.urllib.request, 'urlopen', down)
  assert hf.fetch_cover(ART) is None


def test_route_traffic_rides_in_each_chunk_and_a_traffic_change_resends_it():
  points = [(33.0 + i * 1e-4, -117.0) for i in range(130)]
  levels = [i % 5 for i in range(130)]
  value = snapshot(nav={'road': 'Bolsa Ave'}, route=hf.route_of('s:1', points, levels))
  feed, sock, now, _ = make(value)
  sock.hello()
  feed.tick()
  parts = [message for message, _ in sock.sent if message['t'] == 'r']
  assert [len(p['c']) for p in parts] == [len(p['pts']) for p in parts] == [50, 50, 30]
  assert sum((p['c'] for p in parts), []) == levels
  first = parts[0]['id']
  sock.sent.clear()
  now[0] += 0.05
  feed.tick()
  assert 'r' not in sock.kinds()  # same traffic: not before ROUTE_EVERY
  value['route'] = hf.route_of('s:1', points, [3] * 130)
  now[0] += 0.05
  feed.tick()
  parts = [message for message, _ in sock.sent if message['t'] == 'r']
  assert len(parts) == 3 and parts[0]['id'] != first and parts[0]['c'] == [3] * 50


def test_route_without_matching_traffic_sends_no_c_and_keeps_its_old_id():
  points = [(33.0, -117.0), (33.1, -117.0)]
  assert hf.route_of('s:1', points, []) == ('s:1', points, None)
  assert hf.route_of('s:1', points, [1]) == ('s:1', points, None)  # one short
  assert hf.route_of('s:1', points, [9, 2])[2] == [0, 2]  # unknown levels read as unknown
  feed, sock, _, _ = make(snapshot(route=hf.route_of('s:1', points, [])))
  sock.hello()
  feed.tick()
  part = next(message for message, _ in sock.sent if message['t'] == 'r')
  assert 'c' not in part and part['id'] == hf.zlib.crc32(b's:1')


def test_instruction_sends_the_road_and_its_route_number():
  from types import SimpleNamespace
  step = SimpleNamespace(maneuverType='turn', maneuverModifier='slight left', distanceMeters=1609.3, exitNumber=0,
                         exitDegrees=0, drivingLeft=False, text='Keep left onto US 75 South',
                         roadName='North Central Expressway', roadRef='US 75')
  sent = hf.instruction(step)
  assert (sent['road'], sent['ref'], sent['text']) == ('North Central Expressway', 'US 75', 'Keep left onto US 75 South')


def test_instruction_sends_the_lanes_and_toward_only_when_given():
  from types import SimpleNamespace
  lane = SimpleNamespace
  step = SimpleNamespace(maneuverType='off ramp', maneuverModifier='slightRight', distanceMeters=800., exitNumber=0,
                         exitDegrees=0, drivingLeft=False, text='Exit 34 I 635 East', roadName='US 75', roadRef='US 75',
                         lanes=[lane(directions=1, active=False, activeDirection=0),
                                lane(directions=3, active=True, activeDirection=2)], toward='Garland')
  sent = hf.instruction(step)
  assert (sent['lanes'], sent['toward']) == ([[1, 0, 0], [3, 1, 2]], 'Garland')
  assert len(json.dumps(sent, separators=(',', ':'))) < 400
  step.lanes, step.toward = [], ''
  assert 'lanes' not in hf.instruction(step) and 'toward' not in hf.instruction(step)


class FakeTraffic:
  def __init__(self, payloads):
    self.payloads, self.wanted, self.idled = payloads, [], 0
  def want(self, keys): self.wanted.append(list(keys))
  def idle(self): self.idled += 1
  def current(self, keys): return [(k, *self.payloads[k]) for k in keys if k in self.payloads]
  def close(self): pass


def test_traffic_tiles_go_only_to_head_units_that_draw_them():
  big = bytes(range(256)) * 9  # 2304 bytes: three datagrams
  traffic = FakeTraffic({'1/1': (1, big), '1/2': (1, b'x')})
  feed, sock, now, _ = make()
  feed.traffic = traffic
  sock.hello()
  feed.tick()
  assert 'q' not in sock.kinds() and traffic.wanted == []   # no tq: nothing asked, nothing sent
  sock.hello(tq=1)
  now[0] += 0.05
  feed.tick()
  parts = [m for m, _ in sock.sent if m['t'] == 'q']
  assert {p['k'] for p in parts} == {'1/1'} and [p['i'] for p in parts] == [0, 1, 2]
  assert all(set(p) == {'v', 't', 'k', 'i', 'n', 'b'} and p['n'] == 3 for p in parts)
  assert b''.join(base64.b64decode(p['b']) for p in parts) == big
  assert max(len(json.dumps(m, separators=(',', ':'))) for m, _ in sock.sent) < 1472
  sock.sent.clear()
  now[0] += 0.05
  sock.hello(tq=1)
  feed.tick()
  assert [p['k'] for p, _ in sock.sent if p['t'] == 'q'] == ['1/2']   # the next tile, nearest first
  sock.sent.clear()
  for _ in range(3):
    now[0] += 0.05
    sock.hello(tq=1)
    feed.tick()
  assert 'q' not in sock.kinds()                                     # all sent, nothing changed
  traffic.payloads['1/2'] = (2, b'y')                                # a refetch that changed
  now[0] += 0.05
  sock.hello(tq=1)
  feed.tick()
  assert [p['k'] for p, _ in sock.sent if p['t'] == 'q'] == ['1/2']
  sock.sent.clear()
  sock.hello(address=('10.122.0.21', 40001), tq=1)                   # a head unit (re)connecting gets them all again
  feed.tick()
  now[0] += 0.05
  sock.hello(address=('10.122.0.21', 40001), tq=1)
  feed.tick()
  assert {p['k'] for p, a in sock.sent if p['t'] == 'q' and a == ('10.122.0.21', 40001)} == {'1/1', '1/2'}


def test_traffic_fetching_stops_when_the_head_unit_does_not_draw_it():
  traffic = FakeTraffic({})
  feed, sock, now, _ = make()
  feed.traffic = traffic
  sock.hello(tq=1)
  feed.tick()
  assert traffic.wanted
  sock.hello()
  now[0] += 0.05
  feed.tick()
  assert traffic.idled >= 1


def test_traffic_chunks_never_take_the_road_tiles_share():
  raw = bytes(range(256)) * 200   # 51200 bytes: 52 datagrams, more than a tick's share
  feed, sock, now, _ = make(tiles=lambda key: raw if key == '1/1' else None)
  feed.traffic = FakeTraffic({'1/2': (1, b'z' * 3000)})
  sock.hello(have=[], tq=1)
  feed.tick()
  assert sum(1 for m, _ in sock.sent if m['t'] == 'm') == hf.TILE_CHUNKS_PER_TICK
  assert 'q' not in sock.kinds()


def test_vasm_reaches_the_gear_gate_without_an_import_error():
  # 2026-11-15: line 394 imported car from openpilot.cereal, which has none; every fresh, CAN-valid sample raised
  # ImportError, was swallowed, and the dash never got a V-ASM flag. A park-gear sample must stop at the gear gate.
  from types import SimpleNamespace as NS
  from opendbc.car.structs import car
  logs = []
  reader = object.__new__(hf.CerealReader)
  reader._vasm_source, reader._vasm_saved, reader._vasm_read, reader.params = None, None, -math.inf, None  # ty: ignore[invalid-assignment]
  reader._vasm_log = lambda name, **kw: logs.append((name, kw))
  assert reader.vasm(True, NS(canValid=True, gearShifter=car.CarState.GearShifter.park), 100.) == (False, False)
  assert [n for n, kw in logs if n == 'hu_feed_vasm_error'] == []
  assert [kw['gate'] for n, kw in logs if n == 'hu_feed_vasm_gate'] == ['gear']
  reader.close()


def test_aa_tunnel_stays_silent_until_head_unit_announces_ready():
  feed, sock, now, _ = make()
  feed.attach_aa()
  feed.tick()
  assert feed.drain_aa() == []
  assert not feed.aa_active()
  assert any(m['t'] == 'b' for m, _ in sock.sent)


def test_aa_tunnel_carries_feed_and_silences_udp_when_active():
  feed, sock, now, _ = make(tiles=lambda key: b'tile' if key == '1/1' else None)
  logs = []
  feed.log = lambda name, **kw: logs.append((name, kw))
  feed.attach_aa()
  feed.receive_aa(json.dumps({'v': 1, 't': 'ready'}).encode())
  feed.tick()
  beacons = [json.loads(item) for item in feed.drain_aa(16)]
  assert [b['t'] for b in beacons] == ['b']
  sock.sent.clear()
  feed.receive_aa(json.dumps({'v': 1, 't': 'h', 'have': [], 'rt': 6, 'tq': 1}).encode())
  now[0] += 0.05
  assert not feed.tick()
  assert feed.aa_active()
  sent_aa = [json.loads(item) for item in feed.drain_aa(16)]
  kinds = [m['t'] for m in sent_aa]
  assert 's' in kinds and 'p' in kinds and 'm' in kinds
  # While the AA tunnel is active, zero UDP packets or broadcasts go out on wlan0.
  assert sock.sent == []
  assert any(name == 'hu_feed_aa_peer' for name, _ in logs)

  # Once the AA peer stops sending hellos past PEER_TIMEOUT, UDP beacons resume.
  now[0] += hf.PEER_TIMEOUT + 0.1
  assert feed.tick()
  assert not feed.aa_active()
  assert any(m['t'] == 'b' for m, _ in sock.sent)
  assert any(name == 'hu_feed_aa_peer_lost' for name, _ in logs)

  # Reattaching or detaching resets AA tunnel state cleanly.
  feed.detach_aa()
  assert not feed.aa_active()
  assert feed.drain_aa() == []


def test_aa_tunnel_prioritizes_state_and_pose_over_tile_burst():
  big_tile = b'x' * (hf.TILE_CHUNK * 30)
  feed, _, now, _ = make(tiles=lambda key: big_tile if key == '1/1' else None)
  feed.attach_aa()
  feed.receive_aa(json.dumps({'v': 1, 't': 'h', 'have': [], 'rt': 6, 'tq': 1}).encode())
  now[0] += 0.05
  feed.tick()  # queues 's', 'p', and 20 chunks of 'm'
  # Advance 1 s and tick again before draining: state and pose update, while bulk backpressure holds extra tiles.
  now[0] += 1.0
  feed.tick()
  batch = [json.loads(item) for item in feed.drain_aa(limit=8, bulk_limit=2)]
  kinds = [m['t'] for m in batch]
  assert kinds[:3] == ['b', 's', 'p']
  assert kinds.count('m') == 2
  assert len(feed._aa_bulk) == 18
