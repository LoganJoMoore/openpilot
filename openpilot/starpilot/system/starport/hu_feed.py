"""Turn guidance, openpilot's mode and the car's position for the head unit's cluster map (tools/head_unit/aaroad).

The cluster map colors the route by what openpilot is doing (exp orange, chill green, lateral-only blue,
white when openpilot is not driving) and draws the car on the road map around it. Android Auto's own nav
channel carries only the next turn as text and a picture, about once a second, and only while the comma is
the head unit's Android Auto source, so this rides on the LAN the two share instead.

The comma reaches the head unit's Android Auto over the AAWireless dongle, which gives no IP route to the
head unit; both are on the phone hotspot, so this uses that network. A beacon goes out once a second on
each broadcast-capable interface and says only "a comma is here". A head unit that wants the feed answers
with a hello; the comma then sends to that address alone, and stops when the hellos stop. With no head
unit asking, nothing about the drive leaves the comma and the sensors are never read.

Every datagram is one JSON object with "v" (VERSION) and "t" (kind):
  b  beacon, broadcast, 1 Hz: {"port"}
  h  hello, head unit -> comma, about 1 Hz: {"have": ["x/y", ...], "rt"} road tiles it holds; no "have", no tiles.
     rt is the newest road tile format it reads (2: street names per line, 3: bridge flags too, 4: traffic signal
     points too, 5: layers, lanes and walks too, 6: railroad crossings and rail lines too); a newer tile, or any
     but format 1 without rt, is turned back into the format it reads (an older app drops anything else, and the
     comma would resend it every TILE_RETRY s); "tq": 1 says it draws traffic tiles (q), else it gets none
  s  state, 1 Hz and on change: {"mode", "metric", "nav", "limit", "media", "pos"}; nav is null unless a route is guiding;
     nav may carry "lanes": [[directions, use, arrow], ...] left to right (directions the OR of the lane's arrows:
     straight 1, slight right 2, right 4, sharp right 8, uturn 16, sharp left 32, left 64, slight left 128, merge left
     256, merge right 512; use 1 for a lane to take; arrow the one to take) and "toward" ("Garland"), each left out
     when not given (older apps ignore both);
     through a GPS gap of up to 20 s it stays the last step, counted down at the car's speed, with "held": 1 (older
     apps ignore it); arrival, End navigation, a new destination or a reroute still null it at once (guidance_hold);
     limit (m/s) is the speed limit openpilot goes by, or null; "sl" (left out without one; older apps ignore it) says
     more about it: {"src": where limit came from ("vision", "map", "dashboard", "online", or ""), "pend": a new limit
     (m/s) waiting for the driver's Accept/Decline on the cruise buttons or about to be adopted, else null, "psrc": the
     pend's source, "auto": 1 when pend adopts by itself}; media is the song playing or paused, else null:
     {"status": "playing"|"paused", "title", "artist", "source": "spotify"|"phone", "art", "dur"}, art the id of its  # codespell:ignore dur
     cover (crc32 of the cover URL) or 0 without one, dur the song length in ms or 0. pos is how far into the song it  # codespell:ignore dur
     is (ms) when sent, or null; it is left out of the change check, so a playing song does not resend every tick.
  r  route, on change and every ROUTE_EVERY s: {"id", "i", "n", "pts": [[lat, lon], ...], "c": [level, ...]}, n datagrams;
     c is the traffic on each point's stretch to the next, one per pts entry (0 unknown, 1 low, 2 moderate, 3 heavy,
     4 severe), left out when navigationd gives none. id is the crc32 of a key that includes c's hash, so new traffic
     makes a new id (the head unit ignores a repeated one); an older app ignores c
  p  pose, 20 Hz: {"lat", "lon", "hdg", "spd", "age", "b", "bl", "br", "tl", "tr", "held"}, the last GPS fix carried forward to now; "b": 1 while
     the car is braking (brake_of), left out otherwise, so an older app ignores it; "bl"/"br": 1 while that side's blind
     spot warns (car or V-ASM, blind_of), likewise left out otherwise; "tl"/"tr": 1 while carState's left/right turn
     signal is on (both = hazards, blinkers_of; 2026-11-14), left out otherwise, so an older app ignores it; at a standstill with no fresh fix
     the last pose goes on with age 0, spd 0 and "held": 1 (StopHold), left out otherwise
  m  road tile, one at a time: {"k": "x/y", "i", "n", "b": base64}; the stored zoom-14 file (road_tiles.py),
     in the hello's rt format or older
  q  traffic tile, only to a head unit whose hello has "tq": 1 (it draws traffic): {"k": "x/y", "i", "n", "b": base64},
     the 3x3 zoom-14 tiles around the car, chunked as m; payload layout in navigation/traffic_tiles.py. A tile
     with no congested roads is still sent (no lines) so stale traffic is cleared; resent when it changes and on connect
  a  album cover, once it is downloaded and every COVER_EVERY s while a song is on: {"id", "i", "n", "b": base64};
     a COVER_PX square JPEG, id as media's art
"""
from __future__ import annotations

import base64
import fcntl
import json
import math
import socket
import struct
import threading
import time
import unicodedata
import urllib.request
import zlib
from collections import deque
from collections.abc import Callable

PORT = 47312
VERSION = 1
POSE_HZ = 20.
STATE_EVERY = 1.
BEACON_EVERY = 1.
ROUTE_EVERY = 5.
PEER_TIMEOUT = 5.
ROUTE_CHUNK = 50           # points per datagram, under 1.3 kB
TILE_CHUNK = 1000          # tile bytes per datagram, about 1.4 kB once base64'd
TILE_CHUNKS_PER_TICK = 20  # 400 datagrams a second at most
TILE_SCAN_EVERY = 1.       # s between looks for a tile the head unit lacks
TILE_RETRY = 3.            # s after sending a tile before it goes again, if the hellos still lack it
# navigationd publishes once a second but can pause for a few seconds while it reroutes. A missing nav makes the
# cluster drop the route and fall back to every nearby street in grey, so a pause shorter than this keeps the last turn.
NAV_HOLD_NS = 10_000_000_000
VASM_ERROR_EVERY = 30.      # s between logs of the exception vasm() swallows
MAX_CARRY = 1.             # s: past this a fix is too old to carry forward
METERS_PER_DEG = 111_320.
MODES = ('exp', 'chill', 'aol', 'off')
MEDIA_EVERY = 1.           # s between reads of the song (a small file the soloist supervisor rewrites)
COVER_EVERY = 30.          # s between repeats of the cover, so a head unit that missed a datagram gets it whole
COVER_PX = 56              # the card draws it about 40 px square
COVER_MAX_BYTES = 2 * 1024 * 1024
COVER_TIMEOUT = 5.

_IFF_UP, _IFF_BROADCAST = 0x1, 0x2
_SIOCGIFFLAGS, _SIOCGIFADDR, _SIOCGIFBRDADDR = 0x8913, 0x8915, 0x8919
# aa0 is the AAWireless dongle's Wi-Fi: the head unit is behind its USB side, never on that network.
_SKIP = ('lo', 'aa')


def mode_of(enabled: bool, experimental: bool, lat_active: bool, desired_long: bool | None) -> str:
  """What openpilot is doing, as the driver sees it. desired_long: the AOL axis's longitudinal intent while
  AOL runs (None without a fresh axis), since AOL keeps selfdrive enabled for lateral alone."""
  if enabled and desired_long is not False:
    return 'exp' if experimental else 'chill'
  return 'aol' if lat_active else 'off'


# The heading turns the whole heading-up map, so its noise shows as the road swinging under the car (2026-10-29 video,
# a few degrees frame to frame at 48 mph). Below walking speed GPS has no real heading (the comma's still read about
# 40 deg accuracy and wandered 5 deg at a stop) and the car cannot turn, so a stop keeps the heading it arrived with.
# Moving, the gyro carries the heading between fixes and each GPS bearing pulls it only part of the way.
# The head unit's GPS (the only fix on route 00000079--c1010e535e, 2026-11-01, the comma's own never fixed) gives no
# bearing below about 1.2 m/s, so creeping to a stop at about 1 m/s the old filter dropped the heading, could not get
# one back at a standstill, and sent no pose until the car drove off: the dash map hid at 13:20 while parked. A fix
# with no bearing now keeps the heading the gyro carries, for up to MAX_BEARING_GAP s of moving without one.
STOPPED_SPEED = 1.0
BEARING_GAIN = 0.3
MAX_GYRO_GAP = 1.  # s: past this the held heading is too old to carry
MAX_BEARING_GAP = 10.  # s moving with no GPS bearing before the gyro-carried heading counts as stale


class HeadingFilter:
  def __init__(self):
    self.heading: float | None = None
    self.stamp = 0
    self.bearing_stamp = 0  # last time a bearing came in, or the car stood (it cannot turn then)

  def __call__(self, bearing: float | None, speed: float, yaw_rate: float, now_ns: int) -> float | None:
    """Heading (deg) to send with the fix, None when there is none. yaw_rate in deg/s, + right."""
    if self.heading is not None and speed < STOPPED_SPEED:
      self.stamp = self.bearing_stamp = now_ns
      return self.heading
    dt = (now_ns - self.stamp) * 1e-9
    if self.heading is None or not 0 <= dt <= MAX_GYRO_GAP:
      self.heading = bearing  # nothing to carry: start again from the GPS, or have no heading
      self.bearing_stamp = now_ns
    else:
      predicted = self.heading + yaw_rate * dt
      if bearing is not None:
        self.heading = (predicted + BEARING_GAIN * ((bearing - predicted + 180) % 360 - 180)) % 360
        self.bearing_stamp = now_ns
      elif 0 <= (now_ns - self.bearing_stamp) * 1e-9 <= MAX_BEARING_GAP:
        self.heading = predicted % 360  # a slow fix with no bearing: the gyro carries the turn
      else:
        self.heading = None  # moving too long without a bearing: the old one is stale
    self.stamp = now_ns
    return self.heading


# A stop also keeps the car where it is when the fix itself goes (no source, or one older than MAX_CARRY): the wheels
# say the car has not moved, so the last pose is still right. Without this a GPS that drops out at a standstill hides
# the dash map after its 60 s hold. It is sent as fresh (age 0, speed 0, "held": 1) for as long as carState stays
# fresh, the car stays under STOPPED_SPEED and the wheels have rolled under STOP_HOLD_DISTANCE since; any of those
# failing drops it, so a moving car never gets a held pose beyond MAX_CARRY.
STOP_HOLD_DISTANCE = 5.  # m the wheels may roll from the last real pose before it no longer stands for the car
STOP_HOLD_GAP = 1.       # s between ticks past which the hold lost track of the wheels
CAR_STATE_FRESH_NS = 500_000_000  # carState comes at 100 Hz


class StopHold:
  def __init__(self):
    self.pose: dict | None = None
    self.stamp = 0
    self.rolled = 0.

  def __call__(self, pose: dict | None, speed: float | None, now_ns: int) -> dict | None:
    """The pose to send: pose itself when there is one, else the last one while the car stands. speed: vEgo from a
    fresh carState, None when there is none."""
    dt = (now_ns - self.stamp) * 1e-9
    self.stamp = now_ns
    if pose is not None:
      self.pose, self.rolled = pose, 0.
      return pose
    if self.pose is None or speed is None or not math.isfinite(speed) or not 0 <= dt <= STOP_HOLD_GAP:
      self.pose = None
      return None
    self.rolled += max(speed, 0.) * dt
    if speed >= STOPPED_SPEED or self.rolled > STOP_HOLD_DISTANCE:
      self.pose = None
      return None
    return {**self.pose, 'spd': 0., 'age': 0., 'held': 1}


BRAKE_ACCEL = -0.5  # m/s^2: openpilot's own long command firmer than this lights the cluster car's brake lights


def brake_of(car_state, car_control) -> bool:
  """Whether the car is braking, for the cluster car's brake lights: the driver on the pedal, or openpilot's long
  control asking for more than BRAKE_ACCEL. carState.brakeLights is deprecated and the Honda carstate does not fill
  a brake-light field, so the lights follow these two. Either message may be None (not seen yet)."""
  if car_state is not None and car_state.brakePressed:
    return True
  if car_control is None or not car_control.longActive:
    return False
  accel = float(car_control.actuators.accel)
  return math.isfinite(accel) and accel < BRAKE_ACCEL


def blind_of(car_state, vasm) -> tuple[bool, bool]:
  """(left, right) blind-spot warning for the cluster car's side glow: the car's own blind-spot monitor OR the V-ASM
  warning, as the car screen draws it. car_state None (not seen yet) adds nothing; vasm None is (False, False)."""
  left = bool(car_state.leftBlindspot) if car_state is not None else False
  right = bool(car_state.rightBlindspot) if car_state is not None else False
  vasm_left, vasm_right = (bool(vasm[0]), bool(vasm[1])) if vasm is not None else (False, False)
  return left or vasm_left, right or vasm_right


def blinkers_of(car_state) -> tuple[bool, bool]:
  """(left, right) turn signal as carState says it. car_state None (not seen yet or stale) is (False, False)."""
  if car_state is None:
    return False, False
  return bool(car_state.leftBlinker), bool(car_state.rightBlinker)


def carry(fix: tuple, speed: float, yaw_rate: float, now_ns: int) -> dict | None:
  """The fix (stamp_ns, lat, lon, bearing_deg) moved on to now at speed (m/s) and yaw_rate (deg/s, + right)."""
  stamp, lat, lon, bearing = fix
  age = (now_ns - stamp) * 1e-9
  if not 0 <= age <= MAX_CARRY:
    return None
  speed = speed if math.isfinite(speed) and speed > 0 else 0.
  yaw_rate = yaw_rate if math.isfinite(yaw_rate) else 0.
  heading = bearing + yaw_rate * age
  if speed:
    mean = math.radians(bearing + yaw_rate * age / 2)
    lat += speed * age * math.cos(mean) / METERS_PER_DEG
    lon += speed * age * math.sin(mean) / (METERS_PER_DEG * max(0.01, math.cos(math.radians(lat))))
  return {'lat': round(lat, 7), 'lon': round(lon, 7), 'hdg': round(heading % 360, 1), 'spd': round(speed, 2),
          'age': round(age, 3)}


def private(address: str) -> bool:
  try:
    a, b = (int(part) for part in address.split('.')[:2])
  except ValueError:
    return False
  return a == 10 or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168)


def broadcast_addresses() -> list[str]:
  """Directed broadcast address of each up, broadcast-capable interface (wlan0 on the phone hotspot)."""
  result = []
  probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  try:
    for _, name in socket.if_nameindex():
      if name.startswith(_SKIP):
        continue
      packed = struct.pack('256s', name.encode()[:15])
      try:
        flags = struct.unpack('H', fcntl.ioctl(probe.fileno(), _SIOCGIFFLAGS, packed)[16:18])[0]
        if flags & (_IFF_UP | _IFF_BROADCAST) != _IFF_UP | _IFF_BROADCAST:
          continue
        fcntl.ioctl(probe.fileno(), _SIOCGIFADDR, packed)  # raises with no IPv4 address
        result.append(socket.inet_ntoa(fcntl.ioctl(probe.fileno(), _SIOCGIFBRDADDR, packed)[20:24]))
      except OSError:
        continue
  finally:
    probe.close()
  return result


def tile_reader() -> Callable[[str], bytes | None]:
  from openpilot.starpilot.navigation.offline_roads import TileStore
  from openpilot.starpilot.navigation.road_tiles import DATA_ZOOM, TileKey
  store = TileStore()

  def read(name: str) -> bytes | None:
    x, y = (int(part) for part in name.split('/'))
    return store.read(TileKey(DATA_ZOOM, x, y))
  return read


def tile_for(raw: bytes, version: int) -> bytes:
  """A stored tile in a format the head unit reads: head unit apps from before 2026-10-30 take only format 1."""
  from openpilot.starpilot.navigation.road_tiles import downgrade_road_tile, road_tile_version
  have = road_tile_version(raw)
  if have is None or have <= version:
    return raw
  return downgrade_road_tile(raw, version)


def tiles_around(lat: float, lon: float) -> list[str]:
  """The tile under the car and its eight neighbors, nearest first."""
  from openpilot.starpilot.navigation.road_tiles import world_xy
  x, y = world_xy(lat, lon)
  cx, cy = int(x), int(y)
  ring = sorted(((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)),
                key=lambda d: (cx + d[0] + 0.5 - x) ** 2 + (cy + d[1] + 0.5 - y) ** 2)
  return [f'{cx + dx}/{cy + dy}' for dx, dy in ring]


def media_of(song: dict | None) -> dict | None:
  """The song as the cluster's music card shows it: what is playing, from where, and which cover goes with it."""
  if not isinstance(song, dict) or song.get('status') not in ('playing', 'paused') or not song.get('title'):
    return None
  url = song.get('artwork') or ''
  # precomposed letters: a base letter plus loose accent marks (as some Vietnamese tags come) stacks badly on the
  # head unit's old text renderer, while every precomposed Vietnamese letter is in the card's font
  return {'status': song['status'], 'title': nfc(song['title']), 'artist': nfc(song.get('artist') or ''),
          'source': str(song.get('source') or ''), 'art': cover_id(url) if isinstance(url, str) else 0,
          'dur': song['durationMs'] if isinstance(song.get('durationMs'), int) and song['durationMs'] > 0 else 0}


def elapsed_of(song: dict | None, now_ms: float) -> int | None:
  """How far into the song it is, in ms, for the ring round the play button; None when the player gives no position."""
  if not isinstance(song, dict) or not isinstance(song.get('position'), dict):
    return None
  p, duration = song['position'], song.get('durationMs')
  try:
    value = p['ms'] + max(0.0, now_ms - p['at']) * p.get('speed', 1.0) if song.get('status') == 'playing' else p['ms']
  except (KeyError, TypeError):
    return None
  return int(max(0, min(duration, value) if isinstance(duration, int) and duration > 0 else value))


def nfc(text) -> str:
  return unicodedata.normalize('NFC', str(text))


def cover_id(url: str) -> int:
  return zlib.crc32(url.encode()) & 0xffffffff if url else 0


def fetch_cover(url: str) -> bytes | None:
  """The cover at url (now_playing has already held it to Spotify's image hosts), as a small JPEG; None if it fails."""
  import io
  from PIL import Image
  try:
    with urllib.request.urlopen(url, timeout=COVER_TIMEOUT) as response:
      raw = response.read(COVER_MAX_BYTES + 1)
    if len(raw) > COVER_MAX_BYTES:
      return None
    image = Image.open(io.BytesIO(raw)).convert('RGB').resize((COVER_PX, COVER_PX), Image.LANCZOS)
    out = io.BytesIO()
    image.save(out, 'JPEG', quality=80)
    return out.getvalue()
  except Exception:
    return None


class CerealReader:
  """Everything the feed sends, from cereal; opened on the first hello so an idle feed costs no sockets."""
  SERVICES = ('selfdriveState', 'carControl', 'carState', 'aolAxisState', 'deviceMotion', 'starpilotNavigation',
              'gpsLocationExternal', 'gpsLocation', 'starpilotCarState', 'slcState')

  _vasm_log = staticmethod(lambda *_, **__: None)  # HeadUnitFeed sets the instance's to its log; evidence only
  _vasm_gate = None
  _vasm_error_at = -math.inf

  def __init__(self):
    from openpilot.cereal import messaging
    from openpilot.common.params import Params
    self.sm = messaging.SubMaster(list(self.SERVICES))
    self.params = Params()
    self._metric = (-math.inf, False)
    self._media = (-math.inf, None)
    self._layout = None
    self._heading = HeadingFilter()
    from openpilot.starpilot.navigation.guidance_hold import GuidanceHold
    self._guidance = GuidanceHold()
    self._route = None
    self._vasm_source = None
    self._vasm_saved = None
    self._vasm_read = -math.inf

  def _gate(self, name: str) -> None:
    """Log which gate vasm() returned at, once per change (2026-11-14: V-ASM warned on the comma, never glowed on the dash)."""
    if name != self._vasm_gate:
      self._vasm_gate = name
      self._vasm_log('hu_feed_vasm_gate', gate=name)

  def _vasm_failed(self, where: str, error: BaseException, now: float) -> None:
    """The exception a swallowed failure hid, at most once per VASM_ERROR_EVERY s."""
    if now - self._vasm_error_at >= VASM_ERROR_EVERY:
      self._vasm_error_at = now
      self._vasm_log('hu_feed_vasm_error', where=where, error=f'{type(error).__name__}: {error}')

  def close(self) -> None:
    source, self._vasm_source = self._vasm_source, None
    if source is not None:
      try:
        source.close()
      except Exception:
        pass

  def vasm(self, fresh: bool, car_state, now: float) -> tuple[bool, bool]:
    """V-ASM side warnings, gated on a fresh drive-gear carState with canValid, saved
    preferences readable/valid/enabled and a clock pair. Anything wrong, or any exception: (False, False)."""
    try:
      if not fresh:
        self._gate('not_fresh')
        return False, False
      if not car_state.canValid:
        self._gate('can_invalid')
        return False, False
      from opendbc.car.structs import car  # not openpilot.cereal: it has no car (11-15: every sample raised ImportError)
      if car_state.gearShifter != car.CarState.GearShifter.drive:
        self._gate('gear')
        return False, False
      if self._vasm_source is None:
        from openpilot.starpilot.ui.pip_warning import PiPWarningSource
        self._vasm_source = PiPWarningSource()
      def on_error(error):
        self._vasm_failed('PiPWarningSource.sample', error, now)
      if now - self._vasm_read >= 1.:  # re-read the saved preferences at most once a second
        from openpilot.starpilot.spot_monitor.preferences import read_preferences
        self._vasm_saved = read_preferences(self.params)
        self._vasm_read = now
      saved = self._vasm_saved
      if saved is None or not (saved.readable and saved.valid and saved.preferences.enabled):
        self._gate('prefs_disabled')
        return self._vasm_source.sample(enabled=False, settings_fingerprint='', now_mono_ns=0, now_boot_ns=0,
                                        on_error=on_error)
      from openpilot.starpilot.speed_limits.vision.observation import clock_pair_ns
      pair = clock_pair_ns()
      if pair is None:
        self._gate('no_clock_pair')
        return self._vasm_source.sample(enabled=False, settings_fingerprint='', now_mono_ns=0, now_boot_ns=0,
                                        on_error=on_error)
      self._gate('sampled')
      return self._vasm_source.sample(enabled=True, settings_fingerprint=saved.fingerprint,
                                      now_mono_ns=pair[0], now_boot_ns=pair[1], on_error=on_error)
    except Exception as error:
      self._vasm_failed('vasm', error, now)
      return False, False  # an optional glow must never break the feed

  def metric(self, now: float) -> bool:
    if now - self._metric[0] >= 5.:
      self._metric = (now, self.params.get_bool('IsMetric'))
    return self._metric[1]

  def media(self, now: float) -> dict | None:
    """The soloist's now-playing snapshot, read once every MEDIA_EVERY s; None without a song or on any error."""
    if now - self._media[0] >= MEDIA_EVERY:
      song = None
      try:
        from openpilot.starpilot.soloist import now_playing
        if self._layout is None:
          from openpilot.starpilot.soloist.paths import Layout
          self._layout = Layout.default()
        song = now_playing.read_any_device(self._layout.status)  # Spotify on the phone shows too
      except Exception:
        song = None  # no music card rather than no map
      self._media = (now, song)
    return self._media[1]

  def __call__(self) -> dict:
    from openpilot.starpilot.aol.runtime import current_axis
    from openpilot.starpilot.gps.source import bearing, select_location
    from openpilot.starpilot.navigation.wire import navigation_state
    sm = self.sm
    sm.update(0)
    now_ns = time.monotonic_ns()
    selfdrive, control = sm['selfdriveState'], sm['carControl']
    axis = current_axis(sm, now_ns=now_ns) if sm.seen['aolAxisState'] else None
    mode = mode_of(bool(sm.seen['selfdriveState'] and selfdrive.enabled), bool(selfdrive.experimentalMode),
                   bool(sm.seen['carControl'] and control.latActive),
                   bool(axis.nativeAcknowledged and axis.desiredLongitudinal) if axis is not None else None)
    fresh = sm.seen['carState'] and 0 <= now_ns - sm.logMonoTime['carState'] <= CAR_STATE_FRESH_NS
    value = {'mode': mode, 'metric': self.metric(time.monotonic()), 'nav': None, 'route': None, 'fix': None,
             'speed': float(sm['carState'].vEgo) if sm.seen['carState'] else 0., 'yaw_rate': 0.,
             'still_speed': float(sm['carState'].vEgo) if fresh else None,
             'media': self.media(time.monotonic()),
             'brake': brake_of(sm['carState'] if sm.seen['carState'] else None,
                               control if sm.seen['carControl'] else None)}
    car_seen = sm['carState'] if sm.seen['carState'] else None
    value['blind'] = blind_of(car_seen, self.vasm(bool(fresh), car_seen, time.monotonic()))
    value['turn'] = blinkers_of(car_seen if fresh else None)  # same freshness as still_speed
    motion = sm['deviceMotion'].angularVelocityDevice
    if sm.seen['deviceMotion'] and motion.valid and abs(motion.z) < 1.:
      value['yaw_rate'] = math.degrees(motion.z)  # device z points down: + is a right turn, as compass heading runs
    location = select_location(sm, now_ns)
    if location is not None:
      stamp, gps = location
      heading = self._heading(bearing(gps), value['speed'], value['yaw_rate'], now_ns)
      if heading is not None:
        value['fix'] = (stamp, float(gps.latitude), float(gps.longitude), heading)
    value['limit'] = posted_limit(sm['slcState']) if sm.seen['slcState'] else None
    value['sl'] = limit_detail(sm['slcState']) if sm.seen['slcState'] else None
    stamp = sm.logMonoTime['starpilotNavigation']
    state = navigation_state(sm['starpilotNavigation']) if sm.seen['starpilotNavigation'] else None
    if state is None or not 0 < stamp <= now_ns <= stamp + NAV_HOLD_NS:
      self._guidance.clear()
      return value
    step, route = None, None
    if state.status == 'guiding':
      step = {**instruction(state.instruction),
              'then': instruction(state.nextManeuver) if state.nextManeuver.maneuverType else None,
              'remaining': round(float(state.instruction.remainingDistanceMeters)),
              'duration': round(float(state.instruction.remainingDurationSeconds)),
              'limit': round(float(state.speedLimit), 2) if state.speedLimit > 0 else None}
      points = [(round(point.latitude, 6), round(point.longitude, 6)) for point in state.route]
      if points:
        route = route_of(f'{state.sessionId}:{state.revision}', points, list(state.routeCongestion))
    # A GPS gap keeps the last step (counted down at the car's speed) and its route; see guidance_hold.
    value['nav'], held = self._guidance(str(state.status), (state.sessionId, state.revision), step, now_ns,
                                         value['speed'], stamp)
    if held:
      value['nav'] = {**(value['nav'] or {}), 'held': 1}  # a held step is always a dict
      route = self._route
    self._route = route if value['nav'] is not None else None
    value['route'] = self._route
    return value


def route_of(key: str, points: list, congestion: list[int] | None) -> tuple[str, list, list[int] | None]:
  """(key, points, congestion) for the 'r' datagrams. Congestion that does not match the points is dropped; when
  there is some, its hash goes in the key, so a change in traffic alone sends the route again under a new id."""
  if not congestion or len(congestion) != len(points):
    return key, points, None
  congestion = [level if 0 <= level <= 4 else 0 for level in congestion]
  return f'{key}:{zlib.crc32(bytes(congestion)) & 0xffffffff:08x}', points, congestion


def posted_limit(slc) -> float | None:
  """The speed limit openpilot is going by (m/s), for the cluster's sign when there is no route: the one it accepted,
  else the one it sees now."""
  if slc.hasAccepted and slc.acceptedSpeedLimit > 0:
    return round(float(slc.acceptedSpeedLimit), 2)
  if slc.observationKind == 'valid' and slc.speedLimit > 0:
    return round(float(slc.speedLimit), 2)
  return None


def limit_detail(slc) -> dict | None:
  """Where the sign's limit came from and the new one waiting for the driver, as the comma's own screen shows them
  (unified_speed_presentation): a pending limit with no presentation yet cannot be accepted, so it is not shown."""
  if slc.hasAccepted and slc.acceptedSpeedLimit > 0:
    src = slc.acceptedSource
  elif slc.observationKind == 'valid' and slc.speedLimit > 0:
    src = slc.source
  else:
    src = ''
  pend = None
  if slc.hasPending and slc.pendingSpeedLimit > 0 and slc.presentationId != 0:
    pend = round(float(slc.pendingSpeedLimit), 2)
  if not src and pend is None:
    return None
  psrc = slc.pendingSource if pend is not None and slc.pendingSource not in ('', 'none') else ''
  return {'src': src if src != 'none' else '', 'pend': pend, 'psrc': psrc,
          'auto': int(pend is not None and bool(slc.automaticAdoptionPending))}


# PTM's Navigation.Lane carries Mapbox's text arrows (directions List(Text), activeDirection Text); the channel-13 wire
# format is one bit per arrow (the fork's UInt16 form). Merge arrows (256/512) cannot be derived from text, so none are sent.
LANE_BITS = {'straight': 1, 'slight right': 2, 'right': 4, 'sharp right': 8, 'uturn': 16, 'sharp left': 32,
             'left': 64, 'slight left': 128}


def lane_bits(arrows) -> int:
  """Wire bits for a lane's arrows: text names (PTM schema) or an int already in wire form. 'none' draws as straight."""
  if isinstance(arrows, int):
    return arrows
  if isinstance(arrows, str):
    arrows = [arrows]
  bits = 0
  for name in list(arrows or ())[:9]:
    name = str(name).strip().lower().replace('_', ' ')
    bits |= LANE_BITS.get('straight' if name == 'none' else name, 0)
  return bits


def lane_row(lane) -> list:
  active = bool(lane.active)
  return [lane_bits(lane.directions), int(active), lane_bits(lane.activeDirection) if active else 0]


def instruction(step) -> dict:
  value = {'type': step.maneuverType, 'modifier': step.maneuverModifier, 'distance': round(float(step.distanceMeters), 1),
           'exit': int(step.exitNumber), 'degrees': int(step.exitDegrees), 'left': bool(step.drivingLeft),
           'text': step.text, 'road': step.roadName, 'ref': step.roadRef}
  # lane guidance, display only; left out when navigationd gives none (or is older), so the datagram stays as it was
  lanes = [lane_row(lane) for lane in getattr(step, 'lanes', ())]
  if lanes:
    value['lanes'] = lanes
  if getattr(step, 'toward', ''):
    value['toward'] = step.toward
  return value


class HeadUnitFeed:
  def __init__(self, read: Callable[[], dict] | None = None, sock: socket.socket | None = None,
               broadcasts: Callable[[], list[str]] = broadcast_addresses, tiles: Callable[[str], bytes | None] | None = None,
               around: Callable[[float, float], list[str]] = tiles_around, clock: Callable[[], float] = time.monotonic,
               clock_ns: Callable[[], int] = time.monotonic_ns, log: Callable[..., None] = lambda *_, **__: None,
               cover: Callable[[str], bytes | None] | None = None, traffic=None):
    self.traffic = traffic  # TrafficTiles, made on the first tq hello when not given
    self.tq = False        # the head unit draws traffic tiles
    self._road_sent = 0
    self.sending_q: list[bytes] = []
    self.traffic_sent: dict[str, int] = {}  # tile -> generation the head unit has been sent
    self._read, self.broadcasts, self._tiles, self.around = read, broadcasts, tiles, around
    self._cover = cover or fetch_cover
    self.clock, self.clock_ns, self.log = clock, clock_ns, log
    if sock is None:
      sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
      sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
      sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
      sock.bind(('0.0.0.0', PORT))
    sock.setblocking(False)
    self.sock = sock
    self.peer: tuple[str, int] | None = None
    self.peer_seen = -math.inf
    self.have: set[str] | None = None  # None: this head unit takes no road tiles
    self.tile_version = 1  # newest road tile format the head unit reads
    self.last_beacon = self.last_state = self.last_route = -math.inf
    self._blind_logged = None  # (left, right, pose sent) as last logged
    self.sent_state: dict | None = None
    self.sent_route: str | None = None
    self.sending: list[bytes] = []  # datagrams of the tile on its way
    self.tile_sent: dict[str, float] = {}
    self.last_tile_scan = -math.inf
    self.cover_url = ''                          # the cover asked for last
    self.cover: tuple[int, bytes] | None = None  # (art id, JPEG), set by the download thread
    self.sent_cover: int | None = None
    self.last_cover = -math.inf
    self._cover_thread: threading.Thread | None = None
    self._stop_hold = StopHold()
    self._aa_lock = threading.Lock()
    self._aa_connected = False
    self._aa_tunnel = False
    self._aa_peer_seen = -math.inf
    self._aa_peer_was_active = False
    self._aa_in: deque[bytes] = deque(maxlen=64)
    self._aa_beacon: bytes | None = None
    self._aa_state: bytes | None = None
    self._aa_pose: bytes | None = None
    self._aa_ctrl: deque[bytes] = deque(maxlen=64)
    self._aa_bulk: deque[bytes] = deque(maxlen=256)
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None

  def start(self) -> HeadUnitFeed:
    self._thread = threading.Thread(target=self._run, name='aa-hu-feed', daemon=True)
    self._thread.start()
    return self

  def close(self) -> None:
    self._stop.set()
    if self._thread is not None:
      self._thread.join(timeout=2)
    self.sock.close()
    if self.traffic is not None:
      self.traffic.close()
    closer = getattr(self._read, 'close', None)
    if callable(closer):
      try:
        closer()
      except Exception:
        pass

  def _clear_aa_queues_locked(self) -> None:
    self._aa_beacon = None
    self._aa_state = None
    self._aa_pose = None
    self._aa_ctrl.clear()
    self._aa_bulk.clear()

  def attach_aa(self) -> None:
    with self._aa_lock:
      self._aa_connected = True
      self._aa_tunnel = False
      self._aa_peer_seen = -math.inf
      self._aa_peer_was_active = False
      self._aa_in.clear()
      self._clear_aa_queues_locked()

  def detach_aa(self) -> None:
    with self._aa_lock:
      self._aa_connected = False
      self._aa_tunnel = False
      self._aa_peer_seen = -math.inf
      self._aa_peer_was_active = False
      self._aa_in.clear()
      self._clear_aa_queues_locked()

  def receive_aa(self, data: bytes) -> None:
    with self._aa_lock:
      if self._aa_connected:
        self._aa_in.append(data)

  def drain_aa(self, limit: int = 8, bulk_limit: int = 2) -> list[bytes]:
    with self._aa_lock:
      items: list[bytes] = []
      for slot in ('_aa_beacon', '_aa_state', '_aa_pose'):
        if len(items) >= limit:
          break
        val = getattr(self, slot)
        if val is not None:
          items.append(val)
          setattr(self, slot, None)
      while self._aa_ctrl and len(items) < limit:
        items.append(self._aa_ctrl.popleft())
      bulk_cap = min(limit, len(items) + max(0, bulk_limit))
      while self._aa_bulk and len(items) < bulk_cap:
        items.append(self._aa_bulk.popleft())
      return items

  def aa_active(self, now: float | None = None) -> bool:
    now = self.clock() if now is None else now
    with self._aa_lock:
      return self._aa_connected and self._aa_tunnel and now - self._aa_peer_seen <= PEER_TIMEOUT

  def _aa_bulk_full(self, now: float) -> bool:
    with self._aa_lock:
      return self._aa_connected and self._aa_tunnel and now - self._aa_peer_seen <= PEER_TIMEOUT and len(self._aa_bulk) >= 16

  def _run(self) -> None:
    while not self._stop.is_set():
      try:
        idle = self.tick()
      except Exception as error:  # never take Android Auto down with it
        self.log('hu_feed_error', error=f'{type(error).__name__}: {error}')
        idle = True
      self._stop.wait(BEACON_EVERY / 4 if idle else 1 / POSE_HZ)

  def _queue_aa(self, data: bytes, kind: str = 'm') -> None:
    with self._aa_lock:
      if not (self._aa_connected and self._aa_tunnel):
        return
      if kind == 'b':
        self._aa_beacon = data
      elif kind == 's':
        self._aa_state = data
      elif kind == 'p':
        self._aa_pose = data
      elif kind in ('r', 'a'):
        self._aa_ctrl.append(data)
      else:
        self._aa_bulk.append(data)

  def _send_raw(self, data: bytes, to: tuple[str, int] | None = None, kind: str = 'm') -> None:
    if to is not None:
      try:
        self.sock.sendto(data, to)
      except OSError:
        pass
      return
    if self.aa_active(self.clock()):
      self._queue_aa(data, kind)
      return
    if self.peer is not None:
      try:
        self.sock.sendto(data, self.peer)
      except OSError:
        pass

  def _send(self, kind: str, body: dict, to: tuple[str, int] | None = None) -> None:
    data = json.dumps({'v': VERSION, 't': kind, **body}, separators=(',', ':')).encode()
    self._send_raw(data, to, kind)

  def _reset_peer_state(self) -> None:
    self.sent_state, self.sent_route, self.last_route = None, None, -math.inf
    self.sending, self.tile_sent = [], {}
    self.sending_q, self.traffic_sent = [], {}
    self.sent_cover, self.last_cover = None, -math.inf

  def _apply_hello(self, message: dict) -> None:
    have = message.get('have')
    self.have = {key for key in have[:64] if isinstance(key, str)} if isinstance(have, list) else None
    self.tq = message.get('tq') == 1 and not isinstance(message.get('tq'), bool)
    rt = message.get('rt')
    self.tile_version = rt if isinstance(rt, int) and not isinstance(rt, bool) and rt >= 1 else 1

  def _receive_aa_queue(self, now: float) -> None:
    with self._aa_lock:
      incoming = list(self._aa_in)
      self._aa_in.clear()
    for raw in incoming:
      try:
        message = json.loads(raw)
      except ValueError:
        continue
      if not (isinstance(message, dict) and message.get('v') == VERSION):
        continue
      kind = message.get('t')
      if kind == 'ready':
        with self._aa_lock:
          first = not self._aa_tunnel
          self._aa_tunnel = True
        if first:
          self.log('hu_feed_aa_tunnel_ready')
          self.last_beacon = -math.inf
      elif kind == 'h':
        with self._aa_lock:
          was_active = self._aa_connected and self._aa_tunnel and now - self._aa_peer_seen <= PEER_TIMEOUT
          self._aa_tunnel = True
          self._aa_peer_seen = now
        if not was_active:
          self.log('hu_feed_aa_peer')
          self._reset_peer_state()
          self._aa_peer_was_active = True
        self._apply_hello(message)

  def receive(self, now: float) -> None:
    self._receive_aa_queue(now)
    aa_up = self.aa_active(now)
    while True:
      try:
        data, address = self.sock.recvfrom(4096)
      except (BlockingIOError, InterruptedError):
        return
      except OSError:
        return
      if aa_up:
        continue
      try:
        message = json.loads(data)
      except ValueError:
        continue
      if not (isinstance(message, dict) and message.get('v') == VERSION and message.get('t') == 'h' and private(address[0])):
        continue
      if self.peer != address:
        self.log('hu_feed_peer', port=address[1])
        self.peer = address
        self._reset_peer_state()
      self.peer_seen = now
      self._apply_hello(message)

  def tick(self) -> bool:
    """One pass; True when there is no head unit to feed."""
    now = self.clock()
    self.receive(now)
    with self._aa_lock:
      aa_connected = self._aa_connected
      aa_tunnel = self._aa_tunnel
      aa_active = aa_connected and aa_tunnel and now - self._aa_peer_seen <= PEER_TIMEOUT
    if self._aa_peer_was_active and not aa_active:
      self._aa_peer_was_active = False
      self.log('hu_feed_aa_peer_lost')
    if now - self.last_beacon >= BEACON_EVERY:
      self.last_beacon = now
      if aa_connected and aa_tunnel:
        self._queue_aa(json.dumps({'v': VERSION, 't': 'b', 'port': PORT}, separators=(',', ':')).encode(), 'b')
      if not aa_active:
        for address in self.broadcasts():
          self._send('b', {'port': PORT}, (address, PORT))
    if self.peer is not None and now - self.peer_seen > PEER_TIMEOUT:
      self.log('hu_feed_peer_lost')
      self.peer = None
    if not aa_active and self.peer is None:
      if self.traffic is not None:
        self.traffic.idle()
      return True
    if not self.tq and self.traffic is not None:
      self.traffic.idle()
    if self._read is None:
      self._read = CerealReader()
      self._read._vasm_log = self.log  # the V-ASM gate and swallowed-exception lines
    value = self._read()
    song = value.get('media')
    media = media_of(song)
    state = {'mode': value['mode'], 'metric': value['metric'], 'nav': value['nav'], 'limit': value.get('limit'),
             'media': media}
    if value.get('sl') is not None:
      state['sl'] = value['sl']
    # pos moves every tick, so it rides along with the state but does not count as a change
    if state != self.sent_state or now - self.last_state >= STATE_EVERY:
      self._send('s', {**state, 'pos': elapsed_of(song, time.time() * 1000) if media is not None else None})  # noqa: TID251 epoch-ms anchors
      self.sent_state, self.last_state = state, now
    if media is not None and media['art']:
      assert song is not None  # media_of() gives None for anything but a song dict
      self.send_cover(song['artwork'], media['art'], now)
    route = value.get('route')
    if route is None:
      self.sent_route = None  # the head unit drops the route with the nav, so it goes again the moment nav is back
    elif (route[0] != self.sent_route or now - self.last_route >= ROUTE_EVERY):
      key, points = route[:2]
      congestion = route[2] if len(route) > 2 else None
      route_id = zlib.crc32(key.encode()) & 0xffffffff
      starts = range(0, len(points), ROUTE_CHUNK)
      for i, start in enumerate(starts):
        body = {'id': route_id, 'i': i, 'n': len(starts), 'pts': points[start:start + ROUTE_CHUNK]}
        if congestion is not None:
          body['c'] = congestion[start:start + ROUTE_CHUNK]
        self._send('r', body)
      self.sent_route, self.last_route = key, now
    now_ns = self.clock_ns()
    pose = carry(value['fix'], value['speed'], value['yaw_rate'], now_ns) if value['fix'] else None
    pose = self._stop_hold(pose, value.get('still_speed'), now_ns)
    shown = value.get('blind') or (False, False)
    blind_key = (bool(shown[0]), bool(shown[1]), pose is not None)
    if blind_key != self._blind_logged:  # evidence for "V-ASM warned on the comma, the dash never glowed" (2026-11-14)
      self._blind_logged = blind_key
      self.log('hu_feed_blind', left=blind_key[0], right=blind_key[1], pose_sent=blind_key[2])
    if pose is not None:
      if value.get('brake'):
        pose['b'] = 1
      blind = value.get('blind') or (False, False)
      if blind[0]:
        pose['bl'] = 1
      if blind[1]:
        pose['br'] = 1
      turn = value.get('turn') or (False, False)
      if turn[0]:
        pose['tl'] = 1
      if turn[1]:
        pose['tr'] = 1
      self._send('p', pose)
      self._road_sent = 0
      if self.have is not None:
        self.send_tiles(pose['lat'], pose['lon'], now)
      if self.tq:
        self.send_traffic(pose['lat'], pose['lon'])
    return False

  @staticmethod
  def chunk_tile(kind: str, key: str, raw: bytes) -> list[bytes]:
    """The datagrams of one tile: TILE_CHUNK-byte pieces, base64'd (the m road tile and the q traffic tile)."""
    parts = [base64.b64encode(raw[i:i + TILE_CHUNK]).decode() for i in range(0, len(raw), TILE_CHUNK)]
    return [json.dumps({'v': VERSION, 't': kind, 'k': key, 'i': i, 'n': len(parts), 'b': part},
                       separators=(',', ':')).encode() for i, part in enumerate(parts)]

  def send_traffic(self, lat: float, lon: float) -> None:
    """Asks the traffic fetcher for the tiles around the car and sends the ones the head unit lacks or that changed,
    one tile at a time, after the road tile chunks of this tick so traffic never takes the road tiles' share."""
    if self.traffic is None:
      from openpilot.starpilot.navigation.traffic_tiles import TrafficTiles
      self.traffic = TrafficTiles(log=self.log)
    keys = self.around(lat, lon)
    self.traffic.want(keys)
    if self._aa_bulk_full(self.clock()):
      return
    if not self.sending_q:
      for key, generation, payload in self.traffic.current(keys):
        if self.traffic_sent.get(key) != generation:
          self.sending_q = self.chunk_tile('q', key, payload)
          self.traffic_sent[key] = generation
          break
    budget = 0 if self.sending else TILE_CHUNKS_PER_TICK - self._road_sent
    for data in self.sending_q[:budget]:
      self._send_raw(data, kind='q')
    del self.sending_q[:budget]

  def send_tiles(self, lat: float, lon: float, now: float) -> None:
    assert self.have is not None  # its one caller checks
    if self._aa_bulk_full(now):
      return
    if not self.sending and now - self.last_tile_scan >= TILE_SCAN_EVERY:
      self.last_tile_scan = now
      if self._tiles is None:
        self._tiles = tile_reader()
      for key in self.around(lat, lon):
        # A lost datagram leaves the tile out of the next hellos, and it goes again after TILE_RETRY.
        if key in self.have or now - self.tile_sent.get(key, -math.inf) < TILE_RETRY:
          continue
        raw = self._tiles(key)
        if raw:
          try:
            raw = tile_for(raw, self.tile_version)
          except ValueError:
            self.tile_sent[key] = now  # a broken file: try again after TILE_RETRY, maybe re-downloaded by then
            continue
          self.sending = self.chunk_tile('m', key, raw)
          self.tile_sent[key] = now
          break
    for data in self.sending[:TILE_CHUNKS_PER_TICK]:
      self._send_raw(data, kind='m')
    self._road_sent = len(self.sending[:TILE_CHUNKS_PER_TICK])
    del self.sending[:TILE_CHUNKS_PER_TICK]

  def send_cover(self, url: str, art: int, now: float) -> None:
    """Downloads the cover once per URL, off this thread (up to COVER_TIMEOUT s), then sends it when it is ready
    and again every COVER_EVERY s."""
    if url != self.cover_url:
      self.cover_url = url
      self._cover_thread = threading.Thread(target=self._fetch_cover, args=(url, art), name='aa-hu-cover', daemon=True)
      self._cover_thread.start()
    cover = self.cover
    if cover is None or cover[0] != art or (cover[0] == self.sent_cover and now - self.last_cover < COVER_EVERY):
      return
    raw = cover[1]
    parts = [base64.b64encode(raw[i:i + TILE_CHUNK]).decode() for i in range(0, len(raw), TILE_CHUNK)]
    for i, part in enumerate(parts):
      self._send('a', {'id': art, 'i': i, 'n': len(parts), 'b': part})
    self.sent_cover, self.last_cover = art, now

  def _fetch_cover(self, url: str, art: int) -> None:
    try:
      raw = self._cover(url)
    except Exception as error:
      self.log('hu_feed_cover_error', error=f'{type(error).__name__}: {error}')
      return
    if raw and url == self.cover_url:  # still the song on
      self.cover = (art, raw)
