"""Match Dashboard Speed: the upstream planner holds the set speed as the dashboard shows it, not as vEgo measures it.

Route 0000001f (2026-12-21, CR-V 5G): above 34 mph the dashboard speed (vEgoCluster) matched GPS within 0.01 % while vEgo
(wheel speeds) read 3.0 % low, so with the set speed at 72 mph the car held vEgo 72 and the dashboard showed ~74. The
tracker learns ratio = dashboard / vEgo from steady driving and the planner scales its target speed by 1 / ratio, so the
dashboard settles on the set speed. Without a usable dashboard speed the ratio stays 1.0 (the old behavior).

The ratio is saved per car (routes 22 and 23 ended at 1.0299 and 1.0301), so the next drive starts with it.
"""
import math
import time

from openpilot.starpilot.saved_source import read_saved

KEY = 'MatchDashSpeed'
RATIO_KEY = 'DashSpeedRatio'  # "<car fingerprint>:<ratio>"
SAVE_PERIOD = 60.0     # s
SAVE_CHANGE = 0.0005
MIN_SPEED = 15.0       # m/s; the dashboard speed is whole mph/kph, so learn only where one step is under ~3 %
MAX_ACCEL = 0.3        # m/s^2; the cluster lags vEgo, so learn only in steady driving
RATIO_MIN, RATIO_MAX = 0.93, 1.07  # a dashboard further off than this is not trusted (stays at the last good ratio)
TAU = 30.0             # s, once warmed: a slow average that rides through the cluster's whole-unit steps
WARM_SAMPLES = 200     # until then a plain running mean, so the first highway minute already converges


def read_enabled(params) -> bool:
  """Default on: an absent key is on; a saved "0" or Safe Mode turns it off."""
  try:
    saved = read_saved(params, KEY, 8)
    return (saved in ((b'1', True), (None, True))) and read_saved(params, 'SafeMode', 8) in ((None, True), (b'0', True))
  except (OSError, RuntimeError, TypeError, ValueError):
    return False


class DashSpeedRatio:
  def __init__(self, dt: float = 0.05):
    self.dt = dt
    self.enabled = False
    self.ratio = 1.0
    self.samples = 0
    self.fingerprint = ''
    self.saved = None
    self.saved_at = -math.inf

  def refresh(self, params) -> None:
    self.enabled = read_enabled(params)

  def restore(self, params, fingerprint: str) -> None:
    """Start from the ratio this car ended on; anything else starts at 1.0 as before."""
    self.fingerprint = str(fingerprint)
    try:
      raw, readable = read_saved(params, RATIO_KEY, 128)
      car, _, value = raw.decode().rpartition(':') if readable and raw else ('', '', '')
      ratio = float(value) if car and car == self.fingerprint else math.nan
    except (OSError, RuntimeError, TypeError, ValueError):
      return
    if RATIO_MIN <= ratio <= RATIO_MAX:
      self.ratio, self.saved, self.samples = ratio, ratio, WARM_SAMPLES  # a warm average that keeps adjusting

  def persist(self, params, now: float | None = None) -> None:
    """Save a warmed ratio that moved, at most once a minute, without blocking the planner."""
    now = time.monotonic() if now is None else now
    if (not self.enabled or not self.fingerprint or self.samples <= WARM_SAMPLES or now - self.saved_at < SAVE_PERIOD or
        self.saved is not None and abs(self.ratio - self.saved) < SAVE_CHANGE):
      return
    self.saved_at = now
    try:
      params.put(RATIO_KEY, f'{self.fingerprint}:{self.ratio:.5f}')
    except Exception:  # never stop the planner over a saved value (also a params library without the key)
      return
    self.saved = self.ratio

  def update(self, v_ego: float, v_cluster: float, a_ego: float) -> float:
    """Feed one planner tick; returns the ratio to use (1.0 when off)."""
    if not self.enabled:
      return 1.0
    if (all(map(math.isfinite, (v_ego, v_cluster, a_ego))) and v_ego >= MIN_SPEED and abs(a_ego) <= MAX_ACCEL and
        RATIO_MIN <= v_cluster / v_ego <= RATIO_MAX):
      self.samples += 1
      alpha = max(1.0 / self.samples, self.dt / TAU) if self.samples > WARM_SAMPLES else 1.0 / self.samples
      self.ratio += alpha * (v_cluster / v_ego - self.ratio)
    return self.ratio

  def to_planner(self, v_target: float) -> float:
    """A dashboard-terms target speed in vEgo terms."""
    if not self.enabled or not math.isfinite(v_target):
      return v_target
    return v_target / self.ratio
