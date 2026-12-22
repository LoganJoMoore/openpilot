"""Match Dashboard Speed: the upstream planner holds the set speed as the dashboard shows it, not as vEgo measures it.

Route 0000001f (2026-12-21, CR-V 5G): above 34 mph the dashboard speed (vEgoCluster) matched GPS within 0.01 % while vEgo
(wheel speeds) read 3.0 % low, so with the set speed at 72 mph the car held vEgo 72 and the dashboard showed ~74. The
tracker learns ratio = dashboard / vEgo from steady driving and the planner scales its target speed by 1 / ratio, so the
dashboard settles on the set speed. Without a usable dashboard speed the ratio stays 1.0 (the old behavior).
"""
import math

from openpilot.starpilot.saved_source import read_saved

KEY = 'MatchDashSpeed'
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

  def refresh(self, params) -> None:
    self.enabled = read_enabled(params)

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
