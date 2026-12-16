"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.starpilot.lateral.blendful import Blendful, custom_model_driving
from openpilot.selfdrive.modeld.constants import ModelConstants

X = np.array(ModelConstants.X_IDXS)
BUILD, RELEASE = 0.5, 2.0


def frame(center=0.0, plan=0.0, k=0.0, probs=(0.9, 0.9), stds=(0.1, 0.1), width=3.5):
  road = k * X ** 2 / 2
  lines = np.zeros((1, 4, 33, 2))
  lane_stds = np.ones((1, 4, 33, 2))
  for i, off in enumerate((-1.5 * width, -width / 2, width / 2, 1.5 * width)):
    lines[0, i, :, 0] = road + center + off
  lane_stds[0, 1, :, 0], lane_stds[0, 2, :, 0] = stds
  lane_probs = np.zeros((1, 8))
  lane_probs[0, 3], lane_probs[0, 5] = probs
  path = np.zeros((1, 33, 3))
  path[0, :, 0] = X
  path[0, :, 1] = road + plan * np.clip(X / 10, 0, 1)
  return {'lane_lines': lines, 'lane_lines_stds': lane_stds, 'lane_lines_prob': lane_probs, 'plan': path}


def drive(bf, seconds, v=20.0, k=0.0, **kw):
  out = [bf.update(frame(k=k, **kw), v, True, k) for _ in range(int(seconds / DT_MDL))]
  return np.array(out) * v ** 2  # m/s^2


class TestBlendful(OpenpilotTestCase):
  def setup_method(self):
    self.bf = Blendful()

  def test_centered_adds_nothing(self):
    push = drive(self.bf, 5.0)
    assert self.bf.trust > 0.9
    assert np.abs(push).max() < 1e-3

  def test_pulls_toward_lane_center(self):
    push = drive(self.bf, 5.0, center=0.5)
    assert push[-1] > 0.02  # + y side, where the lane center is
    assert self.bf.trust > 0.9
    assert np.all(np.diff(push) <= BUILD * DT_MDL + 1e-9)

  def test_flipping_sides_builds_slowly(self):
    k = 0.002  # 0.8 m/s^2 at 20 m/s
    drive(self.bf, 5.0, k=k, center=0.5)
    push = drive(self.bf, 5.0, k=k, center=-0.5)
    rate = np.diff(push) / DT_MDL
    assert push[-1] < 0
    assert np.all(rate >= -RELEASE - 1e-6)
    assert np.all(rate[push[:-1] <= 0] >= -BUILD - 1e-6)  # once past zero it builds
    crossing = push[1:][(push[:-1] > 0) & (push[1:] <= 0)]
    assert len(crossing) and np.all(crossing >= -BUILD * DT_MDL - 1e-9)

  def test_weak_lines_drive_laneless(self):
    clear = drive(Blendful(), 5.0, center=0.5)[-1]
    faint = Blendful()
    push = drive(faint, 5.0, center=0.5, probs=(0.1, 0.1))
    assert faint.trust < 0.25 and abs(push[-1]) < 0.25 * clear  # faint lines = trust and push scale down
    blurry = Blendful()
    push = drive(blurry, 5.0, center=0.5, stds=(0.8, 0.8))
    assert blurry.trust == 0.0 and np.abs(push).max() < 1e-6  # lines too uncertain = laneless

  def test_lone_line_holds_through_a_blink_in_a_curve(self):
    k, v = 1 / 20, 6.0
    drive(self.bf, 6.0, v=v, k=k, plan=0.4, probs=(0.9, 0.05))
    before = self.bf.trust
    drive(self.bf, 0.25, v=v, k=k, plan=0.4, probs=(0.1, 0.05), stds=(1.0, 0.1))
    bottom = self.bf.trust
    drive(self.bf, 2.0, v=v, k=k, plan=0.4, probs=(0.9, 0.05))
    assert before > 0.5
    assert bottom > 0.5 * before  # keeps latched through flicker
    assert self.bf.trust > 0.85 * before

  def test_yields_when_the_model_goes_around(self):
    drive(self.bf, 6.0)
    push = drive(self.bf, 3.0, plan=0.8)
    assert self.bf.going_around
    assert self.bf.trust < 0.05
    assert abs(push[-1]) < 0.01

  def test_fit_does_not_grow_while_trust_falls(self):
    drive(self.bf, 5.0, center=0.3)
    for i in range(40):
      dk, trust = self.bf.dk, self.bf.trust
      p = 0.9 - 0.02 * i
      self.bf.update(frame(center=0.3, plan=-0.02 * i, probs=(p, p)), 20.0, True, 0.0)
      if self.bf.trust < trust:
        assert abs(self.bf.dk) <= abs(dk) + 1e-12

  def test_toggle_off_returns_zero_and_resets(self):
    drive(self.bf, 5.0, center=0.5)
    assert self.bf.curvature != 0.0
    assert self.bf.update(frame(center=0.5), 20.0, True, 0.0, enabled=False) == 0.0
    assert self.bf.curvature == 0.0 and self.bf.trust == 0.0

  def test_fades_below_min_speed(self):
    drive(self.bf, 5.0, v=10.0, center=0.5)
    start = self.bf.curvature
    out = np.array([self.bf.update(frame(center=0.5), 4.0, True, 0.0) for _ in range(100)])
    assert self.bf.trust == 0.0
    assert abs(out[0]) < abs(start)
    assert abs(out[-1]) < 1e-6


class TestBlendfulExclusion(OpenpilotTestCase):
  """Lane Centering yields only while modeld's starpilotBlendfulState says Blendful is really running."""

  NOW = 10_000_000_000

  def make_sm(self, enabled=None, age_ns=10_000_000, valid=True):
    from types import SimpleNamespace
    if enabled is None:
      return {"valid": {}, "logMonoTime": {}, "state": {}}
    return {"valid": {"starpilotBlendfulState": valid}, "logMonoTime": {"starpilotBlendfulState": self.NOW - age_ns},
            "state": {"starpilotBlendfulState": SimpleNamespace(enabled=enabled)}}

  def running(self, **kwargs):
    from openpilot.starpilot.lateral.lane_runtime import blendful_running

    class SM(dict):
      pass
    parts = self.make_sm(**kwargs)
    sm = SM(parts["state"])
    sm.valid, sm.logMonoTime = parts["valid"], parts["logMonoTime"]
    return blendful_running(sm, self.NOW)

  def test_enabled_message_means_running(self):
    assert self.running(enabled=True)

  def test_disabled_message_means_not_running(self):
    assert not self.running(enabled=False)

  def test_missing_stale_future_invalid_message_means_not_running(self):
    assert not self.running()
    assert not self.running(enabled=True, age_ns=2_000_000_000)
    assert not self.running(enabled=True, age_ns=-1_000_000)
    assert not self.running(enabled=True, valid=False)

  def sample(self, blendful_param, **kwargs):
    import tempfile
    from types import SimpleNamespace
    from openpilot.common.params import Params
    from openpilot.starpilot.lateral.lane_runtime import LaneCenteringHost
    from openpilot.starpilot.lateral.lane_centering import LaneCenteringSettings

    parts = self.make_sm(**kwargs)

    class SM(dict):
      def all_checks(self, names=None):
        return True
      all_alive = all_valid = all_freq_ok = all_checks

    sm = SM(parts["state"])
    sm["carState"] = SimpleNamespace(canValid=True, canTimeout=False)
    sm.valid = parts["valid"]
    sm.logMonoTime = dict(parts["logMonoTime"])
    for name in ("carState", "selfdriveState", "modelV2", "vehicleParameters"):
      sm.logMonoTime[name] = self.NOW - 1_000_000
    with tempfile.TemporaryDirectory() as directory:
      params = Params(directory)
      params.put_bool("Blendful", blendful_param, block=True)
      host = LaneCenteringHost(params, settings_reader=lambda: LaneCenteringSettings(True))
      request = host.sample(sm, now_ns=self.NOW, lateral_active=True, longitudinal_active=False)
      return request, host.last_refusal

  def test_lane_centering_host_yields_while_blendful_running(self):
    request, refusal = self.sample(True, enabled=True)
    self.assertIsNone(request)
    self.assertEqual(refusal, "blendful_active")

  def test_blendful_param_on_but_not_running_does_not_block(self):
    request, refusal = self.sample(True, enabled=False)
    self.assertIsNotNone(request, refusal)

  def test_missing_message_does_not_block(self):
    request, refusal = self.sample(True)
    self.assertIsNotNone(request, refusal)

  def test_both_params_on_runs_lane_centering(self):
    # modeld publishes enabled=False when LaneCentering is on, whatever the Blendful param says
    request, refusal = self.sample(True, enabled=False)
    self.assertIsNotNone(request, refusal)


class TestBlendfulFeedbackEnabled(OpenpilotTestCase):
  def test_feedback_message_publishes_enabled(self):
    from openpilot.starpilot.lateral.blendful_feedback import feedback_message
    bf = Blendful()
    assert feedback_message(bf, model_valid=True, model_mono_time=1, enabled=True).starpilotBlendfulState.enabled is True
    assert feedback_message(bf, model_valid=True, model_mono_time=1, enabled=False).starpilotBlendfulState.enabled is False
    assert feedback_message(bf, model_valid=True, model_mono_time=1).starpilotBlendfulState.enabled is False



class _Model:
  def __init__(self, model_id=None, state=None):
    if model_id is not None:
      self.model_id = model_id
    if state is not None:
      self.big_model_state = state


class _Raises:
  def __getattr__(self, name):
    raise RuntimeError(name)


class TestCustomModelDriving(OpenpilotTestCase):
  DEFAULTS = ("default-small", "bundled-current")

  def check(self, model, jetlink=None):
    return custom_model_driving(model, jetlink, self.DEFAULTS)

  def test_picker_models(self):
    self.assertTrue(self.check(_Model("custom-lateral")))
    self.assertFalse(self.check(_Model("default-small")))
    self.assertFalse(self.check(_Model("bundled-current")))
    self.assertFalse(self.check(_Model()))

  def test_jetlink_big_model_running(self):
    big = _Model(state="running")
    self.assertTrue(self.check(big, big))

  def test_jetlink_not_handed_over(self):
    for state in ("ready", "joining"):
      joining = _Model("default-small", state)
      self.assertFalse(self.check(joining, joining))

  def test_jetlink_joining_with_custom_small(self):
    joining = _Model("custom-lateral", "joining")
    self.assertTrue(self.check(joining, joining))

  def test_running_state_ignored_without_jetlink_model(self):
    self.assertFalse(self.check(_Model(state="running"), None))
    self.assertFalse(self.check(_Model(state="running"), _Model(state="running")))

  def test_never_raises(self):
    broken = _Raises()
    self.assertFalse(self.check(broken))
    self.assertFalse(self.check(broken, broken))
