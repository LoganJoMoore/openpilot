from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from openpilot.cereal import messaging
from openpilot.selfdrive.ui.soundd import AudibleAlert, SPEED_SIGN, Soundd
from openpilot.starpilot.audio.sign_chime import KEY, SERVICE, SignChime, enabled
from openpilot.starpilot.ui.feature_settings_state import FeatureSettingsRequest
from openpilot.starpilot.ui.sounds_owner import SoundsOwner

S = 1_000_000_000


def event(read, speed=29.06, status='valid'):
  return SimpleNamespace(status=status, observedMonoTime=int(read * S), speedMps=speed)


def chimes(reads, *, quiet=lambda t: True):
  """reads: (time read, m/s). The reader repeats the last one six times a second."""
  chime, out, last = SignChime(), [], None
  for i in range(int(reads[0][0] * 20) - 20, int(reads[-1][0] * 20) + 200):
    t = i / 20
    last = max((r for r in reads if r[0] <= t - .3), default=last)
    if last is not None:
      chime.update(event(*last), int(t * S))
    if chime.take(int(t * S), quiet=quiet(t)):
      out.append(round(t, 1))
  return out


def test_one_chime_for_each_sign_also_with_the_same_limit():
  sign = [(100. + .4 * i, 29.06) for i in range(6)]
  assert len(chimes(sign)) == 1
  assert len(chimes(sign + [(t + 30., v) for t, v in sign])) == 2


def test_a_new_limit_right_after_a_sign_chimes():
  assert len(chimes([(100., 29.06), (100.4, 29.06), (102., 24.59)])) == 2


def test_the_known_limit_and_an_old_sign_are_silent():
  chime = SignChime()
  chime.update(event(100.), int(110. * S))  # the sound player restarted
  chime.update(event(110., status='unknown'), int(110. * S))
  assert not chime.take(int(110. * S), quiet=True)


def test_waits_for_another_sound_but_not_for_long():
  assert chimes([(100., 29.06)], quiet=lambda t: t > 101.12) == [101.2]
  assert chimes([(100., 29.06)], quiet=lambda t: t > 104.) == []


def test_on_unless_switched_off(tmp_path):
  params = SimpleNamespace(get_param_path=lambda key: str(tmp_path / key))
  assert enabled(params)
  (tmp_path / KEY).write_bytes(b'1')
  assert enabled(params)
  (tmp_path / KEY).write_bytes(b'0')
  assert not enabled(params)
  chime = SignChime()
  chime.enabled = False
  chime.update(event(100.), int(100.3 * S))
  chime.enabled = True  # switched on after the sign
  assert not chime.take(int(100.4 * S), quiet=True)


def test_the_switch_in_sounds_and_alerts(tmp_path):
  params = SimpleNamespace(get_param_path=lambda key='': str(tmp_path / key))
  owner = SoundsOwner(params, lambda: True, tmp_path / 'packs')

  def row():
    return next(r for r in owner.snapshot().rows if r.key == KEY)
  assert (row().value, row().default_value, row().available) == ('On', 'On', True)
  for value in ('Off', 'On'):
    assert owner.apply(FeatureSettingsRequest(KEY, row().source, value))
    assert row().value == value
    assert enabled(params) == (value == 'On')


def test_soundd_plays_it_once_and_a_warning_takes_over(tmp_path):
  (tmp_path / 'SoundPack').write_text('starpilot')
  sound = Soundd(SimpleNamespace(get_param_path=lambda key: str(tmp_path / key)), pack_root=tmp_path / 'packs')
  message = messaging.new_message(SERVICE)
  sign = message.slcVisionObservation.init('vision')
  sign.status, sign.observedMonoTime, sign.speedMps = 'valid', 100 * S, 29.06
  sm = MagicMock()
  sm.updated = {SERVICE: True}
  sm.__getitem__.side_effect = lambda service: getattr(message.as_reader(), service)
  sound.current_volume = .07  # a quiet car
  sound.update_sign_chime(sm, int(100.3 * S))
  assert sound.current_alert == SPEED_SIGN
  sound.update_alert(AudibleAlert.none)  # arrives every 10 ms and must not cut it off
  samples = sound.loaded_sounds[SPEED_SIGN]
  out = np.zeros((len(samples) + 100, 1), dtype=np.float32)
  sound.callback(out, len(out), None, None)
  np.testing.assert_allclose(out[:len(samples), 0], samples * .5)
  assert not out[len(samples):].any()
  sound.update_alert(AudibleAlert.none)
  sound.update_sign_chime(sm, int(100.6 * S))
  assert sound.current_alert == AudibleAlert.none

  sound.sign_chime = SignChime()
  sound.update_sign_chime(sm, int(100.3 * S))
  sound.update_alert(AudibleAlert.warningImmediate)
  assert sound.current_alert == AudibleAlert.warningImmediate
  sound.sign_chime = SignChime()
  sound.update_sign_chime(sm, int(100.3 * S))
  assert sound.current_alert == AudibleAlert.warningImmediate
