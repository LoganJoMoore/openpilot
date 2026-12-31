from pathlib import Path
from types import SimpleNamespace

from openpilot.starpilot.speed_limits.school import KEY, enabled


def test_school_limits_are_used_unless_switched_off(tmp_path: Path):
  params = SimpleNamespace(get_param_path=lambda key: str(tmp_path / key))
  assert enabled(params)
  for raw, used in ((b'0', False), (b'1', True), (b'', True), (b'nonsense', True)):
    (tmp_path / KEY).write_bytes(raw)
    assert enabled(params) is used
