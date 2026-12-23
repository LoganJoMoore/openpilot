"""The committed libparams_c.so must know every setting in params_keys.h.

The branch ships prebuilt, so the device never rebuilds the library: a setting added only to params_keys.h shows as
"Invalid saved value" and cannot be saved. Rebuild openpilot/common/libparams_c.so in the same commit as a new key.
"""
import ctypes
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location('validate_params_registry', ROOT / 'tools/laptop_device_build/validate_params_registry.py')
registry_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(registry_check)
LIBRARY = ROOT / 'openpilot/common/libparams_c.so'
INLINE_LENGTH = 8  # the compiler may store names this short inside instructions, where a byte search cannot see them


def missing_names(library: bytes) -> list[str]:
  paths = ('openpilot/common/params_keys.h', 'openpilot/common/params.h', 'openpilot/cereal/log.capnp')
  registry = registry_check.expected_registry(*((ROOT / path).read_text(encoding='utf-8') for path in paths))
  return sorted(key for key in registry if len(key) > INLINE_LENGTH and key.encode() + b'\0' not in library)


def test_library_contains_every_setting():
  assert missing_names(LIBRARY.read_bytes()) == []


def test_a_missing_setting_is_reported():
  library = LIBRARY.read_bytes().replace(b'HighwayFollowReduction\0', b'HighwayFollowReductioX\0')
  assert missing_names(library) == ['HighwayFollowReduction']


def test_library_matches_types_and_defaults():
  try:
    ctypes.CDLL(str(LIBRARY))
  except OSError:
    pytest.skip('libparams_c.so is built for another processor')
  assert registry_check.validate(ROOT)['status'] == 'PASS'
