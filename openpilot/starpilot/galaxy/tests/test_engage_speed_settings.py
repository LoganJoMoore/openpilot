"""Galaxy saves the Experimental engage speed slider below 66 mph."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR
from openpilot.common.params import Params
from openpilot.starpilot.galaxy.settings import AuthorityContext, SettingsGateway

KEY = "ExperimentalEngageSpeedMph"
LABEL = "Experimental engage speed"


@pytest.fixture
def setup(tmp_path):
  params = Params(str(tmp_path))
  params.put_bool("ExperimentalEngageAtSetSpeed", True, block=True)  # the slider shows with the toggle on
  cp = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
  current = SimpleNamespace(parked=True, cp=cp, raw=b"current-honda-cp")
  context = SimpleNamespace(sample=lambda: AuthorityContext(current.parked, current.cp, current.raw))
  return params, current, SettingsGateway(params, Mock(wraps=context), clock=lambda: 10.0)


def page_row(gateway):
  page = gateway.page("profiles", "session", b"generation")
  index = next(index for index, row in enumerate(page["rows"]) if row["label"] == LABEL)
  return page, index, page["rows"][index]


def saved(params):
  return Path(params.get_param_path(KEY)).read_bytes()


@pytest.mark.parametrize("value,expected", [(45, b"45"), ("45", b"45"), (45.0, b"45"), (30, b"30"), (66, b"66")])
def test_galaxy_explicit_value_saves(setup, value, expected):
  params, _, gateway = setup
  page, index, row = page_row(gateway)
  assert row["available"] and row["value"] == "66"
  intent = gateway.preview(page["view"], index, 0, "session", b"generation", value=value)
  assert gateway.confirm(intent["intent"], "session", b"generation")
  assert saved(params) == expected
  assert page_row(gateway)[2]["value"] == expected.decode()


@pytest.mark.parametrize("parked", [True, False])
def test_galaxy_direction_saves_65_and_page_shows_it(setup, parked):
  params, current, gateway = setup
  current.parked = parked
  page, index, _ = page_row(gateway)
  intent = gateway.preview(page["view"], index, -1, "session", b"generation")
  assert gateway.confirm(intent["intent"], "session", b"generation")
  assert saved(params) == b"65"
  assert page_row(gateway)[2]["value"] == "65"

