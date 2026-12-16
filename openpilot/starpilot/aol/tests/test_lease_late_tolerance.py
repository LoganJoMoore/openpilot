"""Issue 140: a SelfdriveD step that overruns its 30 ms output lease by a few ms during a driver disable.

A user disable (cancel button, gas pedal) blocks the stale-source and lease graces in _expire_axis_continuity, so one
late SelfdriveD step with a fresh carState turned a clean driver disable into controlsMismatch / IMMEDIATE_DISABLE.
Within AOL_LEASE_LATE_TOLERANCE_NS and with a fresh successor, a cancel or pedal user disable now ends as a plain
disable. The lease is never renewed. Everything else stays critical. Static unit evidence only: no replay, no road.
"""
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from openpilot.selfdrive.selfdrived import selfdrived as sd_mod
from openpilot.selfdrive.selfdrived.events import EVENTS, ET, Events
from openpilot.selfdrive.selfdrived.selfdrived import AOL_LEASE_LATE_TOLERANCE_NS, SelfdriveD
from openpilot.starpilot.aol.runtime import AxisDecision
from openpilot.cereal import log
from opendbc.car.structs import car

EventName = log.OnroadEvent.EventName
State = log.SelfdriveState.OpenpilotState
LEASE = 30_000_000
NOW = 10_000_000_000
SESSION = 'axis-session'
PRODUCER = 'producer'
EPOCH = 7


def soft_only_event():
  return next(n for n, rules in EVENTS.items() if ET.SOFT_DISABLE in rules and ET.USER_DISABLE not in rules and
              ET.IMMEDIATE_DISABLE not in rules)


def build(events, *, overrun_ns, fresh=True, engaged=True):
  """A SelfdriveD that published a lease ending overrun_ns ago; carState is fresh unless fresh=False."""
  sd: Any = SelfdriveD.__new__(SelfdriveD)
  source_ns = NOW - 5_000_000
  proof_ns = NOW - overrun_ns - LEASE
  # (session, source_ns, proof_ns, lease_end, producer, epoch, p6, p7, lateral, longitudinal)
  sd.aol_step_input_proof = (SESSION, source_ns - 30_000_000 if fresh else source_ns, proof_ns,
                             NOW - overrun_ns, PRODUCER, EPOCH, True, False, True, False)
  sd.aol_session_id = SESSION
  sd.aol_settings = None  # SelfdriveD.__init__ sets it; StarPilot's Honda Cancel retention (537f76118a) reads it
  sd.aol_axis_decision = AxisDecision(desired_lateral=True, lateral_active=True, native_acknowledged=True)
  sd.aol_car_state_log_ns = source_ns
  sd.conditional_car_state_valid = True
  # an armed lateral intent (StarPilot's non-SCC already-off check reads allowedLatch/lateralArmed/pauseLateral)
  sd.aol_last_intent = SimpleNamespace(carStateLogMonoTime=source_ns, producerSessionId=PRODUCER, settingsQualified=True,
                                       observedMonoTime=source_ns, validUntilMonoTime=NOW + LEASE,
                                       allowedLatch=True, lateralArmed=True, pauseLateral=False)
  sd.aol_intent_companion = SimpleNamespace(integrity_epoch=EPOCH)
  sd.aol_authority_lost = False
  sd.aol_fault_reason = 'none'
  sd.aol_availability_pause = None
  sd.aol_availability_long_inhibit = False
  sd.nostalgia_paddle_cancel = False
  sd.enabled = sd.active = False
  sd.aol_step_started_enabled = engaged  # step() records this before the state machine clears enabled
  sd.CP = car.CarParams(brand='honda')
  sd.events = Events()
  for name in events:
    sd.events.add(name)
  sd.state_machine = SimpleNamespace(state=State.enabled, current_alert_types=[ET.ENABLE])
  sd.sm = SimpleNamespace(seen={}, valid={}, logMonoTime={})
  sd.CS_prev = SimpleNamespace(cruiseState=SimpleNamespace(enabled=False), brakePressed=False, regenBraking=False)
  sd.car_state_samples = ()
  # Isolate the lease decision from brand-specific graces that are covered by their own suites.
  sd.standing_lateral_only_users = lambda *a, **k: False
  sd.held_axis_override_wait = lambda *a, **k: (False, False)
  sd.retain_ordinary_source_state = lambda *a, **k: False
  sd._log_aol_critical = lambda *a, **k: None
  return sd


def run(events, *, overrun_ns, fresh=True, engaged=True):
  sd = build(events, overrun_ns=overrun_ns, fresh=fresh, engaged=engaged)
  cs = SimpleNamespace(canValid=True, canTimeout=False, standstill=False,
                       cruiseState=SimpleNamespace(enabled=False, available=True))
  with patch.object(sd_mod, 'current_native', return_value=None):  # no native proof: the fresh-source return cannot fire
    assert sd._expire_axis_continuity(cs, NOW) is True
  return sd


def assert_clean(sd):
  assert sd.aol_fault_reason == 'none' and not sd.aol_authority_lost
  assert EventName.controlsMismatch not in sd.events.names
  assert ET.IMMEDIATE_DISABLE not in sd.state_machine.current_alert_types
  assert sd.aol_axis_decision == AxisDecision() and not sd.enabled and not sd.active
  assert sd.state_machine.state == State.disabled and ET.ENABLE not in sd.state_machine.current_alert_types
  assert sd.aol_availability_long_inhibit


def assert_critical(sd):
  assert sd.aol_fault_reason == 'critical' and sd.aol_authority_lost
  assert EventName.controlsMismatch in sd.events.names
  assert ET.IMMEDIATE_DISABLE in sd.state_machine.current_alert_types


def test_tolerance_constant():
  assert AOL_LEASE_LATE_TOLERANCE_NS == 15_000_000


def test_overrun_inside_tolerance_cancel_with_gas_is_a_clean_disable():
  assert_clean(run([EventName.buttonCancel, EventName.pedalPressed], overrun_ns=14_900_000))


def test_overrun_inside_tolerance_cancel_alone_is_a_clean_disable():
  assert_clean(run([EventName.buttonCancel], overrun_ns=14_900_000))


def test_overrun_inside_tolerance_pedal_alone_is_a_clean_disable():
  assert_clean(run([EventName.pedalPressed], overrun_ns=1_000_000))


def test_overrun_at_exactly_the_tolerance_is_a_clean_disable():
  assert_clean(run([EventName.buttonCancel], overrun_ns=15_000_000))


def test_overrun_past_tolerance_stays_critical():
  assert_critical(run([EventName.buttonCancel, EventName.pedalPressed], overrun_ns=15_100_000))


def test_late_lease_without_a_user_disable_stays_critical():
  assert_critical(run([], overrun_ns=5_000_000))


def test_stale_successor_with_user_disable_stays_critical():
  assert_critical(run([EventName.buttonCancel], overrun_ns=5_000_000, fresh=False))


def test_soft_disable_alongside_user_disable_stays_critical():
  assert_critical(run([EventName.buttonCancel, soft_only_event()], overrun_ns=5_000_000))


def test_non_whitelisted_user_disable_stays_critical():
  assert_critical(run([EventName.buttonCancel, EventName.steerDisengage], overrun_ns=5_000_000))


def test_cruise_disabled_is_immediate_disable_and_stays_critical():
  assert_critical(run([EventName.cruiseDisabled], overrun_ns=5_000_000))


def test_lateral_only_cancel_or_pedal_2_9_ms_late_stays_critical():
  for events in ([EventName.buttonCancel], [EventName.pedalPressed], [EventName.buttonCancel, EventName.pedalPressed]):
    assert_critical(run(events, overrun_ns=2_900_000, engaged=False))


def test_engaged_cancel_or_pedal_2_9_ms_late_gets_the_grace():
  for events in ([EventName.buttonCancel], [EventName.pedalPressed], [EventName.buttonCancel, EventName.pedalPressed]):
    assert_clean(run(events, overrun_ns=2_900_000, engaged=True))
