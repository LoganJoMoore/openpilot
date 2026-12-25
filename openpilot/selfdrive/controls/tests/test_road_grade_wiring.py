"""controlsd feeds RoadGrade from the real messages."""
from types import SimpleNamespace

import numpy as np
import pytest

import openpilot.cereal.messaging as messaging
from openpilot.selfdrive.controls.controlsd import Controls
from openpilot.selfdrive.locationd.road_grade import GRAVITY, RoadGrade, load_zero


class FakeSM(dict):
  def __init__(self):
    super().__init__()
    self.updated, self.alive, self.valid, self.logMonoTime = {}, {}, {}, {}


def make(pitch_rate=0.0):
  sm = FakeSM()
  for name in ('accelerometer', 'carState', 'gpsLocationExternal', 'gpsLocation', 'deviceMotion'):
    sm[name] = getattr(messaging.new_message(name).as_reader(), name)
    sm.updated[name], sm.alive[name], sm.valid[name], sm.logMonoTime[name] = False, name != 'gpsLocation', True, 0
  controls = SimpleNamespace(sm=sm, road_grade=RoadGrade(), pose_calibrator=SimpleNamespace(calib_from_device=np.eye(3)),
                             calibrated_pose=SimpleNamespace(angular_velocity=SimpleNamespace(xyz=np.array([0.0, pitch_rate, 0.0]))))
  return controls, sm


def feed(controls, sm, seconds, sin_pitch, a_ego):
  accel = messaging.new_message('accelerometer')
  accel.accelerometer.acceleration.v = [9.7, 0.0, -(GRAVITY * sin_pitch + a_ego)]
  car = messaging.new_message('carState')
  car.carState.aEgo = a_ego
  sm['accelerometer'], sm['carState'] = accel.as_reader().accelerometer, car.as_reader().carState
  sm.updated['accelerometer'] = True
  start = sm.logMonoTime['accelerometer']
  for i in range(1, round(seconds * 100) + 1):
    sm.logMonoTime['accelerometer'] = start + i * 10_000_000
    Controls.update_road_grade(controls)


def test_accelerometer_and_wheel_speed_give_the_grade():
  controls, sm = make()
  feed(controls, sm, 10.0, 0.04, 0.5)
  assert controls.road_grade.sin_pitch == pytest.approx(0.04, abs=1e-4)
  assert controls.road_grade.healthy(10.0)


def test_pitch_rate_is_dropped_when_locationd_stops():
  controls, sm = make(pitch_rate=0.05)
  sm.alive['deviceMotion'] = False
  feed(controls, sm, 10.0, 0.0, 0.0)
  assert controls.road_grade.sin_pitch == pytest.approx(0.0, abs=1e-4)


def test_waits_for_the_first_pose_and_an_empty_message_is_ignored():
  controls, sm = make()
  sm.updated['accelerometer'] = True
  Controls.update_road_grade(controls)
  assert not controls.road_grade.healthy(0.0)
  controls.calibrated_pose = None
  feed(controls, sm, 5.0, 0.04, 0.0)
  assert not controls.road_grade.healthy(5.0)


def test_the_learned_offset_is_saved():
  controls, sm = make()
  saved = {}
  controls.params = SimpleNamespace(put=saved.__setitem__)
  gps = messaging.new_message('gpsLocationExternal')
  gps.gpsLocationExternal.vNED, gps.gpsLocationExternal.speedAccuracy, gps.gpsLocationExternal.hasFix = [30.0, 0.0, 0.0], 0.3, True
  sm['gpsLocationExternal'], sm.updated['gpsLocationExternal'] = gps.as_reader().gpsLocationExternal, True
  for _ in range(420):
    sm.logMonoTime['gpsLocationExternal'] = sm.logMonoTime['accelerometer']
    feed(controls, sm, 1.0, -0.009, 0.0)
  assert load_zero(saved) == pytest.approx(-0.009, abs=1e-3)
