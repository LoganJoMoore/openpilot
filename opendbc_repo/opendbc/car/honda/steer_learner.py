"""Where the Honda steering auto-learner (lateral_model.py, by mvl-boston) applies.

The learner replaces the torque controller's linear feedforward (-lat_accel / latAccelFactor) with a learned one, so it
only makes sense on a Honda that steers by torque with the torque tune. PID-tuned Hondas and the modified-EPS angle
mode (HondaFlags.MEPS_ANGLE_MODE, set at startup by meps/angle_mode.apply_angle_mode, which also flips steerControlType
to angle) are never touched.
"""
from opendbc.car import structs
from opendbc.car.honda.values import HondaFlags

SteerControlType = structs.CarParams.SteerControlType


def supported(CP) -> bool:
  """CarParams-only test. Evaluate it on the CarParams that apply_angle_mode has already seen (the published one)."""
  try:
    return bool(CP.brand == "honda" and CP.steerControlType == SteerControlType.torque and
                CP.lateralTuning.which() == "torque" and not (CP.flags & HondaFlags.MEPS_ANGLE_MODE) and
                not (CP.notCar or CP.passive or CP.dashcamOnly))
  except (AttributeError, TypeError, ValueError):
    return False
