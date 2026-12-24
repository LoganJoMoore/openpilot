"""Civic Bosch live gas learner, ported from openpilot-radar ns-bosch-radar-testing (LongGasLearner).

What it adds over the shared star7 learner in bosch_longitudinal.py:
  - learns against the command from 0.5 s ago, not the current one (the gas pedal lags);
  - learns only on quasi-steady commands (|d accel| < 0.3 m/s^3) on flat road (|pitch - 0.013| < 0.02 rad);
  - hard range 0.6-1.6, decays back toward 1.0 at 0.01/min while outside 0.8-1.25;
  - the applied factor follows the learned one through a 7.5 s filter;
  - the gas factor scales the flat-road request only, anchored at the gas-on threshold, and the hill term is added
    on top with a 1.1 gain about the mount's 0.013 rad pitch bias.

Tuned on ns against the Civic gas table [0, 2] -> [0, 1600]. star7 keeps its own Civic table [-0.2, 2] -> [0, 1200] (750 until 2026-12-13)
(Peter's call, 2026-10-22). That pairing has never been driven. Evidence here: static and unit tests only.
The CR-V 5G also uses it, with its own calibration (CRV_CALIB: no pitch bias, hill term scaled by the factor; see there).
Not ported: the starpilotCarState.gasLearner* log fields (they need cereal changes).
"""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, DT_CTRL

# Bump when the learner's meaning changes, so saved factors from older math are dropped once.
LEARN_VERSION = 1

LEARNER_DT = 2 * DT_CTRL  # update() runs on the 50 Hz gas frames
LAG_TICKS = 25  # 0.5 s
ACCEL_RATE_THRESH = 0.3  # m/s^3

HARD_LO = 0.6
HARD_HI = 1.6
SOFT_LO = 0.8
SOFT_HI = 1.25
DECAY_PER_TICK = 0.01 / 60.0 * LEARNER_DT

FACTOR_FILTER_RC = 7.5
FACTOR_FILTER_ALPHA = LEARNER_DT / (FACTOR_FILTER_RC + LEARNER_DT)

PITCH_DEADBAND = 0.02  # rad
CIVIC_PITCH_BIAS = 0.013  # rad; this device mount, 18/18 ns routes
CIVIC_HILL_GAS_GAIN = 1.1  # ns: offline fit said 1.2, shipped 1.1 after the hill sim doubled crest overshoot at 1.2
CIVIC_GAS_LEARN_SPEED = 150.0  # the Civic gas pedal reacts slowly
WIND_LEARN_SPEED = 1000.0


@dataclass(frozen=True)
class GasLearnerCalib:
  pitch_bias: float
  hill_gain: float
  gas_learn_speed: float
  guard_lookup_saturation: bool  # also block factor rise while the gas table (force * factor) is already saturated
  gas_hard_lo: float = HARD_LO  # gas factor floor (wind factor keeps HARD_LO)
  start_gasfactor: float = 1.0  # gas factor a fresh or version-reset learner starts from
  scale_hill: bool = False  # the factor scales the hill term too (one gas-per-acceleration factor); hill_gain is then unused


CIVIC_CALIB = GasLearnerCalib(CIVIC_PITCH_BIAS, CIVIC_HILL_GAS_GAIN, CIVIC_GAS_LEARN_SPEED, False)
# CR-V 5G, 2026-12-23: pitch_bias 0 and scale_hill. road_grade.py now takes the mount tilt out of the slope before it gets here, so
# the old 0.021 rad allowance let the learner run only on +0.1..+4.1 % grades. There the unscaled hill term over-delivers, and the
# factor was driven from 1.0 to 0.40 (route 00000028), leaving almost no gas on descents: asked +0.27 m/s^2, got -0.06 at 20:00.
# Fit on that drive (72k frames, residual 0.06 m/s^2): the car needs about 0.7 of the gas the unscaled hill term added, the same
# ratio the flat-road request needs. On the fitted car, bias 0 + scale_hill gives +0.25 at 20:00. One drive, not road tested.
# History of the old value: 0.021 rad (+1.2 deg) was the owner's (Aaron's) residual pitch, median over 7 archived routes on
# GPS-level straight sections (range +0.9..+1.5 deg; reference 0000000b--bac47fd92c seg 11 33-48 s: pitch +1.31 deg,
# GPS grade -0.02/-0.10 deg). Not yet confirmed by two opposite-direction passes over one stretch. Full-route replay
# (0000008e, 0000008f, all engaged stretches): bias 0 / 0.013 / 0.021 end 8e at factor 0.80 / 0.71 / 0.66 and pin 8f
# at the 0.6 floor for all three; the 1.6 clamp is never hit. Logged gas implies an effective factor ~0.3 on this car,
# so the 0.6 floor (or the [-0.2,2]->[0,1600] table) may be wrong for the CR-V. The floor is therefore 0.3 on the CR-V
# (owner's call, 2026-12-11); a fresh or version-reset learner starts at 0.6 so the first launches are not weak while it
# learns down (owner's call, 2026-12-11, after an owner reported a weak first launch). Replay with floor 0.3 seeded near the logged value: gas MAE 102->54 (8e) and
# 79->42 (8f), mean gas bias +87/+78 -> -4/-10; 8f still sits on 0.3 5% of the time. Whether the table, not the
# factor, is what is off: UNRESOLVED. A 0.3 floor lets a bad learned value cut gas by 70% (hill shortfall risk).
# Report: docs/replays/2026-12-11-crv-gas-learner-fullroute.md.
# hill_gain 1.0 means the hill term matches the legacy path; learn speed 150 as the Civic (no lag-free 50).
# Evidence: static + open-loop replay only.
CRV_PITCH_BIAS = 0.0  # rad
CRV_CALIB = GasLearnerCalib(CRV_PITCH_BIAS, 1.0, 150.0, True, gas_hard_lo=0.3, start_gasfactor=0.6, scale_hill=True)
# Odyssey 5G MMR: on the shared learner (learn speed 50, clip 0.1-3.0) the factor wound up from 0.14 to 2.95 in about
# 16 s during the car's response lag, and the gas it then sent implied 2-6x the accel command (overshoot at 50-57 mph,
# no driver gas; owner reported a gas slam at highway speed). pitch_bias 0.002 rad is the median device pitch on
# |grade| < 0.5% frames of that one drive (range 0.002-0.004; GPS grade noise caveat, one route only). Open-loop replay of
# this calibration (start 0.5, floor 0.3, saturation guard on, hill_gain 1.0, learn speed 150) kept the effective factor at
# 0.32-0.50 and cut the frames where implied gas exceeded the command by > 0.5 m/s^2 from 14.5% to 2.7%. Open risk: the same
# replay under-delivers by 0.35-1.0 m/s^2 in one hard-accel window, so acceleration may feel weaker. Replay only, open
# loop; not road-validated. gas_max 2000 is deliberately unchanged.
ODYSSEY_PITCH_BIAS = 0.002  # rad
ODYSSEY_CALIB = GasLearnerCalib(ODYSSEY_PITCH_BIAS, 1.0, 150.0, True, gas_hard_lo=0.3, start_gasfactor=0.5)


def safe_clamp(v: float, lo: float = HARD_LO) -> float:
  if not math.isfinite(v):
    return 1.0
  return float(np.clip(v, lo, HARD_HI))


def decay_toward_nominal(v: float) -> float:
  if v < SOFT_LO or v > SOFT_HI:
    v = min(1.0, v + DECAY_PER_TICK) if v < 1.0 else max(1.0, v - DECAY_PER_TICK)
  return v


def gas_lookup_accel(gas_pedal_force: float, hill_brake: float, gasfactor: float, min_gas: float,
                     calib: GasLearnerCalib = CIVIC_CALIB) -> float:
  """Input to the gas table. The factor scales the flat-road offset from the gas-on threshold; the hill term is
  added unscaled, with the Civic hill gain about the pitch bias so flat-road gas is unchanged. With calib.scale_hill the
  factor scales the hill term as well."""
  if calib.scale_hill:
    return (gas_pedal_force - min_gas) * gasfactor + min_gas
  hill_level = math.sin(calib.pitch_bias) * ACCELERATION_DUE_TO_GRAVITY
  return ((gas_pedal_force - hill_brake - min_gas) * gasfactor + min_gas + hill_brake +
          (calib.hill_gain - 1.0) * (hill_brake - hill_level))


class CivicGasLearner:
  def __init__(self, gasfactor: float = 1.0, windfactor: float = 1.0, calib: GasLearnerCalib = CIVIC_CALIB):
    self.calib = calib
    self.load(gasfactor, windfactor)
    self._accel_deque: deque = deque(maxlen=LAG_TICKS + 1)
    self._was_engaged = False
    self.learning = False
    self.last_gas_error = 0.0
    # False freezes every learned and applied factor (an outer loop owns the gas error); the caller sets it.
    self.learn_enabled = True

  def load(self, gasfactor: float, windfactor: float):
    """Saved values start both the learned and the applied factor, so there is no startup transient."""
    self.raw_gasfactor = self.gasfactor = safe_clamp(gasfactor, self.calib.gas_hard_lo)
    self.raw_windfactor = self.windfactor = safe_clamp(windfactor)
    self.gasfactor_before_maxgas = self.raw_gasfactor
    self.windfactor_before_maxgas = self.raw_windfactor
    self.windfactor_before_brake = self.raw_windfactor

  def _reset_deque(self, accel_cmd: float):
    self._accel_deque.clear()
    self._accel_deque.extend([accel_cmd] * (LAG_TICKS + 1))

  def update(self, accel_cmd: float, a_ego: float, gas_pedal_force: float, wind_brake_ms2: float, engaged: bool,
             gas_pressed: bool, brake_pressed: bool, v_ego: float, pitch: float, at_accel_max: bool):
    self.learning = False
    if not self.learn_enabled:
      self._was_engaged = False  # re-enabling starts from a fresh delay buffer
      return self.gasfactor, self.windfactor
    if (engaged and not self._was_engaged) or gas_pressed:
      self._reset_deque(accel_cmd)
    self._was_engaged = engaged
    self._accel_deque.append(accel_cmd)

    if engaged and not gas_pressed and not brake_pressed and v_ego > 0.0 and len(self._accel_deque) == LAG_TICKS + 1:
      lagged = self._accel_deque[0]
      quasi_steady = abs(self._accel_deque[-1] - lagged) / (LAG_TICKS * LEARNER_DT) < ACCEL_RATE_THRESH
      if quasi_steady and abs(pitch - self.calib.pitch_bias) < PITCH_DEADBAND:
        self.learning = True
        gas_error = lagged - a_ego
        self.last_gas_error = float(gas_error)
        if gas_error != 0.0 and gas_pedal_force > 0.0:
          self.raw_gasfactor = float(np.clip(self.raw_gasfactor + gas_error / self.calib.gas_learn_speed * gas_pedal_force,
                                             self.calib.gas_hard_lo, HARD_HI))
        if gas_error != 0.0:
          wind_adjust = 1.0 + wind_brake_ms2 / WIND_LEARN_SPEED
          self.raw_windfactor = float(np.clip(self.raw_windfactor * (wind_adjust if gas_error > 0.0 else 1.0 / wind_adjust),
                                              HARD_LO, HARD_HI))

    # Anti-windup: braking never lowers the wind factor; at the accel limit neither factor may rise.
    if gas_pedal_force <= 0.0:
      self.raw_windfactor = max(self.raw_windfactor, self.windfactor_before_brake)
    else:
      self.windfactor_before_brake = self.raw_windfactor
    if at_accel_max:
      self.raw_gasfactor = max(self.calib.gas_hard_lo, min(self.raw_gasfactor, self.gasfactor_before_maxgas) - DECAY_PER_TICK)
      self.raw_windfactor = min(self.raw_windfactor, self.windfactor_before_maxgas)
    else:
      self.gasfactor_before_maxgas = self.raw_gasfactor
      self.windfactor_before_maxgas = self.raw_windfactor

    if not math.isfinite(self.raw_gasfactor):
      self.raw_gasfactor = self.gasfactor_before_maxgas = 1.0
    if not math.isfinite(self.raw_windfactor):
      self.raw_windfactor = self.windfactor_before_maxgas = self.windfactor_before_brake = 1.0

    self.raw_gasfactor = safe_clamp(decay_toward_nominal(self.raw_gasfactor), self.calib.gas_hard_lo)
    self.raw_windfactor = safe_clamp(decay_toward_nominal(self.raw_windfactor))

    self.gasfactor = FACTOR_FILTER_ALPHA * self.raw_gasfactor + (1.0 - FACTOR_FILTER_ALPHA) * self.gasfactor
    self.windfactor = FACTOR_FILTER_ALPHA * self.raw_windfactor + (1.0 - FACTOR_FILTER_ALPHA) * self.windfactor
    if not math.isfinite(self.gasfactor):
      self.gasfactor = 1.0
    if not math.isfinite(self.windfactor):
      self.windfactor = 1.0
    return self.gasfactor, self.windfactor
