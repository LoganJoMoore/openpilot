from opendbc.car import DT_CTRL


class InsightCoastLog:
  """Log only, never actuates: nothing here is read back by the controller.

  Coast = long control active, no brake request (BoschLongitudinal's braking output is False) and no positive gas
  command on the wire. hondacan sends BoschLongitudinal's gas only while gas_force > min_gas (otherwise -30000), so
  the sent gas is gas_cmd if gas_force > min_gas else not positive; coast needs that to be <= 0. update() returns one
  log line on coast entry and one on exit, otherwise None, so the 50 Hz loop logs per event, not per frame."""

  def __init__(self, min_gas: float):
    self.min_gas = min_gas
    self.coasting = False
    self.start_frame = 0
    self.min_force = 0.0

  def update(self, frame, long_active, braking, gas_force, accel, gas_cmd, wind, hill, v_ego, a_ego, pitch, set_speed):
    sent_gas = gas_cmd if gas_force > self.min_gas else 0.0
    coast = bool(long_active) and not braking and sent_gas <= 0.0
    msg = None
    if coast and not self.coasting:
      self.start_frame = frame
      self.min_force = gas_force
      fields = (f"force={gas_force:.3f}", f"accel={accel:.3f}", f"wind={wind:.3f}", f"hill={hill:.3f}", f"gas={gas_cmd:.1f}",
                f"brake={int(bool(braking))}", f"vEgo={v_ego:.2f}", f"aEgo={a_ego:.3f}", f"pitch={pitch:.4f}", f"set={set_speed:.2f}")
      msg = "INSIGHT_COAST enter " + " ".join(fields)
    elif coast:
      self.min_force = min(self.min_force, gas_force)
    elif self.coasting:
      reason = "inactive" if not long_active else ("brake" if braking else "gas")
      fields = (f"reason={reason}", f"dur={(frame - self.start_frame) * DT_CTRL:.2f}s", f"min_force={self.min_force:.3f}",
                f"vEgo={v_ego:.2f}", f"set={set_speed:.2f}")
      msg = "INSIGHT_COAST exit " + " ".join(fields)
    self.coasting = coast
    return msg
