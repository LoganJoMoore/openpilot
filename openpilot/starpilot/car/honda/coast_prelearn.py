"""Parked-only pre-learn of the Honda coast curve (HondaCoastC0 / C2 / Samples) from the rlogs already stored on the device.

Feeds each stored drive through the REAL CivicCoastLearner (opendbc/car/honda/bosch_coast_learner.py), tick for tick as
bosch_longitudinal._update_coast_learner does, so a car can reach a trusted learner (samples >= TRUST_SAMPLES) without waiting
for new drives. The coast feature itself stays off until the learner is trusted (coast_decel is None before that).

Per-tick inputs (same as the controller, 2 * DT_CTRL = 0.02 s step, every second 100 Hz carControl):
  v, aEgo, steeringAngleDeg, no_pedals    carState
  pitch, pitch_valid                      carControl.orientationNED[1] (tick skipped for sampling when not finite)
  engaged                                 carControl.longActive
  zero_cmd                                engaged: sendcan ACC_CONTROL (0x1DF = 479), BRAKE_REQUEST == 0 and
                                          GAS_COMMAND <= -30000 (the packer's "gas off"); not engaged: True (driver coast)

Guards (all checked before anything is written; exits doing nothing otherwise):
  IsOffroad, HondaBoschCoast on, CarParamsPersistent decodes and bosch_a_harness(CP), stored samples < TRUST_SAMPLES,
  rlog fingerprint == CP fingerprint, IsOffroad re-checked before every segment, one write at the end and only if the sample
  count grew, a done-list so the same segment is never counted twice.

usage: coast_prelearn.py [--dry-run] [--log-root DIR] [--fingerprint FP] [--done-file PATH]
  --fingerprint FP is for a machine without params: it skips the params guards (offroad, toggle, CP, stored state = samples 0)
  and therefore requires --dry-run.
"""
import argparse
import json
import math
import os
import re
import signal
import sys

from opendbc.car import DT_CTRL
from opendbc.car.honda.bosch_coast_learner import TRUST_SAMPLES, CivicCoastLearner, coast_prior

COAST_TOGGLE = "HondaBoschCoast"
STEP_PERIOD = 2 * DT_CTRL  # the controller's step: the learner is fed every second 100 Hz tick
DONE_PATH = "/data/star7_honda_coast_prelearn.json"
ACC_CONTROL_ADDR = 479  # 0x1DF
GAS_OFF_CMD = -30000
GAP_S = 0.5  # a gap in carControl longer than this restarts the zero-pedal settle timer (log hole)
SEGMENT_RE = re.compile(r"^(?P<route>[0-9a-f]{8}--[0-9a-f]{10})--(?P<seg>\d+)$")
RLOG_NAMES = ("rlog.zst", "rlog", "rlog.bz2")


def _log(msg):
  print(f"coast_prelearn: {msg}", flush=True)


def list_segments(log_root):
  """[(route, seg, rlog_path)] oldest first: by route name (the device's hex drive counter), then segment number.
  A directory with rlog.lock is still being written and is skipped; so is one with no rlog."""
  out = []
  try:
    names = os.listdir(log_root)
  except OSError:
    return out
  for name in names:
    m = SEGMENT_RE.match(name)
    d = os.path.join(log_root, name)
    if m is None or not os.path.isdir(d) or os.path.exists(os.path.join(d, "rlog.lock")):
      continue
    for fn in RLOG_NAMES:
      p = os.path.join(d, fn)
      if os.path.isfile(p):
        out.append((m.group("route"), int(m.group("seg")), p))
        break
  out.sort(key=lambda s: (s[0], s[1]))
  return out


def load_done(path):
  try:
    with open(path) as f:
      d = json.load(f)
    return {"done": set(d.get("done", [])), "skipped": dict(d.get("skipped", {}))}
  except (OSError, ValueError, AttributeError, TypeError):
    return {"done": set(), "skipped": {}}


def save_done(path, state):
  tmp = path + ".tmp"
  with open(tmp, "w") as f:
    json.dump({"done": sorted(state["done"]), "skipped": state["skipped"]}, f)
  os.replace(tmp, path)


def rlog_fingerprint(events):
  for e in events:
    if e.which() == "carParams":
      return e.carParams.carFingerprint
  return None


def new_drive(learner):
  """A new drive: the estimate stays, the per-drive state (settle timer) restarts as at car start."""
  learner._zero_pedal_s = 0.0
  learner._since_sample = 0.0


class Replayer:
  """Holds the per-route tick state; call new_route() between routes and feed() for each segment's events in order."""
  def __init__(self, learner):
    self.learner = learner
    self.k = 0
    self.new_route()

  def new_route(self):
    new_drive(self.learner)
    self.cs = None
    self.acc = None
    self.last_t = None

  def feed(self, events):
    L = self.learner
    for e in events:
      w = e.which()
      if w == "carState":
        self.cs = e.carState
      elif w == "sendcan":
        for c in e.sendcan:
          if c.address == ACC_CONTROL_ADDR:
            b = bytes(c.dat)
            if len(b) >= 5:
              self.acc = ((b[4] >> 2) & 1, int.from_bytes(b[0:2], "big", signed=True))
      elif w == "carControl" and self.cs is not None:
        self.k += 1
        if self.k % 2:
          continue
        t = e.logMonoTime * 1e-9
        if self.last_t is not None and t - self.last_t > GAP_S:
          L._zero_pedal_s = 0.0
          L._since_sample = 0.0
        self.last_t = t
        cc, cs = e.carControl, self.cs
        ori = list(cc.orientationNED)
        pitch_valid = len(ori) == 3 and math.isfinite(ori[1])
        pitch = ori[1] if pitch_valid else 0.0
        no_pedals = not (cs.gasPressed or cs.brakePressed)
        if cc.longActive:
          zero_cmd = self.acc is not None and self.acc[0] == 0 and self.acc[1] <= GAS_OFF_CMD
        else:
          zero_cmd = True
        L.update(cs.vEgo, cs.aEgo, pitch, pitch_valid, cs.steeringAngleDeg, no_pedals, zero_cmd)


def read_events(path):
  from openpilot.tools.lib.logreader import LogReader
  return list(LogReader(path))


def run(params, log_root, dry_run=False, fingerprint=None, done_path=DONE_PATH, reader=read_events, is_offroad=None):
  """Returns a summary dict. `params` may be None only with `fingerprint` (testing, dry run)."""
  summary = {"status": "exit", "reason": "", "read": 0, "skipped": 0, "before": None, "after": None, "c0": None, "c2": None,
             "trusted": None, "written": False}
  offroad = is_offroad or (lambda: params.get_bool("IsOffroad"))

  def bail(reason):
    summary["reason"] = reason
    _log(f"nothing to do: {reason}")
    return summary

  if fingerprint is not None:
    if not dry_run:
      return bail("--fingerprint needs --dry-run")
    from opendbc.car.honda.bosch_longitudinal import VERIFIED_BOSCH_A_CARS
    if fingerprint not in VERIFIED_BOSCH_A_CARS:
      return bail(f"{fingerprint} is not a Bosch-A harness car")
    car_fp, stored = fingerprint, (None, None, 0)
  else:
    if not offroad():
      return bail("onroad")
    if not params.get_bool(COAST_TOGGLE):
      return bail("coast toggle off")
    try:
      from opendbc.car.honda.bosch_longitudinal import bosch_a_harness
      from opendbc.car.structs import car
      from openpilot.starpilot.schema_cache import get_cache
      cp_bytes = get_cache(params, "CarParamsPersistent")  # card.py stores it in a schema-cache envelope
      if cp_bytes is None:
        return bail("no CarParamsPersistent")
      with car.CarParams.from_bytes(cp_bytes) as cp:
        if not bosch_a_harness(cp):
          return bail("not a Bosch-A harness car")
        car_fp = cp.carFingerprint
    except Exception as ex:
      return bail(f"CarParamsPersistent unusable ({type(ex).__name__})")
    try:
      stored = (float(params.get("HondaCoastC0", return_default=True)), float(params.get("HondaCoastC2", return_default=True)),
                int(params.get("HondaCoastSamples", return_default=True)))
    except Exception:
      stored = (None, None, None)

  learner = CivicCoastLearner(STEP_PERIOD, coast_prior(car_fp))
  learner.load(*stored)  # samples == 0 keeps the per-car prior
  before = learner.samples
  summary["before"] = before
  if before >= TRUST_SAMPLES:
    return bail(f"already trusted ({before} samples)")

  state = load_done(done_path)
  replay = Replayer(learner)
  prev_route = None
  newly_done, newly_skipped = [], {}
  for route, seg, path in list_segments(log_root):
    name = f"{route}--{seg}"
    if name in state["done"] or (name in state["skipped"] and state["skipped"][name] != car_fp):
      continue
    if fingerprint is None and not offroad():
      return bail("went onroad; nothing written")
    try:
      events = reader(path)
    except Exception as ex:
      _log(f"{name}: unreadable ({type(ex).__name__}), skipped")
      summary["skipped"] += 1
      continue
    fp = rlog_fingerprint(events)
    if fp != car_fp:
      summary["skipped"] += 1
      newly_skipped[name] = fp
      continue
    if route != prev_route:
      replay.new_route()
      prev_route = route
    replay.feed(events)
    summary["read"] += 1
    newly_done.append(name)

  c0, c2, after = learner.state()
  summary.update(status="done", after=after, c0=c0, c2=c2, trusted=learner.trusted)
  can_write = not dry_run and after > before
  if can_write:
    if fingerprint is None and not offroad():
      return bail("went onroad; nothing written")
    params.put("HondaCoastC0", c0)
    params.put("HondaCoastC2", c2)
    params.put("HondaCoastSamples", after)
    summary["written"] = True
    state["done"].update(newly_done)
    state["skipped"].update(newly_skipped)
    try:
      save_done(done_path, state)
    except OSError as ex:
      _log(f"done-list not saved ({ex}); a rerun would count these segments again")
  elif not dry_run:
    # nothing learned: remember this car's segments (they gave no samples) and other cars' segments, so neither is
    # re-read every parked session
    state["done"].update(newly_done)
    state["skipped"].update(newly_skipped)
    if newly_done or newly_skipped:
      try:
        save_done(done_path, state)
      except OSError:
        pass
  note = ' (dry run, nothing written)' if dry_run else (' written' if summary['written'] else ' (no growth, nothing written)')
  trusted = 'yes' if learner.trusted else 'no'
  head = f"segments read {summary['read']} skipped {summary['skipped']} samples {before} -> {after} "
  _log(head + f"c0 {c0:.4f} c2 {c2:.3e} trusted {trusted}{note}")
  return summary


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--dry-run", action="store_true", help="compute and print, write nothing")
  ap.add_argument("--log-root", help="override the log root")
  ap.add_argument("--fingerprint", help="test without params; skips the params guards, requires --dry-run")
  ap.add_argument("--done-file", default=DONE_PATH)
  args = ap.parse_args(argv)
  try:
    os.nice(19)
  except (OSError, AttributeError):
    pass
  signal.signal(signal.SIGTERM, signal.SIG_DFL)
  try:
    if args.log_root:
      log_root = args.log_root
    else:
      from openpilot.common.hardware.hw import Paths
      log_root = Paths.log_root()
    params = None
    if args.fingerprint is None:
      from openpilot.common.params import Params
      params = Params()
    run(params, log_root, dry_run=args.dry_run, fingerprint=args.fingerprint, done_path=args.done_file)
  except Exception as ex:  # exit cleanly: the manager must not log a crash for an opportunistic job
    _log(f"failed: {type(ex).__name__}: {ex}")
    return 1 if args.dry_run else 0
  return 0


if __name__ == "__main__":
  sys.exit(main())
