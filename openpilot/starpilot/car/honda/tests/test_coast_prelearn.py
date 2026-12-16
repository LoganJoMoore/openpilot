import json

from opendbc.car.honda.bosch_coast_learner import TRUST_SAMPLES
from opendbc.car.structs import car
from openpilot.starpilot.car.honda import coast_prelearn as cp_mod

FP = "HONDA_CRV_5G"


class FakeParams:
  def __init__(self, offroad=True, toggle=True, fp=FP, c0=0.21, c2=5.6e-05, samples=0, cp_bytes="auto"):
    self.store = {"HondaCoastC0": c0, "HondaCoastC2": c2, "HondaCoastSamples": samples}
    self.bools = {"IsOffroad": offroad, "HondaBoschCoast": toggle}
    self.puts = []
    if cp_bytes == "auto":
      # the real store format: card.py writes CarParamsPersistent through schema_cache.put_cache
      from openpilot.starpilot.schema_cache import put_cache
      sink = type("Sink", (), {"put": lambda self, k, v, block=False: setattr(self, "v", v)})()
      put_cache(sink, "CarParamsPersistent", car.CarParams.new_message(carFingerprint=fp, brand="honda"))
      cp_bytes = sink.v
    self.cp_bytes = cp_bytes

  def get_bool(self, key):
    return self.bools[key]

  def get(self, key, return_default=False):
    return self.cp_bytes if key == "CarParamsPersistent" else self.store[key]

  def put(self, key, value):
    self.puts.append((key, value))
    self.store[key] = value


class Ev:
  def __init__(self, fp):
    self.carParams = type("C", (), {"carFingerprint": fp})()

  def which(self):
    return "carParams"


def make_root(tmp_path, names):
  for n in names:
    d = tmp_path / n
    d.mkdir()
    (d / "rlog.zst").write_bytes(b"")
  return str(tmp_path)


def setup(monkeypatch, per_segment_samples=100, seg_fp=None):
  """Replace the log reader and the tick feeder: each fed segment adds samples to the real learner."""
  seg_fp = seg_fp or {}

  def reader(path):
    name = path.split("/")[-2]
    return [Ev(seg_fp.get(name, FP))]

  def feed(self, events):
    self.learner.samples += per_segment_samples
    return None

  monkeypatch.setattr(cp_mod.Replayer, "feed", feed)
  return reader


def go(params, root, tmp_path, reader, **kw):
  return cp_mod.run(params, root, done_path=str(tmp_path / "done.json"), reader=reader, **kw)


R1 = "00000001--aaaaaaaaaa"
R2 = "00000002--bbbbbbbbbb"


def test_onroad_means_no_write(tmp_path, monkeypatch):
  reader = setup(monkeypatch)
  root = make_root(tmp_path, [f"{R1}--0"])
  p = FakeParams(offroad=False)
  s = go(p, root, tmp_path, reader)
  assert s["status"] == "exit" and p.puts == [] and not (tmp_path / "done.json").exists()


def test_goes_onroad_mid_run_writes_nothing(tmp_path, monkeypatch):
  reader = setup(monkeypatch)
  root = make_root(tmp_path, [f"{R1}--0", f"{R1}--1"])
  p = FakeParams()
  calls = iter([True, True, False, False, False])
  s = go(p, root, tmp_path, reader, is_offroad=lambda: next(calls))
  assert s["written"] is False and p.puts == [] and not (tmp_path / "done.json").exists()


def test_toggle_off_exits(tmp_path, monkeypatch):
  reader = setup(monkeypatch)
  root = make_root(tmp_path, [f"{R1}--0"])
  p = FakeParams(toggle=False)
  s = go(p, root, tmp_path, reader)
  assert s["status"] == "exit" and s["read"] == 0 and p.puts == []


def test_bad_or_non_bosch_a_car_params_exit(tmp_path, monkeypatch):
  reader = setup(monkeypatch)
  root = make_root(tmp_path, [f"{R1}--0"])
  for p in (FakeParams(cp_bytes=b"garbage"), FakeParams(fp="HONDA_CIVIC")):
    s = go(p, root, tmp_path, reader)
    assert s["status"] == "exit" and p.puts == []


def test_already_trusted_no_write(tmp_path, monkeypatch):
  reader = setup(monkeypatch)
  root = make_root(tmp_path, [f"{R1}--0"])
  p = FakeParams(c0=0.1, c2=1e-4, samples=TRUST_SAMPLES)
  s = go(p, root, tmp_path, reader)
  assert s["status"] == "exit" and s["read"] == 0 and p.puts == []


def test_fingerprint_mismatch_skips_rlog(tmp_path, monkeypatch):
  reader = setup(monkeypatch, seg_fp={f"{R1}--1": "HONDA_CIVIC_BOSCH", f"{R1}--2": None})
  root = make_root(tmp_path, [f"{R1}--0", f"{R1}--1", f"{R1}--2"])
  p = FakeParams()
  s = go(p, root, tmp_path, reader)
  assert s["read"] == 1 and s["skipped"] == 2 and s["after"] == 100
  assert p.store["HondaCoastSamples"] == 100


def test_done_list_prevents_double_count(tmp_path, monkeypatch):
  reader = setup(monkeypatch, per_segment_samples=50)
  root = make_root(tmp_path, [f"{R1}--0", f"{R1}--1"])
  p = FakeParams()
  s1 = go(p, root, tmp_path, reader)
  assert s1["after"] == 100 and p.store["HondaCoastSamples"] == 100
  assert set(json.loads((tmp_path / "done.json").read_text())["done"]) == {f"{R1}--0", f"{R1}--1"}
  n = len(p.puts)
  s2 = go(p, root, tmp_path, reader)
  assert s2["read"] == 0 and s2["after"] == 100 and len(p.puts) == n
  make_root_extra = tmp_path / f"{R2}--0"
  make_root_extra.mkdir()
  (make_root_extra / "rlog.zst").write_bytes(b"")
  s3 = go(p, root, tmp_path, reader)
  assert s3["read"] == 1 and p.store["HondaCoastSamples"] == 150


def test_no_write_unless_samples_grew(tmp_path, monkeypatch):
  reader = setup(monkeypatch, per_segment_samples=0)
  root = make_root(tmp_path, [f"{R1}--0"])
  p = FakeParams(c0=0.1, c2=1e-4, samples=40)
  s = go(p, root, tmp_path, reader)
  assert s["read"] == 1 and s["after"] == 40 and s["written"] is False and p.puts == []


def test_dry_run_writes_nothing_and_writes_once_otherwise(tmp_path, monkeypatch):
  reader = setup(monkeypatch)
  root = make_root(tmp_path, [f"{R1}--0", f"{R1}--1", f"{R2}--0"])
  p = FakeParams()
  s = go(p, root, tmp_path, reader, dry_run=True)
  assert s["after"] == 300 and p.puts == [] and not (tmp_path / "done.json").exists()
  s = go(p, root, tmp_path, reader)
  assert [k for k, _ in p.puts] == ["HondaCoastC0", "HondaCoastC2", "HondaCoastSamples"] and p.store["HondaCoastSamples"] == 300


def test_segments_oldest_first_and_locked_skipped(tmp_path):
  root = make_root(tmp_path, [f"{R2}--0", f"{R1}--10", f"{R1}--2", f"{R1}--9"])
  (tmp_path / f"{R1}--9" / "rlog.lock").write_bytes(b"")
  assert [(r[0], r[1]) for r in cp_mod.list_segments(root)] == [(R1, 2), (R1, 10), (R2, 0)]


def test_fingerprint_flag_needs_dry_run(tmp_path, monkeypatch):
  reader = setup(monkeypatch)
  root = make_root(tmp_path, [f"{R1}--0"])
  s = go(None, root, tmp_path, reader, fingerprint=FP)
  assert s["status"] == "exit" and s["read"] == 0
