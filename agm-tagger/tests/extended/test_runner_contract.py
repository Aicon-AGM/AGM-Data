import json
import sys
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from agm_tagger.models.assets import MediaMeta, OpticalPhysics

spec = importlib.util.spec_from_file_location("run_image_probes", Path(__file__).resolve().parents[2] / "scripts/run_image_probes.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.mark.parametrize(("mm", "expected"), [(23, "ultra_wide(<24)"), (24, "wide(24-35)"),
    (35, "standard(35-70)"), (60, "standard(35-70)"), (70, "portrait_tele(70-105)"), (105, "compressed_tele(>=105)")])
def test_focal_boundaries(mm, expected):
    assert OpticalPhysics(focal_equiv_mm=mm).focal_bucket == expected


def test_legacy_aspect_bucket_recomputed():
    meta = MediaMeta(width=2281, height=3096, megapixels=7.06, aspect_bucket="2281:3096", uri_original="a")
    assert meta.aspect_bucket == "3:4"
    assert meta.aspect_ratio_relative_error == pytest.approx(2281/3096 / .75 - 1)


def test_runner_keeps_valid_output_and_reports_failure(tmp_path, monkeypatch):
    def example(op, image, stage, config, inputs):
        if op == "OP-06":
            assert inputs["phrases"] == ["hat"]
            return {"grounded_entities": []}, {}
        raise RuntimeError("missing backend")
    monkeypatch.setitem(sys.modules, "agm_tagger.probe_regions", SimpleNamespace(run=example))
    image = tmp_path / "image.png"
    Image.new("RGB", (16, 16)).save(image)
    cfg = tmp_path / "config.json"
    cfg.write_text("{}")
    out = tmp_path / "output"
    args = ["--image", str(image), "--out", str(out), "--config", str(cfg), "--ops", "OP-04", "OP-06", "--phrase", "hat"]
    assert runner.main(args) == 1
    record = json.loads((out / "manifest.json").read_text())["assets"][0]["operators"]
    assert record["OP-04"]["message"] == "missing backend"
    assert (out / record["OP-06"]["report"]).is_file()
    with pytest.raises(SystemExit):
        runner.main(args)
