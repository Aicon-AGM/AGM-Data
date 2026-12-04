import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image


def script(name):
    path = Path(__file__).resolve().parents[2] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_offline_verified_graph_can_be_reused_without_original_zip(tmp_path):
    prep = script("prepare_probe_models")
    bundle = tmp_path / "sdk.zip"
    data = b"fixture graph"
    with ZipFile(bundle, "w") as archive:
        archive.writestr("sdk/onnx/end2end.onnx", data)
    spec = {"path": bundle.name, "size": bundle.stat().st_size, "sha256": prep.digest(bundle),
            "members": [{"path": "pose.onnx", "sha256": hashlib.sha256(data).hexdigest()}]}
    prep.prepare(spec, tmp_path, fetch=False)
    bundle.unlink()
    prep.prepare(spec, tmp_path, fetch=False)
    model = tmp_path / "pose.onnx"
    model.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="mismatch"):
        prep.prepare(spec, tmp_path, fetch=False)
    assert model.read_bytes() == b"corrupt"


def test_prior_foreground_selection_is_by_input_bytes(tmp_path):
    run = script("run_image_probes")
    inputs = tmp_path / "arbitrary names"
    inputs.mkdir()
    missing = inputs / "no mask.png"
    present = inputs / "stripes.png"
    Image.new("RGB", (96, 128), "black").save(missing)
    Image.new("RGB", (96, 128), "grey").save(present)
    prior = tmp_path / "previous"
    folder = prior / run.digest(present) / "OP-05"
    folder.mkdir(parents=True)
    fg = Image.new("L", (96, 128), 0)
    fg.paste(255, (8, 8, 80, 96))
    fg.save(folder / "foreground.png")
    config = tmp_path / "config.json"
    config.write_text('{"OP-11":{}}')
    out = tmp_path / "outputs"
    ret = run.main(["--image", str(inputs), "--out", str(out), "--config", str(config),
                    "--foreground-masks", str(prior), "--ops", "OP-11"])
    assert ret == 1
    manifest = json.loads((out / "manifest.json").read_text())
    assert not manifest["errors"]
    by_name = {row["filename"]: row for row in manifest["assets"]}
    failed = by_name[missing.name]
    assert "missing OP-05 foreground" in failed["operators"]["OP-11"]["message"]
    assert failed["foreground_sha256"] is None
    row = by_name[present.name]
    assert row["operators"]["OP-11"]["status"] == "ok"
    assert row["foreground_sha256"] == run.digest(folder / "foreground.png")
