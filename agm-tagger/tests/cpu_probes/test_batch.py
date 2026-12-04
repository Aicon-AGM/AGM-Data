import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from agm_tagger.models import L1OperatorOutput, ShardReceipt


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_cpu_probes.py"


def launch(images, results):
    return subprocess.run([sys.executable, str(SCRIPT), "--input", str(images), "--output", str(results)],
                          capture_output=True, text=True, timeout=45)


def test_real_cli_integrity_duplicate_and_abstention(tmp_path):
    images, results = tmp_path / "input", tmp_path / "results"
    images.mkdir()
    img = Image.fromarray(np.random.default_rng(1453).integers(80, 180, (128, 128), dtype="uint8"))
    img.save(images / "a.png")
    content = (images / "a.png").read_bytes()
    (images / "duplicate.png").write_bytes(content)
    (images / "broken.jpg").write_bytes(b"invalid")
    result = launch(images, results)
    assert result.returncode == 1, result.stderr
    assert json.loads(result.stdout) == {"total": 3, "ok": 2, "filtered": 0, "dlq": 1}
    receipt = ShardReceipt.model_validate_json((results / "receipt.json").read_bytes())
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = results / "manifest_sha256.json"
    assert digest(manifest) == receipt.output_sha256
    assert digest(results / "inputs.json") == receipt.input_sha256
    assert digest(results / "config.json") == receipt.config_sha256
    for name, expected in json.loads(manifest.read_bytes()).items():
        assert digest(results / name) == expected
    identifier = hashlib.sha256(content).hexdigest()
    rec = json.loads((results / "records" / identifier[:2] / identifier / "result.json").read_bytes())
    assert [L1OperatorOutput.model_validate(item).root.operator_id for item in rec["reports"]] == ["OP-01", "OP-02", "OP-03"]
    heads = subprocess.check_output(["git", "bundle", "list-heads", str(results / "pipeline_source.bundle")], text=True)
    assert receipt.pipeline_git_sha in heads
    assert launch(images, results).returncode != 0
    assert launch(images, images / "nested").returncode != 0
    assert (images / "a.png").read_bytes() == content


def test_resume_keeps_committed_image_and_verifies_its_checksum(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import run_cpu_probes as runner
    images, results = tmp_path / "input", tmp_path / "results"
    images.mkdir()
    for seed, name in enumerate(("a", "b")):
        image = np.random.default_rng(seed).integers(0, 255, (128, 128), dtype=np.uint8)
        Image.fromarray(image).save(images / f"{name}.png")
    original = runner.process_record
    calls = []
    def interrupted(path, *args):
        calls.append(path.name)
        if path.name == "b.png":
            raise KeyboardInterrupt
        return original(path, *args)
    monkeypatch.setattr(runner, "process_record", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.run_batch(images, results)
    assert not (results / "receipt.json").exists()
    record, = results.glob("records/*/*/result.json")
    original_record = record.read_bytes()
    record.write_bytes(b"{}")
    with pytest.raises(ValueError, match="checkpoint integrity"):
        runner.run_batch(images, results)
    record.write_bytes(original_record)
    data = (images / "b.png").read_bytes()
    (images / "b.png").write_bytes(b"new bytes")
    with pytest.raises(ValueError, match="resume mismatch"):
        runner.run_batch(images, results)
    (images / "b.png").write_bytes(data)
    def continued(path, *args):
        calls.append(path.name)
        return original(path, *args)
    monkeypatch.setattr(runner, "process_record", continued)
    assert runner.run_batch(images, results)["ok"] == 2
    assert calls == ["a.png", "b.png", "b.png"]
    assert record.read_bytes() == original_record


@pytest.mark.parametrize("layout", ["single", "nested", "flat"])
def test_op05_mask_through_cli(tmp_path, layout):
    frame = np.random.default_rng(63).integers(0, 255, (200, 300), dtype=np.uint8)
    photo_path = tmp_path / "photo.png"
    Image.fromarray(frame).save(photo_path)
    mask = np.zeros_like(frame)
    mask[60:160, 130:230] = 255
    if layout == "single":
        mask_path = tmp_path / "mask.png"
        mask_args = ["--foreground-mask", str(mask_path)]
    else:
        digest = hashlib.sha256(photo_path.read_bytes()).hexdigest()
        directory = tmp_path / "l1" / digest
        if layout == "nested":
            directory = directory / "OP-05"
        directory.mkdir(parents=True)
        mask_path = directory / "foreground.png"
        mask_args = ["--foreground-masks", str(tmp_path/"l1")]
    Image.fromarray(mask).save(mask_path)
    output = tmp_path / "out"
    subprocess.run([sys.executable, str(SCRIPT), "--input", str(photo_path), "--output", str(output),
                    *mask_args], check=True, timeout=30)
    info = json.loads(next(output.glob("records/*/*/result.json")).read_bytes())
    assert info["motion_sampling"]["selected_bounds_xyxy"] == [130, 60, 230, 160]
    assert json.loads((output / "inputs.json").read_bytes())[0]["foreground_sha256"] == hashlib.sha256(mask_path.read_bytes()).hexdigest()
