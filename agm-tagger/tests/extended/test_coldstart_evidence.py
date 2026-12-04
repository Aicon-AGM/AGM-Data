"""Cold-start output integrity and missing-evidence regression tests, without model weights."""
import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest
from PIL import Image

from agm_tagger.coldstart_io import validate_inputs, write_json_once
from agm_tagger.probe_regions import run


def script(name):
    path = Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


summary = script("summarize_coldstart_batch")
exporter = script("export_coldstart_evidence")


def test_input_ids_are_unique_and_evidence_is_write_once(tmp_path):
    row = {"number": 7, "filename": "0007.webp", "asset_id": "sha256:" + "a" * 64, "bytes": 17}
    assert validate_inputs([row]) == [row]
    for invalid in (dict(row, number=True), dict(row, filename="../bad.webp"), dict(row, asset_id="bad")):
        with pytest.raises(ValueError):
            validate_inputs([invalid])
    with pytest.raises(ValueError):
        validate_inputs([row, row])
    path = tmp_path / "result.json"
    write_json_once(path, [row])
    original = path.read_bytes()
    write_json_once(path, [row])
    with pytest.raises(FileExistsError):
        write_json_once(path, [])
    assert path.read_bytes() == original


def test_explicit_empty_queries_have_no_box_no_model(tmp_path):
    payload, files = run("OP-06", Image.new("RGB", (16, 16)), tmp_path, {},
                         {"phrases": [], "explicit_queries": True})
    assert payload["grounded_entities"] == []
    assert json.loads((tmp_path / files["queries"]).read_text())["status"] == "no_candidate_queries"
    assert (tmp_path / files["boxes"]).is_file()


def test_missing_measurements_and_one_unsupported_concept_still_require_review():
    ops = {op: {"status": "unavailable", "message": "no optical signal"} for op in ["OP-01", "OP-02", "OP-03"]}
    ops.update({"OP-07": {"payload": {"hands": []}}, "OP-11": {"payload": {}}})
    review = {"proposed_caption": "一位人物抬起手臂望向画面另一侧的物体。", "rejected": ["花"],
              "rewrite_check": {"requires_human": True, "status": "pending"}}
    rules = summary.check_rules(ops, {"caption_optical_structured": "光线较柔和。"}, {}, review)
    assert [rules[k]["status"] for k in ("C-01", "C-03", "C-04")] == ["缺少测量"] * 3
    assert rules["C-08"]["status"] == "BLOCK_TO_HUMAN"


def test_one_image_has_no_invented_neighbor():
    row = {"number": 1, "批内近邻": {}, "ops": {
        "OP-08": {"payload": {"ada_dinov2_vec": [1.0]}},
        "OP-09": {"payload": {"pos_free_style_vec": [1.0]}},
        "OP-10": {"payload": {"sscd_copy_vec": [1.0], "bg_scene_vec": [1.0]}},
    }}
    summary.nearby([row])
    assert row["批内近邻"] == {}


def test_export_keeps_individual_zoom_receipt_and_detects_corruption(tmp_path):
    for name in ["content", "enum", "enum_flip", "receipt", "zoom", "review"]:
        (tmp_path / f"{name}.json").write_text("{}")
    (tmp_path / "zoom.json").write_text('{"boxes":[{"visible":false}]}')
    for name in ("content", "enum", "enum_flip"):
        digest = hashlib.sha256((tmp_path / f"{name}.json").read_bytes()).hexdigest()
        (tmp_path / f"{name}.receipt.json").write_text(json.dumps({"output_sha256": digest}))
    zoom = tmp_path / "zoom"
    zoom.mkdir()
    answer = zoom / "box-000.json"
    answer.write_bytes(b'{"visible":false}')
    digest = hashlib.sha256(answer.read_bytes()).hexdigest()
    (zoom / "box-000.receipt.json").write_text(json.dumps({"output_sha256": digest}))
    with tarfile.open(fileobj=io.BytesIO(), mode="w") as archive:
        exporter.add_vlm(archive, tmp_path, "raw")
        assert "raw/vlm-zoom/box-000.receipt.json" in archive.getnames()
    answer.write_bytes(b'{"visible":true}')
    with tarfile.open(fileobj=io.BytesIO(), mode="w") as archive, pytest.raises(ValueError, match="integrity"):
        exporter.add_vlm(archive, tmp_path, "raw")
