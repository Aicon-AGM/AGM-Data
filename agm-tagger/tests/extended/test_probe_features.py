import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from agm_tagger import probe_features as probes
from agm_tagger.models.probes import Op11, OCRWatermarkAndExif
from agm_tagger.probe_boundary import _rings


def sample(tmp):
    rgb = np.full((96, 128, 3), 128, np.uint8)
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[:, :64] = 255
    image = Image.fromarray(rgb)
    path = tmp / "mask.png"
    Image.fromarray(mask).save(path)
    return image, {"foreground": str(path)}


def test_native_boundary_and_evidence(tmp_path):
    image, inputs = sample(tmp_path)
    payload, artifacts = probes.run("OP-11", image, tmp_path, {}, inputs)
    report = Op11.model_validate({"operator_id": "OP-11", "operator_version": "test", "elapsed_ms": 1,
                                  "payload": payload, "artifact_uris": artifacts})
    assert report.payload.boundary_cct_jump == pytest.approx(0)
    assert report.payload.fg_bg_grain_psd_l1 == pytest.approx(0)
    assert report.payload.cutout_suspicion_score is None
    assert report.payload.fg_bg_light_angle_diff is None
    with Image.open(tmp_path / artifacts["boundary_diff_webp"]) as im:
        assert im.size == image.size and im.format == "WEBP"
    mask = probes.foreground(inputs, image.size)
    inside, outside = _rings(mask, 12)
    assert np.where(inside[0])[0].tolist() == list(range(52, 64))
    assert np.where(outside[-1])[0].tolist() == list(range(64, 76))


def test_saturated_reference_abstains_and_psd_detects_noise(tmp_path):
    image, inputs = sample(tmp_path)
    rgb = np.array(image)
    rgb[:, :64] = [255, 0, 0]
    rng = np.random.default_rng(41)
    rgb[:, 64:] = rng.integers(70, 185, (96, 64, 1), dtype=np.uint8)
    report, _ = probes.run("OP-11", Image.fromarray(rgb), tmp_path, {}, inputs)
    assert report["boundary_cct_jump"] is None
    assert report["fg_bg_grain_psd_l1"] > 0


@pytest.mark.parametrize("mask", [np.zeros((20, 20), np.uint8), np.ones((20, 20), np.uint8),
                                  np.full((20, 20), 198, np.uint8), np.eye(13, dtype=np.uint8)])
def test_invalid_or_unaligned_masks_fail(tmp_path, mask):
    p = tmp_path / "m.png"
    Image.fromarray(mask).save(p)
    with pytest.raises(ValueError):
        probes.foreground({"foreground": p}, (20, 20))


def test_vectors_and_coordinates_are_checked():
    a = np.array([3,4,0])
    assert np.linalg.norm(probes._unit(a, 3)) == pytest.approx(1)
    assert probes._bbox([[0, 0], [100, 40]], (200, 100)) == (0, 0, .5, .4)
    with pytest.raises(ValueError):
        probes._unit(a, 512)
    with pytest.raises(ValueError):
        probes._bbox([10, 10, 10, 10], (30, 30))


def test_original_exif_and_watermark_unknown(tmp_path, monkeypatch):
    image = Image.new("RGB", (40, 30))
    exif = Image.Exif()
    exif[0x013B] = "AGM camera test"
    path = tmp_path / "original.jpg"
    image.save(path, exif=exif)
    # Simulates only the OCR callback; metadata here comes from the original JPEG.
    detections = [{"text": "AGM watermark", "bbox_norm": (0, 0, 1, .2), "conf": .97}]
    monkeypatch.setattr(probes, "_ocr_boxes", lambda image, c: detections)
    cfg = {"watermark_patterns": ["^AGM watermark$"]}
    result, _ = probes.run("OP-12", image, tmp_path, cfg, {"image_path": path})
    checked = OCRWatermarkAndExif.model_validate(result)
    assert checked.raw_exif_dict["IFD0:Artist"] == "AGM camera test"
    assert checked.has_magazine_typography is None and checked.has_watermark is True
    result, _ = probes.run("OP-12", image, tmp_path, {}, {"image_path": path})
    assert result["has_watermark"] is None


def test_missing_model_does_not_generate_vectors(tmp_path):
    with pytest.raises(FileNotFoundError, match="model_dir"):
        probes.run("OP-08", Image.new("RGB", (32,32)), tmp_path,
                   {"model_dir": tmp_path / "missing"}, {})


def test_structure_index_not_the_mean_of_standardized_tokens(tmp_path, monkeypatch):
    values = np.random.default_rng(2).normal(size=(16, 16, 1024)).astype(np.float32)
    monkeypatch.setattr(probes, "_dinov2", lambda *args: (None, values))
    report, _ = probes.run("OP-08", Image.new("RGB", (48, 40)), tmp_path, {}, {})
    assert len(report["spatial_dino_vec"]) == 16 * 1024
    assert np.linalg.norm(report["ada_dinov2_vec"]) == pytest.approx(1)
    json.dumps(report, allow_nan=False)
