import io

import numpy as np
import pytest
from PIL import Image, ImageCms

from agm_tagger import optics


def png(rgb, **kwargs):
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "PNG", **kwargs)
    return out.getvalue()


def test_srgb_eotf_and_lab_d65():
    values = optics.srgb_to_linear(np.array([0, .04045, .5, 1.]))
    assert values.dtype == np.float32
    assert values == pytest.approx([0, 0.003130805, 0.21404114, 1], abs=1e-7)
    xyz, lab = optics.linear_xyz_lab(np.array([[1, 1, 1], [0, 0, 0]], dtype=np.float32))
    np.testing.assert_allclose(xyz[0], optics.D65, atol=1e-6)
    np.testing.assert_allclose(lab, [[100, 0, 0], [0, 0, 0]], atol=3e-4)


def test_monochrome_and_tonal_zones():
    gray = np.tile(np.arange(256, dtype=np.uint8), (128, 1))
    samples = optics.image_samples(png(gray))
    payload, overlays = optics.colorimetry(samples)
    assert payload["is_monochrome_hard"] and payload["cct_kelvin_est"] == pytest.approx(6504, abs=20)
    assert len(overlays["lab_heatmap_webp"]) > 0
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    rgb[:48, :, :] = [255, 222, 118]
    rgb[48:96, :, :] = [15, 22, 82]
    label, _ = optics.colorimetry(optics.image_samples(png(rgb)))
    assert not label["is_monochrome_hard"]
    assert label["highlight_lab_ab"][1] > 10 and label["shadow_lab_ab"][1] < -5


def test_physical_abstention_for_uniform_or_saturated_sources(tmp_path):
    red = np.zeros((64, 64, 3), dtype=np.uint8)
    red[..., 0] = 255
    suite = optics.run_image(png(red), tmp_path, tmp_path, "unit-1")
    assert suite["unavailable"].keys() == {"OP-02", "OP-03"}
    assert [r["operator_id"] for r in suite["reports"]] == ["OP-01"]
    report = suite["reports"][0]["payload"]
    assert report["is_monochrome_hard"] is False
    assert report["cct_kelvin_est"] is None and report["highlight_lab_ab"][0] > 0
    assert "OP-01" not in suite["partial_diagnostics"]


def test_off_center_foreground_window_and_grid(tmp_path):
    rng = np.random.default_rng(4)
    frame = np.full((430, 700), 100, dtype=np.uint8)
    frame[:128, :128] = rng.integers(0, 255, (128, 128), dtype=np.uint8)
    mask = np.zeros_like(frame)
    mask[:128, :128] = 255
    result = optics.run_image(png(frame), tmp_path, tmp_path, "test", Image.fromarray(mask))
    evidence = result["motion_sampling"]
    assert evidence["selected_foreground"]
    assert evidence["selected_bounds_xyxy"] == (0, 0, 128, 128)
    assert len(evidence["windows"]) == 10
    no_mask = optics.image_samples(png(frame))
    assert optics.directional_motion(no_mask)[0]["motion_class"] == "frozen_crisp"
    with pytest.raises(ValueError, match="dimensions"):
        optics.image_samples(png(frame), Image.fromarray(mask[:120, :120]))


def test_color_management_and_alpha():
    rgb = np.full((128, 160, 3), 128, np.uint8)
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    assert optics.image_samples(png(rgb, icc_profile=icc)).color_policy.startswith("embedded_icc")
    assert optics.image_samples(png(rgb)).color_policy == "untagged_assumed_srgb"
    with pytest.raises(optics.MeasurementUnavailable, match="ICC"):
        optics.image_samples(png(rgb, icc_profile=b"unreadable profile"))
    rgba = np.dstack((rgb, np.zeros(rgb.shape[:2], np.uint8)))
    with pytest.raises(optics.MeasurementUnavailable, match="transparent"):
        optics.image_samples(png(rgba))
    with pytest.raises(optics.MeasurementUnavailable, match="high-bit"):
        optics.image_samples(png(np.full((64, 64), 20000, np.uint16)))


def test_tone_measurements_use_linear_luma_and_native_texture():
    gray = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    gray[::2] = gray[::2, ::-1]
    report, _ = optics.tone_grain(optics.image_samples(png(gray)))
    assert report["luma_percentiles"]["p50"] == pytest.approx(.21405, abs=.001)
    assert report["chroma_luma_noise_ratio"] < 1e-5
    assert 0.08 <= report["grain_psd_peak"] <= 0.5


def test_crisp_repetitive_stripes_are_ambiguous_for_motion():
    _, x = np.mgrid[:256, :256]
    stripes = ((x // 4) % 2 * 100 + 55).astype(np.uint8)
    with pytest.raises(optics.MeasurementUnavailable, match="periodic texture"):
        optics.directional_motion(optics.image_samples(png(stripes)))


def test_file_type_and_image_dimensions():
    with pytest.raises(optics.MeasurementUnavailable, match="dimensions"):
        optics.image_samples(png(np.zeros((16,16), np.uint8)))
