"""OP-11 measurements on the two sides of the foreground boundary."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .optics import linear_xyz_lab, srgb_to_linear


def _rings(mask, radius):
    # Separable box sums calculate square dilation / erosion. Edge continuation
    # avoids measuring the frame border as though it were a foreground boundary.
    sums = mask.astype(np.int32)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius + 1, radius)
        padded = np.pad(sums, pad, mode="edge")
        cs = np.moveaxis(padded.cumsum(axis=axis, dtype=np.int32), axis, 0)
        width = 2 * radius + 1
        sums = np.moveaxis(cs[width:] - cs[:-width], 0, axis)
    return mask & (sums < width ** 2), (~mask) & (sums > 0)


def _cct(pixels):
    if len(pixels) < 16:
        return None
    xyz, lab = linear_xyz_lab(srgb_to_linear(pixels / 255.))
    eligible = (np.hypot(lab[:, 1], lab[:, 2]) <= 8) & (xyz[:, 1] >= .08) & (xyz[:, 1] <= .92)
    if eligible.sum() < max(16, .02 * len(pixels)):
        return None
    white = np.median(xyz[eligible], axis=0)
    x, y = (white / white.sum())[:2]
    if abs(.1858 - y) < 1e-5:
        return None
    n = (x - .3320) / (.1858 - y)
    cct = float(449 * n**3 + 3525 * n**2 + 6823.3 * n + 5520.33)
    return cct if 1800 <= cct <= 12000 else None


def _gradient(image, mask):
    # Compare donor-side gradients only, so the seam cannot manufacture a
    # shared gradient on both sides. Smooth within each region by quotient blur.
    def smooth(values):
        return np.asarray(Image.fromarray(values).filter(ImageFilter.GaussianBlur(3)), dtype=np.float32) / 255
    weights = smooth(mask.astype(np.uint8) * 255)
    luma = np.asarray(image.convert("L"))
    intensity = smooth(luma * mask) / np.maximum(weights, 1 / 255)
    gy, gx = np.gradient(intensity)
    return gx, gy, weights


def _angle(image, mask, ring):
    gx, gy, weights = _gradient(image, mask)
    keep = ring & (weights >= .75)
    if keep.sum() < 16:
        return None
    vx, vy = gx[keep], gy[keep]
    mean_mag = float(np.hypot(vx, vy).mean())
    mean = np.array([vx.mean(), vy.mean()])
    norm = np.linalg.norm(mean)
    if mean_mag < .002 or norm / mean_mag < .45:
        return None
    return mean / norm


def _noise_psd(luma, ring):
    # Only 8×8 windows fully contained in the 12-pixel ring. Mask-punched FFTs
    # would introduce the very contour that this measurement tries to exclude.
    side = 8
    if min(ring.shape) < side:
        return None
    eligible = np.lib.stride_tricks.sliding_window_view(ring, (side, side))[::4, ::4]
    rows, cols = np.nonzero(eligible.all(axis=(-2, -1)))
    if len(rows) < 4:
        return None
    indices = np.linspace(0, len(rows) - 1, min(256, len(rows)), dtype=int)
    windows = np.stack([luma[4*rows[i]:4*rows[i]+side, 4*cols[i]:4*cols[i]+side] for i in indices])
    windows -= windows.mean(axis=(1, 2), keepdims=True)
    taper = np.hanning(side)
    power = np.abs(np.fft.rfft2(windows * taper[:, None] * taper, axes=(-2, -1))) ** 2
    radius = np.hypot(np.fft.fftfreq(side)[:, None], np.fft.rfftfreq(side))
    # Absolute high-frequency power retains the distinction between clean and noisy.
    return np.array([power[:, (radius >= a) & (radius < b)].mean() / (taper @ taper)**2
                     for a, b in [(.25, .375), (.375, .5), (.5, .75)]])


_HARMONY_SCRIPT = """
import json, sys
from pathlib import Path
import cv2
import torch
sys.path.insert(0, sys.argv[1])
from predict_harmony_score import InharmonyLevelPredictor
predictor = InharmonyLevelPredictor(torch.device(sys.argv[3]), sys.argv[2])
value = predictor(cv2.imread(sys.argv[4]), cv2.imread(sys.argv[5], cv2.IMREAD_GRAYSCALE))
print(json.dumps({"bargainnet_harmony": float(value)}, allow_nan=False))
"""


def _harmony(image, mask, config, out):
    from .probe_features import _path
    repo = _path(config, "bargainnet_repo", directory=True).resolve()
    if not (repo / "predict_harmony_score.py").is_file():
        raise FileNotFoundError("missing official predict_harmony_score.py")
    checkpoint = _path(config, "bargainnet_checkpoint").resolve()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        rgb_path, mask_path = Path(tmp)/"rgb.png", Path(tmp)/"mask.png"
        image.save(rgb_path)
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        result = subprocess.run([config.get("bargainnet_python", sys.executable), "-c", _HARMONY_SCRIPT,
                                 str(repo), str(checkpoint), config.get("device", "cpu"),
                                 str(rgb_path.resolve()), str(mask_path.resolve())],
                                cwd=repo, capture_output=True, text=True, timeout=180)
        if result.returncode:
            raise RuntimeError(f"BargainNet failed: {result.stderr[-1200:]}")
        return json.loads(result.stdout.strip().splitlines()[-1])["bargainnet_harmony"]


def boundary(image, out, config, mask):
    if min(image.size) < 8:
        raise ValueError("OP-11 requires a frame of at least 8×8 pixels")
    inside, outside = _rings(mask, 12)
    rgb = np.asarray(image)
    in_cct, out_cct = (_cct(rgb[r]) for r in (inside, outside))
    a, b = _angle(image, mask, inside), _angle(image, ~mask, outside)
    luma = srgb_to_linear(np.asarray(image.convert("L"), dtype=np.float32)/255)
    p, q = (_noise_psd(luma, ring) for ring in (inside, outside))
    result = {
        "boundary_cct_jump": abs(in_cct - out_cct) if None not in (in_cct, out_cct) else None,
        "fg_bg_light_angle_diff": float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))) if a is not None and b is not None else None,
        "fg_bg_grain_psd_l1": float(abs(p - q).sum()) if p is not None and q is not None else None,
        "cutout_suspicion_score": None,
    }
    overlay = rgb.copy()
    for region, color in [(inside, (0, 200, 255)), (outside, (255, 160, 0))]:
        overlay[region] = .45 * overlay[region] + .55 * np.asarray(color)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(out / "boundary.webp", quality=90)
    artifacts = {"boundary_diff_webp": "boundary.webp"}
    if config.get("bargainnet_repo") or config.get("bargainnet_checkpoint"):
        harmony = _harmony(image, mask, config, out)
        (out / "harmony.json").write_text(json.dumps({"bargainnet_harmony": harmony},
                                                     allow_nan=False), encoding="utf-8")
        artifacts["harmony_json"] = "harmony.json"
    return result, artifacts
