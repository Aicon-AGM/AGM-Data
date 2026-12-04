"""Three local CPU probes for rendered, color-managed photographic evidence."""

import hashlib
import io
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps

from .models import L1OperatorOutput


RGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
OPERATORS = ("OP-01", "OP-02", "OP-03")
MAX_INPUT_BYTES = 128 * 1024 * 1024
MAX_INPUT_PIXELS = 48_000_000


class MeasurementUnavailable(ValueError):
    """Input does not support this measurement; do not fill a required numeric field."""

    def __init__(self, message, partial=None, overlays=None):
        super().__init__(message)
        self.partial = partial
        self.overlays = overlays or {}


class InvalidForeground(ValueError):
    """The upstream mask is incompatible with this asset."""


@dataclass
class Samples:
    full_sample: np.ndarray
    native_patch: np.ndarray
    image_size: tuple[int, int]
    native_bounds: tuple[int, int, int, int]
    color_policy: str
    motion_windows: tuple = ()


@dataclass
class MotionWindow:
    bounds: tuple[int, int, int, int]
    y: np.ndarray
    foreground: bool


def _motion_windows(size, crop_luma, foreground_mask=None):
    """Keep each FFT at original pixel scale after EXIF orientation."""
    w, h = size
    side = min(256, w, h)
    def starts(limit):
        return sorted({0, limit // 2, limit})
    boxes = {(x, y, x + side, y + side): False
             for y in starts(h - side) for x in starts(w - side)}
    if foreground_mask is not None:
        if foreground_mask.size != size or foreground_mask.mode not in ('L', '1'):
            raise InvalidForeground("foreground mask must be single-channel and match displayed image dimensions")
        # OP-05 writes a binary mask. Check before interpreting nonzero values as foreground.
        colors = foreground_mask.getcolors(2)
        if not colors or not {value for _, value in colors}.issubset({0, 1, 255}):
            raise InvalidForeground("foreground mask must contain binary foreground/background pixels")
        box = foreground_mask.getbbox()
        if box:
            left, top, right, bottom = box
            length = min(side, right - left, bottom - top)
            if length >= 32:
                # Choose the densest candidate square inside the bounding box. The
                # box centre alone can fall between people or inside a hollow pose.
                candidates = [(left + x, top + y, left + x + length, top + y + length)
                              for y in starts(bottom - top - length) for x in starts(right - left - length)]
                best = max(candidates, key=lambda b: np.count_nonzero(np.asarray(foreground_mask.crop(b))))
                if np.count_nonzero(np.asarray(foreground_mask.crop(best))) >= length**2 / 2:
                    boxes[best] = True
    return tuple(MotionWindow(box, crop_luma(box), fg) for box, fg in boxes.items())


def srgb_to_linear(encoded: np.ndarray) -> np.ndarray:
    srgb = np.asarray(encoded, dtype=np.float32)
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_xyz_lab(linear: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.einsum("...i,ji->...j", linear, RGB_TO_XYZ)
    ratio = xyz / D65
    delta = np.float32(6 / 29)
    f = np.where(ratio > delta ** 3, np.cbrt(ratio), ratio / (3 * delta ** 2) + 4 / 29)
    lab = np.stack((116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                    200 * (f[..., 1] - f[..., 2])), axis=-1)
    return xyz, lab


def _display_rgb(image: Image.Image) -> tuple[Image.Image, str]:
    if image.format not in {"JPEG", "PNG", "WEBP", "TIFF", "BMP"} or getattr(image, "n_frames", 1) != 1:
        raise MeasurementUnavailable("only single-frame rendered images are supported")
    if min(image.size) < 32 or image.width * image.height > MAX_INPUT_PIXELS:
        raise MeasurementUnavailable("image dimensions outside diagnostic limits")
    if image.mode not in {"RGB", "L", "RGBA", "LA", "CMYK", "P"}:
        raise MeasurementUnavailable("8-bit rendered samples are required")
    if image.format == "TIFF" and max(np.atleast_1d(image.tag_v2.get(258, 8))) > 8:
        raise MeasurementUnavailable("high-bit-depth TIFF needs a separate color pipeline")
    icc = image.info.get("icc_profile")
    gamma = image.info.get("gamma")
    chromaticity = image.info.get("chromaticity")
    if not icc and "srgb" not in image.info:
        if gamma is not None and abs(gamma - 0.45455) > 0.001:
            raise MeasurementUnavailable("unsupported PNG transfer function without ICC")
        if chromaticity and not np.allclose(chromaticity, [.3127,.329,.64,.33,.30,.60,.15,.06], atol=.002):
            raise MeasurementUnavailable("unsupported PNG primaries without ICC")
        exif_color = image.getexif().get_ifd(0x8769).get(0xA001)
        if exif_color not in (None, 1) or image.mode == "CMYK":
            raise MeasurementUnavailable("non-sRGB color space needs a valid ICC profile")
    display = ImageOps.exif_transpose(image)
    if "A" in display.getbands() or "transparency" in display.info:
        rgba = display.convert("RGBA")
        if rgba.getchannel("A").getextrema() != (255, 255):
            raise MeasurementUnavailable("transparent pixels require a known compositing background")
        display = display.convert("L" if display.mode == "LA" else "RGB")
    if display.mode == "P":
        display = display.convert("RGB")
    if icc:
        try:
            rendered = ImageCms.profileToProfile(display, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                                 ImageCms.createProfile("sRGB"), renderingIntent=1, outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError) as exc:
            raise MeasurementUnavailable("unreadable or incompatible ICC profile") from exc
        return rendered, "embedded_icc_to_srgb_relative_colorimetric"
    return display.convert("RGB"), "tagged_srgb" if "srgb" in image.info else "untagged_assumed_srgb"


def image_samples(data: bytes, foreground_mask=None) -> Samples:
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) > 24 and data[24] > 8:
        raise MeasurementUnavailable("high-bit-depth PNG needs a separate color pipeline")
    with Image.open(io.BytesIO(data)) as image:
        rgb, policy = _display_rgb(image)
    w, h = rgb.size
    half = min(w, h, 512) // 2
    bounds = (w // 2 - half, h // 2 - half, w // 2 + half, h // 2 + half)
    # Nearest samples retain observed colors; avoid non-linear gamma-space averaging.
    scale = min(1.0, 768 / max(w, h))
    small = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.NEAREST)
    def linear(im):
        return srgb_to_linear(np.asarray(im, dtype=np.float32) / 255.0)
    windows = _motion_windows((w, h), lambda b: _luma(linear(rgb.crop(b))), foreground_mask)
    return Samples(linear(small), linear(rgb.crop(bounds)), (w, h), bounds, policy, windows)


def _webp(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image.astype(np.uint8)).save(buffer, "WEBP", lossless=True, method=3)
    return buffer.getvalue()


def colorimetry(samples: Samples):
    xyz, lab = linear_xyz_lab(samples.full_sample)
    y = xyz[..., 1]
    c = np.hypot(lab[..., 1], lab[..., 2])
    low, high = np.quantile(y, [0.15, 0.85])
    # Include equal boundary values, even for flat or bimodal patches.
    def ab(mask):
        if not np.any(mask):
            raise MeasurementUnavailable("empty midtone stratum in the rendered image")
        return lab[mask, 1:].mean(axis=0, dtype=np.float64).tolist()
    heat = np.stack((128 + 2 * lab[..., 1], lab[..., 0] * 2.55, 128 + 2 * lab[..., 2]), axis=-1)
    overlays = {"lab_heatmap_webp": _webp(np.clip(heat, 0, 255))}
    p95 = float(np.percentile(c, 95))
    cstd = float(np.std(c, dtype=np.float64))
    observed = dict(highlight_lab_ab=ab(y >= high), midtone_lab_ab=ab((y >= low) & (y <= high)),
                    shadow_lab_ab=ab(y <= low), chroma_std=cstd, chroma_p95=p95,
                    is_monochrome_hard=cstd < 3.5 and p95 < 4.0)
    eligible = (c <= 8.0) & (y >= 0.08) & (y <= 0.92)
    if np.count_nonzero(eligible) < max(16, math.ceil(0.02 * y.size)):
        return {**observed, "cct_kelvin_est": None}, overlays
    white = np.median(xyz[eligible], axis=0)
    x, yy = (white / white.sum())[:2]
    n = (x - 0.3320) / (0.1858 - yy)
    cct = float(449 * n**3 + 3525 * n**2 + 6823.3 * n + 5520.33)
    return {**observed, "cct_kelvin_est": cct if 1800 <= cct <= 12000 else None}, overlays


def _luma(rgb):
    return np.einsum("...i,i->...", rgb, RGB_TO_XYZ[1])


def _spectrum(y):
    h, w = y.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    centered = (y - y.mean(dtype=np.float64)) * window
    power = np.abs(np.fft.fft2(centered)) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing="ij")
    return power, np.hypot(fx, fy), np.arctan2(fy, fx)


def _lap_variance(y):
    if min(y.shape) < 3:
        raise MeasurementUnavailable("full-frame sample too narrow to evaluate Laplacian variance")
    lap = -4 * y[1:-1, 1:-1] + y[2:, 1:-1] + y[:-2, 1:-1] + y[1:-1, 2:] + y[1:-1, :-2]
    return float(np.var(lap, dtype=np.float64))


@lru_cache(maxsize=12)
def _frequency_grid(shape):
    fy, fx = np.meshgrid(np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1]), indexing="ij")
    radius = np.hypot(fx, fy)
    angle = np.arctan2(fy, fx)
    return radius, np.exp(2j * angle), (np.mod(angle, np.pi) * (8 / np.pi)).astype(int) % 8


def _measure_window(y):
    centered = (y - y.mean(dtype=np.float64)) * np.outer(np.hanning(y.shape[0]), np.hanning(y.shape[1]))
    power = np.abs(np.fft.fft2(centered)) ** 2
    radius, phase, sector = _frequency_grid(y.shape)
    band = (radius >= 0.06) & (radius <= 0.40)
    in_band = power[band]
    energy_sum = in_band.sum()
    if energy_sum < 1e-7:
        raise MeasurementUnavailable("too little native-resolution texture to diagnose motion")
    # A coherent grating puts much of its energy in one conjugate peak pair.
    # A broad, low-frequency lobe produced by defocus need not have such a pair.
    iy, ix = np.unravel_index(np.argmax(np.where(band, power, 0)), y.shape)
    dy, dx = np.mgrid[-1:2, -1:2]
    pair = {((sign * iy + int(v)) % y.shape[0], (sign * ix + int(u)) % y.shape[1])
            for sign in (-1, 1) for v, u in zip(dy.flat, dx.flat)}
    peak_share = sum(power[i, j] for i, j in pair if band[i, j]) / energy_sum
    if peak_share > 0.55:
        raise MeasurementUnavailable("isolated spectral peak pair suggests periodic texture")
    # Average second-angle moments over radial rings so low frequencies do not dominate.
    directional = []
    for lo, hi in zip((0.06, 0.10, 0.16, 0.24), (0.10, 0.16, 0.24, 0.40)):
        ring = (radius >= lo) & (radius < hi)
        energy = power[ring].sum()
        if energy > 1e-8 * energy_sum:
            directional.append((power[ring] * phase[ring]).sum() / energy)
    if not directional:
        raise MeasurementUnavailable("no usable directional frequency bands")
    moment = np.mean(directional)
    anisotropy = min(1.0, float(abs(moment)))
    blur_angle = float((np.degrees(np.angle(moment)) / 2 + 90) % 180) % 180.0
    lap_var = _lap_variance(y)
    gy, gx = np.gradient(y)
    gradient_energy = float(np.mean(gx * gx + gy * gy))
    if lap_var < 1e-14 or gradient_energy < 1e-14:
        raise MeasurementUnavailable("no resolvable edge scale in the native crop")
    # Characteristic edge scale in native pixels, a gradient/Laplacian moment ratio.
    edge_scale = math.sqrt(gradient_energy / lap_var)
    # For line blur, detail may survive only perpendicular to the blur axis.
    # Defocus needs strong attenuation in *every* populated angular sector.
    def sector_means(band):
        sums = np.bincount(sector[band], weights=power[band], minlength=8)
        return sums / np.bincount(sector[band], minlength=8).clip(1)
    high = sector_means((radius >= 0.23) & (radius < 0.40))
    mid = sector_means((radius >= 0.06) & (radius < 0.13))
    populated = mid > 1e-8 * mid.max()
    if not np.any(populated):
        raise MeasurementUnavailable("no middle-band support to diagnose attenuation")
    max_ratio = float(np.max(high[populated] / mid[populated]))
    if max_ratio < 0.001 and edge_scale >= 1.0:
        label = "unintentional_defocus"
    elif anisotropy >= 0.45:
        label = "directional_shutter_drag"
    elif anisotropy >= 0.23:
        label = "subtle_kinetic_edge"
    else:
        label = "frozen_crisp"
    return dict(motion_anisotropy_score=anisotropy, dominant_blur_angle_deg=blur_angle,
                blur_length_px=edge_scale, motion_class=label), power, gradient_energy


def directional_motion(samples: Samples, diagnostics=None):
    windows = samples.motion_windows or (MotionWindow(samples.native_bounds, _luma(samples.native_patch), False),)
    votes, reasons, details = [], [], []
    for win in windows:
        info = {"bounds_xyxy": win.bounds, "foreground": win.foreground}
        details.append(info)
        try:
            payload, power, energy = _measure_window(win.y)
        except MeasurementUnavailable as exc:
            info["unavailable"] = str(exc)
            reasons.append(str(exc))
            continue
        info["motion_class"] = payload["motion_class"]
        votes.append((win, payload, power, energy))
    if diagnostics is not None:
        diagnostics["windows"] = details
    if not votes:
        raise MeasurementUnavailable("; ".join(dict.fromkeys(reasons)))
    # Prefer a textured foreground measurement. Otherwise take the plurality
    # of usable windows; break ties by the amount of resolved edge evidence.
    counts = {}
    for _, payload, _, _ in votes:
        key = payload["motion_class"]
        counts[key] = counts.get(key, 0) + 1
    win, payload, power, _ = max(votes, key=lambda v: (v[0].foreground, counts[v[1]["motion_class"]], v[3]))
    if diagnostics is not None:
        diagnostics["selected_bounds_xyxy"] = win.bounds
        diagnostics["selected_foreground"] = win.foreground
    preview = np.log1p(np.fft.fftshift(power))
    peak = max(float(np.percentile(preview, 99.7)), 1e-12)
    return {**payload, "global_lap_var": _lap_variance(_luma(samples.full_sample))}, {
        "fft_preview_webp": _webp(np.clip(preview * (255 / peak), 0, 255))}


def _binomial_blur(values):
    pad = np.pad(values, [(1, 1), (1, 1)] + [(0, 0)] * (values.ndim - 2), mode="reflect")
    horizontal = (pad[:, 2:] + 2 * pad[:, 1:-1] + pad[:, :-2]) / 4
    return (horizontal[2:] + 2 * horizontal[1:-1] + horizontal[:-2]) / 4


def tone_grain(samples: Samples):
    y = _luma(samples.full_sample)
    values = np.quantile(y, [0.02, 0.10, 0.50, 0.90, 0.98]).clip(0, 1)
    rgb = samples.native_patch
    local_y = _luma(rgb)
    channel_residual = rgb - _binomial_blur(rgb)
    luminance_residual = _luma(channel_residual)
    luma_power = float(np.mean(luminance_residual ** 2, dtype=np.float64))
    if luma_power < 1e-14:
        raise MeasurementUnavailable("insufficient residual luminance power to measure a PSD peak and noise ratio")
    chroma_power = float(np.mean((channel_residual - luminance_residual[..., None]) ** 2, dtype=np.float64))
    spectrum, radius, _ = _spectrum(luminance_residual)
    edges = np.linspace(0.08, 0.50, 17)
    total, _ = np.histogram(radius, edges, weights=spectrum)
    counts, _ = np.histogram(radius, edges)
    i = int(np.argmax(total / counts.clip(1)))
    peak_freq = float((edges[i] + edges[i + 1]) / 2)
    bright = local_y >= max(0.45, float(np.percentile(local_y, 95)))
    ring = _binomial_blur(_binomial_blur(bright.astype(np.float32))) * (~bright)
    red_excess = np.maximum(0.0, rgb[..., 0] - (rgb[..., 1] + rgb[..., 2]) / 2)
    return dict(luma_percentiles=dict(zip(("p02", "p10", "p50", "p90", "p98"), values.tolist(), strict=True)),
                shadow_crush_ratio=float(np.mean(y <= srgb_to_linear(1 / 255))),
                highlight_clip_ratio=float(np.mean(y >= srgb_to_linear(254 / 255))),
                grain_psd_peak=peak_freq, chroma_luma_noise_ratio=math.sqrt(chroma_power / luma_power),
                halation_score=float(np.mean(red_excess * ring))), {}


def run_image(data: bytes, stage: Path, final: Path, operator_version: str, foreground_mask=None) -> dict:
    """Write artifacts into a private staging dir; embed their *published* URIs."""
    digest = hashlib.sha256(data).hexdigest()
    if len(data) > MAX_INPUT_BYTES:
        raise MeasurementUnavailable("input exceeds the byte limit")
    try:
        samples = image_samples(data, foreground_mask)
    except (MeasurementUnavailable, InvalidForeground):
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise MeasurementUnavailable(f"unreadable image ({type(exc).__name__})") from exc
    reports, unavailable, partial, motion_sampling = [], {}, {}, {}
    for op, measure in zip(OPERATORS, (colorimetry, directional_motion, tone_grain), strict=True):
        start = time.perf_counter()
        try:
            payload, overlays = measure(samples, motion_sampling) if op == "OP-02" else measure(samples)
        except MeasurementUnavailable as exc:
            unavailable[op] = str(exc)
            if exc.partial is None:
                continue
            payload, overlays = exc.partial, exc.overlays
        uris = {}
        for name, blob in overlays.items():
            # The containing directory is already keyed by the full content hash.
            filename = name.removesuffix("_webp") + ".webp"
            (stage / filename).write_bytes(blob)
            uris[name] = (final / filename).as_uri()
        if op in unavailable:
            partial[op] = {"measured": payload, "artifact_uris": uris}
            continue
        record = L1OperatorOutput.model_validate(dict(
            operator_id=op, operator_version=operator_version, elapsed_ms=round(1000 * (time.perf_counter() - start)),
            payload=payload, artifact_uris=uris,
        ))
        reports.append(record.model_dump(mode="json"))
    w, h = samples.image_size
    box = [v / scale for v, scale in zip(samples.native_bounds, (w, h, w, h), strict=True)]
    return dict(asset_id=f"sha256:{digest}", image_size=samples.image_size, native_crop_bbox_norm=box,
                color_policy=samples.color_policy, reports=reports, unavailable=unavailable,
                partial_diagnostics=partial, motion_sampling=motion_sampling)
