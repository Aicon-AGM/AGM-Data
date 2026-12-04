"""Pre-registered paired motion/defocus intervention on twenty numbered real photos."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from agm_tagger import optics


IDS = (*range(1, 9), 11, 12, *range(14, 24))
HELDOUT_IDS = tuple(range(101, 121))
TARGETS = ("directional_shutter_drag", "unintentional_defocus")


def interventions(y):
    # Padding avoids wrapping opposite image borders together during convolution.
    margin = 32
    padded = np.pad(y, margin, mode="reflect")
    fy, fx = np.meshgrid(np.fft.fftfreq(padded.shape[0]), np.fft.fftfreq(padded.shape[1]), indexing="ij")
    theta = np.deg2rad(15.0)
    spectrum = np.fft.fft2(padded)
    line = np.sinc(15 * (fx * np.cos(theta) + fy * np.sin(theta)))
    gaussian = np.exp(-2 * np.pi**2 * (15**2 / 24) * (fx**2 + fy**2))
    return [np.fft.ifft2(spectrum * h).real[margin:-margin, margin:-margin].clip(0, 1).astype(np.float32)
            for h in (line, gaussian)]


def predict(y):
    rgb = np.repeat(y[..., None], 3, axis=-1)
    h, w = y.shape
    half = min(w, h, 512) // 2
    x1, y1, x2, y2 = w//2-half, h//2-half, w//2+half, h//2+half
    def window(box):
        x0, y0, x1, y1 = box
        return y[y0:y1, x0:x1]
    windows = optics._motion_windows((w, h), window)
    samples = optics.Samples(rgb, rgb[y1:y2, x1:x2], (w, h), (x1, y1, x2, y2), "derived_linear_luma", windows)
    try:
        return optics.directional_motion(samples)[0]
    except optics.MeasurementUnavailable as err:
        return {"motion_class": None, "unavailable": str(err)}


def evaluate(archive, output, heldout=False):
    cases, truths = {}, {}
    with zipfile.ZipFile(archive) as z:
        for i in HELDOUT_IDS if heldout else IDS:
            matching = [n for n in z.namelist() if Path(n).stem == f"{i:03d}" and
                        Path(n).suffix.lower() in {".jpg", ".jpeg", ".webp", ".png"}]
            if len(matching) != 1:
                raise ValueError(f"expected exactly one supported image for {i:03d}, found {matching}")
            name = matching[0]
            original = z.read(name)
            rgb = optics.image_samples(original).full_sample
            y = np.einsum("...i,i->...", rgb, optics.RGB_TO_XYZ[1])
            for expected, view in zip(TARGETS, interventions(y), strict=True):
                token = hashlib.sha256(view.tobytes()).hexdigest()
                if token in cases:
                    raise ValueError("duplicate intervention")
                cases[token] = view
                truths[token] = (name, hashlib.sha256(original).hexdigest(), expected)
    # Archive order, filenames and intervention labels cannot influence the decision.
    predictions = {token: predict(cases[token]) for token in sorted(cases)}
    rows, hits = [], dict.fromkeys(TARGETS, 0)
    for token in sorted(truths, key=truths.get):
        name, digest, expected = truths[token]
        estimate = predictions[token]
        hit = estimate["motion_class"] == expected
        hits[expected] += int(hit)
        rows.append(dict(source=name, source_sha256=digest, intervention_sha256=token,
                         expected=expected, correct=hit, estimate=estimate))
    n = len(rows)
    assert n == 40
    score = sum(hits.values()) / n
    measurement = {
        "scope": "OP-02 only, interventions on real photographic content with known added kernels",
        "optics_source_sha256": hashlib.sha256(Path(optics.__file__).read_bytes()).hexdigest(),
        "units": "linear luminance; longest sampled image dimension 768 pixels; production multiwindow in intervention pixel space",
        "selection": "held out 101-120" if heldout else "historical 20",
        "psf": "uniform 15-pixel line along 15 degrees and isotropic Gaussian sigma = 15 / sqrt(24) px",
        "preregistered_gate": "at least 38 correct of 40, abstentions count as incorrect",
        "correct_by_class_out_of_20": hits, "n": n, "accuracy": score, "met_95pct": score >= 0.95,
        "rows": rows,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(measurement, stream, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(hits, f"{sum(hits.values())}/{n}, gate =", score >= 0.95)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--heldout", action="store_true", help="use the preselected 101-120 IDs")
    cli = parser.parse_args()
    evaluate(cli.archive, cli.output, cli.heldout)
