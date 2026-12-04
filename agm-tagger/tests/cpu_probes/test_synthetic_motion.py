"""Known image-space kernels. This comparison does not establish photographic intent."""

import numpy as np
import pytest

from agm_tagger import optics


def readings(seed):
    size = 256
    noise = np.random.default_rng(seed).uniform(.15, .85, (size, size)).astype(np.float32)
    fy, fx = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing="ij")
    theta = np.deg2rad(15)
    # Equal radial second moments: L²/12 for a line, 2*sigma² for isotropic Gaussian.
    sigma = 15 / np.sqrt(24)
    transfers = [np.sinc(15 * (fx * np.cos(theta) + fy * np.sin(theta))),
                 np.exp(-2 * np.pi**2 * sigma**2 * (fx**2 + fy**2))]
    result = []
    for transfer in transfers:
        y = np.fft.ifft2(np.fft.fft2(noise) * transfer).real.clip(0, 1)
        rgb = np.repeat(y.astype(np.float32)[..., None], 3, axis=-1)
        sample = optics.Samples(rgb, rgb, (size, size), (0, 0, size, size), "synthetic_linear")
        result.append(optics.directional_motion(sample)[0])
    return result


@pytest.mark.parametrize("seed", range(20))
def test_motion_and_defocus_on_matched_isotropic_textures(seed):
    moving, defocused = readings(seed)
    assert moving["motion_class"] == "directional_shutter_drag"
    error_deg = abs((moving["dominant_blur_angle_deg"] - 15 + 90) % 180 - 90)
    assert error_deg < 10
    assert defocused["motion_class"] == "unintentional_defocus"
