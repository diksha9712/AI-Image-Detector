"""Texture / statistics branch - color, sharpness and DCT-statistics cues."""
import numpy as np
import cv2
from scipy.fft import dctn

from .common import sigmoid_score, center_crop, make_signal

_BENFORD_P = np.log10(1.0 + 1.0 / np.arange(1, 10))


def _benford_divergence(gray):
    """Chi-square divergence of first-digit distribution of block-DCT AC coefficients
    from Benford's law. Natural images conform closely; many generators do not."""
    g = gray.astype(np.float32)
    h, w = g.shape
    H, W = (h // 8) * 8, (w // 8) * 8
    if H < 64 or W < 64:
        return None
    blocks = (g[:H, :W]
              .reshape(H // 8, 8, W // 8, 8)
              .transpose(0, 2, 1, 3)
              .reshape(-1, 8, 8))
    if blocks.shape[0] > 12_000:
        blocks = blocks[:: blocks.shape[0] // 12_000]
    coeffs = dctn(blocks, axes=(1, 2), norm="ortho")
    mag = np.abs(coeffs)
    mag[:, 0, 0] = 0.0                      # drop DC
    vals = mag[mag >= 1.0]
    if vals.size < 5_000:
        return None
    digits = (vals / 10.0 ** np.floor(np.log10(vals))).astype(int)
    digits = np.clip(digits, 1, 9)
    obs = np.bincount(digits, minlength=10)[1:10].astype(np.float64)
    obs /= obs.sum()
    return float(((obs - _BENFORD_P) ** 2 / _BENFORD_P).sum())


def analyze(bgr):
    crop = center_crop(bgr, 1024)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    signals = []

    # --- Benford's law on DCT coefficients -------------------------------------------
    chi2 = _benford_divergence(gray)
    if chi2 is not None:
        benford_score = sigmoid_score(chi2, center=0.035, scale=0.012)
        signals.append(make_signal(
            "benford", "Benford's law (DCT statistics)", "Statistical",
            benford_score,
            {"chi_square_divergence": round(chi2, 4), "natural_typical": "< 0.02"},
            f"First-digit distribution of DCT coefficients diverges from Benford's law "
            f"by χ² = {chi2:.3f}. "
            + ("Natural photographs follow Benford's law closely; this deviation hints "
               "at a synthetic pixel-statistics pipeline - though strong JPEG "
               "compression also causes deviations, so this cue carries little weight."
               if benford_score >= 0.6 else
               "This is the close conformance expected of natural images."),
            weight_hint=0.35,
        ))

    # --- color saturation ------------------------------------------------------------
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255.0
    mean_sat = float(sat.mean())
    hi_sat_frac = float((sat > 0.85).mean())
    sat_score = 0.9 * sigmoid_score(hi_sat_frac, center=0.16, scale=0.05)
    signals.append(make_signal(
        "saturation", "Color saturation profile", "Statistical",
        sat_score,
        {"mean_saturation": round(mean_sat, 3),
         "highly_saturated_fraction": round(hi_sat_frac, 3)},
        f"{hi_sat_frac * 100:.0f}% of pixels are highly saturated (mean saturation "
        f"{mean_sat:.2f}). "
        + ("AI generators frequently push colors into vivid, hyper-saturated territory."
           if sat_score >= 0.6 else
           "The color distribution is within the range of ordinary photographs."),
        weight_hint=0.5,
    ))

    # --- edge / sharpness structure ----------------------------------------------------
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 100, 200)
    edge_density = float((edges > 0).mean())
    # Only the "waxy render" extreme is an AI cue: strong global softness with few edges.
    soft_score = 0.75 * sigmoid_score(lap_var, center=45.0, scale=-18.0) \
        * sigmoid_score(edge_density, center=0.03, scale=-0.012)
    signals.append(make_signal(
        "sharpness", "Detail sharpness", "Statistical",
        soft_score,
        {"laplacian_variance": round(lap_var, 1),
         "edge_density": round(edge_density, 4)},
        f"Laplacian variance {lap_var:.0f}, edge density {edge_density:.3f}. "
        + ("The image is globally soft with very few real edges - the 'waxy' look of "
           "synthetic renders." if soft_score >= 0.5 else
           "Fine detail and edge structure look photographic."),
        weight_hint=0.4,
    ))

    return signals
