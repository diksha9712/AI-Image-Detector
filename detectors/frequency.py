"""Frequency-domain branch - GAN / upsampler fingerprints.

GAN generators (and any decoder that ends in transposed convolutions or pixel-shuffle
upsampling) leave periodic artifacts in the Fourier spectrum: grid-like peaks and an
abnormally flat (or abnormally steep, when heavily denoised) high-frequency power decay.
Natural photographs follow an approximate 1/f^2 power law.
"""
import numpy as np
import cv2

from .common import sigmoid_score, clamp01, make_signal

_FFT_SIZE = 512


def _prep(gray):
    """Center-crop square then resize to a fixed analysis size so metrics are comparable."""
    h, w = gray.shape
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    sq = gray[y0:y0 + s, x0:x0 + s]
    if s != _FFT_SIZE:
        interp = cv2.INTER_AREA if s > _FFT_SIZE else cv2.INTER_CUBIC
        sq = cv2.resize(sq, (_FFT_SIZE, _FFT_SIZE), interpolation=interp)
    return sq.astype(np.float64)


def _radial_energy(power):
    """Sum of spectral power at each integer radius from the DC bin."""
    n = power.shape[0]
    c = n // 2
    y, x = np.indices(power.shape)
    r = np.hypot(y - c, x - c).astype(int)
    counts = np.bincount(r.ravel())
    sums = np.bincount(r.ravel(), weights=power.ravel())
    return sums, counts


def analyze(gray, is_jpeg=False):
    img = _prep(gray)
    img -= img.mean()
    win = np.hanning(_FFT_SIZE)
    img *= np.outer(win, win)

    power = np.abs(np.fft.fftshift(np.fft.fft2(img))) ** 2
    sums, counts = _radial_energy(power)
    nyq = _FFT_SIZE // 2  # radius 256 = Nyquist

    profile = sums[:nyq + 1] / np.maximum(counts[:nyq + 1], 1)
    freqs = np.arange(nyq + 1) / float(nyq)  # 0..1 fraction of Nyquist

    # --- spectral decay slope (log-log fit over the mid/high band) -----------------
    band = (freqs >= 0.05) & (freqs <= 0.45) & (profile > 0)
    if band.sum() < 3:
        # Flat or near-empty spectrum: a blank, single-color, or degenerately small
        # image. There is nothing to fit, so report the natural-photo slope, which
        # leaves this signal neutral instead of raising.
        slope = -2.6
    else:
        slope = float(np.polyfit(np.log(freqs[band]), np.log(profile[band]), 1)[0])

    # Natural photos measured around -2.6 .. -3.2; the AI reference set sits at
    # -1.55 .. -2.4. Flatter tail => excess synthetic high-frequency energy (GAN
    # upsampling / painted grain); far steeper => unnatural smoothness.
    flat_component = sigmoid_score(slope, center=-2.05, scale=0.22)
    smooth_component = 0.7 * sigmoid_score(slope, center=-4.3, scale=-0.25)
    slope_score = clamp01(flat_component + smooth_component)

    if slope > -1.6:
        slope_note = ("the high-frequency power decays unusually slowly (slope "
                      f"{slope:.2f}; natural photos sit near -2 to -3), a pattern typical "
                      "of generator upsampling layers")
    elif slope < -4.2:
        slope_note = (f"the spectrum falls off extremely fast (slope {slope:.2f}), i.e. the "
                      "image has almost no fine high-frequency detail - common in heavily "
                      "denoised or synthesized images")
    else:
        slope_note = (f"the spectral decay (slope {slope:.2f}) is inside the range expected "
                      "for natural photographs (~ -2 to -3)")

    # --- high-frequency energy ratio ------------------------------------------------
    total = sums[1:nyq + 1].sum()
    hf = sums[int(0.70 * nyq):nyq + 1].sum()
    hf_ratio = float(hf / max(total, 1e-12))
    # Very low HF share => waxy over-smoothness; use as a mild secondary cue.
    hf_score = 0.8 * sigmoid_score(hf_ratio, center=2e-4, scale=-8e-5)

    # --- periodic grid peaks --------------------------------------------------------
    logp = np.log(profile[8:] + 1e-12)
    kernel = 11
    med = np.array([np.median(logp[max(0, i - kernel):i + kernel + 1])
                    for i in range(len(logp))])
    resid = logp - med
    mad = float(np.median(np.abs(resid - np.median(resid)))) + 1e-9
    z = resid / (1.4826 * mad)

    # JPEG's 8x8 block grid also produces peaks at multiples of N/8 - mask those out
    # for JPEG sources so compression is not mistaken for a GAN fingerprint.
    if is_jpeg:
        for k in range(1, 5):
            c = k * _FFT_SIZE // 8 - 8
            z[max(0, c - 3):c + 4] = 0.0

    search = z[int(0.15 * nyq):]
    peak_z = float(search.max()) if search.size else 0.0
    peak_r = int(np.argmax(search)) + int(0.15 * nyq) + 8
    peak_score = sigmoid_score(peak_z, center=7.5, scale=1.5)

    if peak_score >= 0.5:
        peak_note = (f"a periodic spike stands out in the spectrum ({peak_z:.1f} deviations "
                     f"above the local trend at radius {peak_r}/{nyq}) - the classic "
                     "checkerboard fingerprint of transposed-convolution upsampling")
    else:
        peak_note = ("no periodic grid peaks stand out above the natural spectral trend "
                     f"(strongest deviation {peak_z:.1f}σ)")

    return [
        make_signal(
            "freq_slope", "Spectral decay slope", "Frequency domain",
            slope_score,
            {"slope": round(slope, 3), "natural_range": "-3.5 to -1.8"},
            "Log-log fit of the radially averaged FFT power spectrum: " + slope_note + ".",
        ),
        make_signal(
            "freq_hf", "High-frequency energy", "Frequency domain",
            hf_score,
            {"hf_energy_ratio": float(f"{hf_ratio:.3e}")},
            "Share of spectral energy above 70% of Nyquist: "
            + (f"only {hf_ratio:.1e} of the energy lives in the finest detail band, "
               "suggesting synthetic over-smoothness." if hf_score >= 0.5 else
               f"{hf_ratio:.1e} of the energy is in the finest detail band, consistent "
               "with real sensor detail."),
        ),
        make_signal(
            "freq_peaks", "Periodic grid artifacts", "Frequency domain",
            peak_score,
            {"peak_z_score": round(peak_z, 2), "peak_radius": peak_r,
             "jpeg_harmonics_masked": bool(is_jpeg)},
            "Search for isolated peaks in the radial spectrum: " + peak_note + ".",
        ),
    ]
