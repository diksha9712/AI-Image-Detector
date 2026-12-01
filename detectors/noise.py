"""Noise-pattern branch - diffusion-model giveaways.

Real cameras leave measurable sensor noise (shot noise, PRNU, demosaicing residue) in
every photo. Diffusion models end with a denoising step, so their output tends to be
unnaturally clean, with airbrushed low-variance regions and residual "noise" that does
not behave like sensor noise. All statistics are computed on the high-pass residual
(image minus its median-filtered self) over a center crop at native resolution - no
resizing, which would destroy the noise field being measured.
"""
import numpy as np
import cv2

from .common import sigmoid_score, center_crop, make_signal

_CROP = 1024
_BLOCK = 16


def analyze(bgr):
    crop = center_crop(bgr, _CROP)
    img = crop.astype(np.float32)
    den = cv2.medianBlur(crop, 3).astype(np.float32)
    res = img - den

    # --- overall noise level --------------------------------------------------------
    sigma = float(res.std())
    # Typical camera JPEGs land around 1.5-6; near-zero residual means the image was
    # denoised into existence. Very high isn't an AI cue (high ISO / added grain).
    level_score = sigmoid_score(sigma, center=1.15, scale=-0.25)

    # --- block-variance map: airbrushed regions & uniformity -------------------------
    lum = res.mean(axis=2)
    h, w = lum.shape
    H, W = (h // _BLOCK) * _BLOCK, (w // _BLOCK) * _BLOCK
    blocks = (lum[:H, :W]
              .reshape(H // _BLOCK, _BLOCK, W // _BLOCK, _BLOCK)
              .transpose(0, 2, 1, 3)
              .reshape(-1, _BLOCK * _BLOCK))
    bvar = blocks.var(axis=1)
    if bvar.size == 0:
        # Image smaller than one analysis block. Report a neutral, mid-range block
        # profile rather than dividing by an empty array.
        bvar = np.array([sigma ** 2])

    smooth_frac = float((bvar < 0.25).mean())        # blocks with essentially no noise
    # Downsized/professional photos legitimately have noise-free skies, so the
    # threshold sits high: only mostly-noiseless frames fire.
    smooth_score = sigmoid_score(smooth_frac, center=0.50, scale=0.12)

    cv_var = float(bvar.std() / max(bvar.mean(), 1e-6))
    # In real photos noise tracks texture/exposure, so block variances spread widely.
    # An eerily uniform noise field (low CV) points to a synthetic source.
    uniform_score = 0.85 * sigmoid_score(cv_var, center=0.85, scale=-0.22)

    # --- cross-channel residual correlation ------------------------------------------
    flat = res.reshape(-1, 3)
    if flat.shape[0] > 400_000:
        flat = flat[:: flat.shape[0] // 400_000]
    if flat.shape[0] < 2 or res.std() < 1e-9:
        chan_corr = 0.0  # too few pixels, or a flat image with no residual to correlate
    else:
        c = np.corrcoef(flat.T)
        chan_corr = float(np.nan_to_num((c[0, 1] + c[0, 2] + c[1, 2]) / 3.0))
    # Demosaicing correlates channels moderately; near-perfect correlation means the
    # "grain" was painted on luminance-only (common in synthetic/processed images).
    corr_score = sigmoid_score(chan_corr, center=0.90, scale=0.035)

    return [
        make_signal(
            "noise_level", "Sensor noise level", "Noise pattern",
            level_score,
            {"residual_sigma": round(sigma, 3), "camera_typical": "1.5 - 6.0"},
            f"High-pass residual σ = {sigma:.2f}. "
            + ("This is far below what any camera sensor produces - the image is "
               "suspiciously clean, as diffusion outputs are." if level_score >= 0.6 else
               "A measurable, camera-plausible noise floor is present."),
        ),
        make_signal(
            "noise_smooth", "Airbrushed regions", "Noise pattern",
            smooth_score,
            {"zero_noise_block_fraction": round(smooth_frac, 3)},
            f"{smooth_frac * 100:.0f}% of 16×16 blocks carry essentially zero noise. "
            + ("Large perfectly-smooth patches are characteristic of generated or "
               "beauty-filtered imagery." if smooth_score >= 0.6 else
               "Noise is present across most of the frame, as expected from a sensor."),
        ),
        make_signal(
            "noise_uniform", "Noise-field uniformity", "Noise pattern",
            uniform_score,
            {"block_variance_cv": round(cv_var, 3)},
            f"Coefficient of variation of block noise variances = {cv_var:.2f}. "
            + ("Real sensor noise varies with brightness and texture; this field is "
               "unnaturally uniform." if uniform_score >= 0.6 else
               "The noise strength varies across the scene the way sensor noise does."),
        ),
        make_signal(
            "noise_chan_corr", "Channel noise correlation", "Noise pattern",
            corr_score,
            {"mean_rgb_residual_correlation": round(chan_corr, 3)},
            f"Mean RGB residual correlation = {chan_corr:.2f}. "
            + ("Nearly identical noise in all channels suggests synthetic grain rather "
               "than demosaiced sensor noise." if corr_score >= 0.6 else
               "Channel noise correlation is in the range produced by real camera "
               "pipelines."),
        ),
    ]
