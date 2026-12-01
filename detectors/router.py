"""Branch router + ensemble.

Implements the multi-branch idea from the project brief: instead of one blanket model,
the image is routed to a specialised detector profile (faces / scenes / documents) and
the individual signals are fused with branch-specific weights.
"""
import math

import cv2

from . import frequency, noise, texture, faces, metadata

# Per-branch signal weights (multiplied by each signal's own weight_hint).
_WEIGHTS = {
    "faces": {
        "metadata": 1.6, "freq_slope": 0.9, "freq_hf": 0.5, "freq_peaks": 0.9,
        "noise_level": 1.0, "noise_smooth": 0.8, "noise_uniform": 0.7,
        "noise_chan_corr": 1.0, "benford": 0.5, "saturation": 0.3, "sharpness": 0.3,
        "face_symmetry": 1.1, "face_smooth": 1.2,
    },
    "scene": {
        "metadata": 1.6, "freq_slope": 1.1, "freq_hf": 0.6, "freq_peaks": 1.0,
        "noise_level": 1.1, "noise_smooth": 0.8, "noise_uniform": 0.8,
        "noise_chan_corr": 1.2, "benford": 0.7, "saturation": 0.4, "sharpness": 0.4,
    },
    "document": {
        "metadata": 1.8, "freq_slope": 0.5, "freq_hf": 0.2, "freq_peaks": 0.8,
        "noise_level": 1.2, "noise_smooth": 0.4, "noise_uniform": 0.9,
        "noise_chan_corr": 0.7, "benford": 1.0, "saturation": 0.2, "sharpness": 0.2,
    },
}

# How much a *low* score (artifact absent) counts against AI relative to how much a
# high score counts for it. Different generators leave different tells, so the absence
# of one artifact family is only weak evidence of authenticity. Metadata is exempt -
# genuine camera EXIF is real bidirectional evidence.
_ABSENCE_DAMP = 0.2
_POOL_GAIN = 0.5


def _fuse(signals, weights):
    """Damped log-odds pooling of the per-signal AI-likelihood scores -> 0..1."""
    total = 0.0
    for s in signals:
        w = weights.get(s["id"], 0.5) * s.get("weight_hint", 1.0)
        s["weight"] = round(w, 2)
        p = min(0.98, max(0.02, s["score"]))
        contrib = w * math.log(p / (1.0 - p))
        if contrib < 0 and s["id"] != "metadata":
            contrib *= _ABSENCE_DAMP
        total += contrib
    return 1.0 / (1.0 + math.exp(-_POOL_GAIN * total))


def _detect_branch(bgr, face_rects):
    """Cheap heuristics to pick the specialised branch."""
    h, w = bgr.shape[:2]
    if face_rects:
        biggest = max(fw * fh for _, _, fw, fh in face_rects)
        if biggest / float(h * w) > 0.01:
            return "faces", (f"{len(face_rects)} face(s) detected - routed to the "
                             "face-specialised detector profile")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (512, int(512 * h / w)) if w >= h
                       else (int(512 * w / h), 512), interpolation=cv2.INTER_AREA)
    white_frac = float((small > 225).mean())
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat_mean = float(hsv[..., 1].mean()) / 255.0
    edges = cv2.Canny(small, 100, 200)
    edge_density = float((edges > 0).mean())
    if white_frac > 0.45 and sat_mean < 0.18 and edge_density > 0.04:
        return "document", (f"{white_frac * 100:.0f}% light background, low color "
                            "saturation and dense fine edges - treated as a "
                            "document/screenshot")

    return "scene", "no dominant face or document layout - general scene profile"


def run_all(bgr, pil_img, raw_bytes, is_jpeg):
    """Run every detector, route to a branch, fuse into one algorithmic score.

    Returns dict with branch, signals, score (0-100), and hard_evidence flag."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    face_rects = faces.detect(bgr)
    branch, branch_reason = _detect_branch(bgr, face_rects)

    signals = []
    meta_signals, hard_evidence = metadata.analyze(pil_img, raw_bytes)
    signals += meta_signals
    signals += frequency.analyze(gray, is_jpeg=is_jpeg)
    signals += noise.analyze(bgr)
    signals += texture.analyze(bgr)
    if branch == "faces":
        signals += faces.analyze(bgr, face_rects)

    score01 = _fuse(signals, _WEIGHTS[branch])
    if hard_evidence:
        score01 = max(score01, 0.97)

    contributors = sorted(
        (s for s in signals if s["score"] >= 0.55 and s["weight"] > 0),
        key=lambda s: s["score"] * s["weight"], reverse=True)

    return {
        "branch": branch,
        "branch_reason": branch_reason,
        "faces_found": len(face_rects),
        "signals": signals,
        "score": round(score01 * 100, 1),
        "hard_evidence": hard_evidence,
        "top_giveaways": [s["id"] for s in contributors[:4]],
    }
