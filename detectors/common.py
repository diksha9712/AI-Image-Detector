"""Shared helpers for the detector branches."""
import numpy as np


def sigmoid_score(x, center, scale):
    """Map a raw metric to a 0..1 AI-likelihood score with a soft threshold at `center`.
    Positive `scale` -> higher x = more suspicious; negative -> lower x = more suspicious."""
    z = (x - center) / scale
    z = float(np.clip(z, -30, 30))
    return float(1.0 / (1.0 + np.exp(-z)))


def clamp01(x):
    return float(min(1.0, max(0.0, x)))


def center_crop(arr, max_side):
    """Center-crop a HxW or HxWxC array to at most max_side x max_side (no resizing,
    so noise statistics are preserved)."""
    h, w = arr.shape[:2]
    y0 = max(0, (h - max_side) // 2)
    x0 = max(0, (w - max_side) // 2)
    return arr[y0:y0 + min(h, max_side), x0:x0 + min(w, max_side)]


def make_signal(sid, name, category, score, raw, explanation, weight_hint=1.0):
    """Uniform signal record consumed by the router and the UI."""
    score = clamp01(score)
    if score >= 0.65:
        verdict = "suspicious"
    elif score <= 0.35:
        verdict = "authentic-leaning"
    else:
        verdict = "inconclusive"
    return {
        "id": sid,
        "name": name,
        "category": category,
        "score": round(score, 3),
        "verdict": verdict,
        "raw": raw,
        "explanation": explanation,
        "weight_hint": weight_hint,
    }
