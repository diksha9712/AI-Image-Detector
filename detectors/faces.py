"""Face branch - physical-consistency checks applied only when a face is present.

GAN face generators (StyleGAN family) tend to produce unnaturally symmetric faces, and
both GAN and diffusion faces show porcelain-smooth skin lacking sensor noise relative
to the rest of the frame.
"""
import numpy as np
import cv2

from .common import sigmoid_score, make_signal

try:
    _CASCADE = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
except AttributeError:
    # OpenCV 5 dropped cv2.CascadeClassifier. requirements.txt pins below 5.0, but if
    # someone installs it anyway, skip the face branch instead of taking the app down.
    _CASCADE = None


def detect(bgr):
    """Return face rectangles [(x, y, w, h), ...] (may be empty)."""
    if _CASCADE is None:
        return []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    scale = 1.0
    if max(gray.shape) > 1600:
        scale = 1600.0 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    faces = _CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6,
                                      minSize=(48, 48))
    return [tuple(int(v / scale) for v in f) for f in faces]


def analyze(bgr, faces):
    if not faces:
        return []
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    H, W = bgr.shape[:2]
    m = int(0.1 * w)
    crop = bgr[max(0, y - m):min(H, y + h + m), max(0, x - m):min(W, x + w + m)]
    if crop.size == 0:
        return []

    # --- left/right symmetry ----------------------------------------------------------
    g = cv2.cvtColor(cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    flipped = g[:, ::-1]
    ga, gb = g - g.mean(), flipped - flipped.mean()
    denom = float(np.sqrt((ga ** 2).sum() * (gb ** 2).sum())) + 1e-9
    symmetry = float((ga * gb).sum() / denom)
    sym_score = sigmoid_score(symmetry, center=0.90, scale=0.03)

    # --- skin smoothness vs rest of frame ----------------------------------------------
    def _residual_sigma(img):
        f = img.astype(np.float32)
        return float((f - cv2.medianBlur(img, 3).astype(np.float32)).std())

    face_sigma = _residual_sigma(crop)
    global_sigma = _residual_sigma(bgr) + 1e-6
    ratio = face_sigma / global_sigma
    smooth_score = sigmoid_score(ratio, center=0.55, scale=-0.12)
    # An absolutely noiseless face is suspicious regardless of the ratio.
    smooth_score = max(smooth_score, sigmoid_score(face_sigma, center=0.9, scale=-0.25))

    return [
        make_signal(
            "face_symmetry", "Facial symmetry", "Face analysis",
            sym_score,
            {"mirror_correlation": round(symmetry, 3), "faces_found": len(faces)},
            f"Left/right mirror correlation of the face = {symmetry:.2f}. "
            + ("Real faces are asymmetric; near-perfect symmetry is a known GAN-face "
               "tell." if sym_score >= 0.6 else
               "The face shows the natural asymmetry of a real person."),
        ),
        make_signal(
            "face_smooth", "Skin texture realism", "Face analysis",
            smooth_score,
            {"face_noise_sigma": round(face_sigma, 3),
             "face_to_frame_noise_ratio": round(ratio, 3)},
            f"Skin-region noise σ = {face_sigma:.2f} ({ratio:.2f}× the frame average). "
            + ("The skin is porcelain-smooth compared to the rest of the image - "
               "typical of generated or heavily retouched faces." if smooth_score >= 0.6
               else "Skin texture carries normal pore-level noise."),
        ),
    ]
