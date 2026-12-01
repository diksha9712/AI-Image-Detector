"""Offline tests for the detection pipeline.

Everything here runs with no API key and no network access. Synthetic images stand
in for real ones: a noisy 1/f-ish image behaves like a photograph, and a perfectly
smooth gradient behaves like an over-clean generated image.
"""

import io

import cv2
import numpy as np
import pytest
from PIL import Image

from detectors import router


def _to_inputs(rgb_array, fmt="PNG"):
    """Turn an RGB numpy array into the (bgr, pil, raw_bytes) triple run_all wants."""
    pil = Image.fromarray(rgb_array.astype(np.uint8), "RGB")
    buf = io.BytesIO()
    pil.save(buf, fmt)
    raw = buf.getvalue()
    reloaded = Image.open(io.BytesIO(raw))
    reloaded.load()
    bgr = cv2.cvtColor(rgb_array.astype(np.uint8), cv2.COLOR_RGB2BGR)
    return bgr, reloaded, raw


@pytest.fixture
def photo_like():
    """Textured, independently noisy per channel, like a demosaiced sensor image."""
    rng = np.random.default_rng(0)
    base = np.zeros((480, 640, 3), np.float64)
    yy, xx = np.mgrid[0:480, 0:640]
    for octave, amp in ((4, 60), (16, 30), (64, 15), (128, 8)):
        base += amp * np.sin(xx / octave + yy / (octave * 1.3))[:, :, None]
    base += 128 + rng.normal(0, 4.0, (480, 640, 3))
    return np.clip(base, 0, 255)


@pytest.fixture
def smooth_synthetic():
    """Noise-free gradient: the airbrushed, zero-grain look."""
    yy, xx = np.mgrid[0:480, 0:640]
    g = 40 + (xx / 640.0) * 150 + (yy / 480.0) * 40
    return np.clip(np.dstack([g, g * 0.9, g * 1.05]), 0, 255)


def test_pipeline_returns_a_complete_result(photo_like):
    result = router.run_all(*_to_inputs(photo_like), is_jpeg=False)

    for key in ("branch", "branch_reason", "faces_found", "signals",
                "score", "hard_evidence", "top_giveaways"):
        assert key in result, f"missing key: {key}"
    assert 0.0 <= result["score"] <= 100.0
    assert result["branch"] in ("faces", "scene", "document")
    assert result["signals"], "no signals were produced"


def test_every_signal_is_well_formed(photo_like):
    result = router.run_all(*_to_inputs(photo_like), is_jpeg=False)

    for s in result["signals"]:
        assert 0.0 <= s["score"] <= 1.0, f"{s['id']} score out of range"
        assert s["explanation"], f"{s['id']} has no explanation"
        assert s["category"] and s["name"]
        assert s["verdict"] in ("suspicious", "authentic-leaning", "inconclusive"), \
            s["verdict"]


def test_smooth_synthetic_scores_higher_than_photo_like(photo_like, smooth_synthetic):
    """The core claim of the tool: grainless, over-clean images look more generated."""
    clean = router.run_all(*_to_inputs(smooth_synthetic), is_jpeg=False)["score"]
    noisy = router.run_all(*_to_inputs(photo_like), is_jpeg=False)["score"]
    assert clean > noisy, f"smooth image scored {clean}, textured scored {noisy}"


def test_score_is_deterministic(photo_like):
    a = router.run_all(*_to_inputs(photo_like), is_jpeg=False)["score"]
    b = router.run_all(*_to_inputs(photo_like), is_jpeg=False)["score"]
    assert a == b


def test_tiny_and_odd_shaped_images_do_not_crash():
    rng = np.random.default_rng(1)
    for shape in ((32, 32, 3), (8, 400, 3), (400, 8, 3), (1, 1, 3)):
        img = rng.integers(0, 255, shape, dtype=np.uint8).astype(np.float64)
        result = router.run_all(*_to_inputs(img), is_jpeg=False)
        assert 0.0 <= result["score"] <= 100.0


def test_generator_metadata_is_hard_evidence(photo_like):
    """A Stable Diffusion parameters chunk should pin the score near certainty."""
    pil = Image.fromarray(photo_like.astype(np.uint8), "RGB")
    from PIL import PngImagePlugin
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "a photo of a cat, Steps: 20, Sampler: Euler a, "
                                "CFG scale: 7, Model: v1-5-pruned")
    buf = io.BytesIO()
    pil.save(buf, "PNG", pnginfo=info)
    raw = buf.getvalue()
    reloaded = Image.open(io.BytesIO(raw))
    reloaded.load()
    bgr = cv2.cvtColor(photo_like.astype(np.uint8), cv2.COLOR_RGB2BGR)

    result = router.run_all(bgr, reloaded, raw, is_jpeg=False)
    assert result["hard_evidence"] is True
    assert result["score"] >= 95.0


def test_app_health_endpoint_works_without_a_key():
    import app as flask_app

    client = flask_app.app.test_client()
    body = client.get("/api/health").get_json()
    assert body["ok"] is True
    assert "overshoot_key" in body


def test_analyze_rejects_a_request_with_no_file():
    import app as flask_app

    client = flask_app.app.test_client()
    response = client.post("/api/analyze", data={})
    assert response.status_code == 400
    assert "error" in response.get_json()
