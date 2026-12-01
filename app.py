"""AI-Generated Image Detection - multi-branch classifier + Overshoot VLM analysis.

POST /api/analyze with an image file:
  1. Classical forensic detectors run locally (frequency domain, noise pattern,
     texture/statistics, face branch, metadata) fused by a branch-specific ensemble.
  2. An Overshoot vision-language model inspects the image itself.
  3. A second Overshoot call reads all the numbers and writes the plain-English
     explanation shown to the user.
"""
import io
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps

import overshoot_client as ovs
from detectors import router

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024

ALLOWED = {"jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif", "heic", "heif"}


def _final_label(p):
    if p >= 80:
        return "Very likely AI-generated"
    if p >= 60:
        return "Likely AI-generated"
    if p >= 45:
        return "Uncertain"
    if p >= 25:
        return "Probably real"
    return "Likely real"


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/api/health")
def health():
    return jsonify({
        "ok": True,
        "overshoot_key": ovs.key_ok(),
        "overshoot_ready_models": ovs.ready_models(),
        "env_loaded_from": str(ovs.ENV_PATH) if ovs.ENV_PATH else None,
    })


@app.post("/api/analyze")
def analyze():
    f = request.files.get("image")
    if f is None or not f.filename:
        return jsonify({"error": "No image uploaded (field name must be 'image')."}), 400
    ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
    raw = f.read()
    if not raw:
        return jsonify({"error": "Empty file."}), 400

    try:
        pil0 = Image.open(io.BytesIO(raw))
        pil0.load()
        fmt = (pil0.format or ext or "?").upper()
        # pil0 keeps format/info/exif for the metadata branch; the numeric pipeline
        # runs on an orientation-corrected RGB view.
        rgb = ImageOps.exif_transpose(pil0).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Could not decode the image: {e}"}), 400
    if ext and ext not in ALLOWED:
        return jsonify({"error": f"Unsupported file type .{ext}"}), 400

    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)

    timings = {}

    # ---- stage 1: classical forensic algorithms ------------------------------------
    t0 = time.perf_counter()
    algo = router.run_all(bgr, pil0, raw, is_jpeg=(fmt in ("JPEG", "MPO")))
    timings["algorithms_ms"] = int((time.perf_counter() - t0) * 1000)

    # ---- stage 2: Overshoot VLM visual inspection -----------------------------------
    t0 = time.perf_counter()
    vlm = ovs.inspect_image(rgb)
    timings["vlm_inspect_ms"] = int((time.perf_counter() - t0) * 1000)

    # ---- fuse algorithmic score with the VLM opinion --------------------------------
    if "error" not in vlm:
        vlm_p = float(np.clip(vlm["ai_probability"], 0, 100))
        final_p = 0.6 * algo["score"] + 0.4 * vlm_p
    else:
        final_p = algo["score"]
    if algo["hard_evidence"]:
        final_p = max(final_p, 96.0)
    final_p = round(float(np.clip(final_p, 1.0, 99.0)), 1)

    # ---- stage 3: plain-English synthesis --------------------------------------------
    t0 = time.perf_counter()
    summary = ovs.synthesize(algo, vlm, final_p)
    timings["vlm_summary_ms"] = int((time.perf_counter() - t0) * 1000)

    return jsonify({
        "file": {"name": f.filename, "format": fmt,
                 "size_kb": round(len(raw) / 1024, 1),
                 "width": rgb.width, "height": rgb.height},
        "branch": {"name": algo["branch"], "reason": algo["branch_reason"],
                   "faces_found": algo["faces_found"]},
        "algorithm": {"score": algo["score"], "signals": algo["signals"],
                      "hard_evidence": algo["hard_evidence"],
                      "top_giveaways": algo["top_giveaways"]},
        "vlm": vlm,
        "summary": summary,
        "final": {"probability": final_p, "label": _final_label(final_p)},
        "timings": timings,
    })


def _open_browser_when_ready(url, timeout=20):
    """Poll until the server answers, then open the user's default browser."""
    import urllib.request
    import webbrowser
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url + "/api/health", timeout=1)
            webbrowser.open(url)
            return
        except Exception:
            time.sleep(0.3)


if __name__ == "__main__":
    import threading
    import urllib.request
    import webbrowser

    URL = "http://127.0.0.1:5001"
    # If an instance is already serving (port taken), just open the browser to it
    # instead of crashing with "address already in use".
    try:
        urllib.request.urlopen(URL + "/api/health", timeout=1)
        print(f"Server is already running at {URL} - opening your browser.")
        webbrowser.open(URL)
    except Exception:
        print(f"Overshoot key loaded: {ovs.key_ok()} (from {ovs.ENV_PATH})")
        print(f"Starting the detector at {URL} - your browser will open shortly.")
        threading.Thread(target=_open_browser_when_ready, args=(URL,),
                         daemon=True).start()
        app.run(host="127.0.0.1", port=5001, debug=False)
