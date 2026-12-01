"""Overshoot.ai integration.

Two roles in the pipeline:
  1. `inspect_image`  - a vision-language model looks at the uploaded image itself and
     returns a structured forensic opinion (verdict, confidence, per-element findings).
  2. `synthesize`     - a (text-only) model reads the algorithmic signal numbers plus
     the VLM inspection and writes the plain-English analysis shown to the user.

Overshoot exposes an OpenAI-compatible /chat/completions endpoint that accepts base64
`data:` image URLs directly, so a static upload needs no live stream. Practical
conventions baked in here: max_retries=0 on the SDK, a ~1 MB request-body budget,
model fallback chains, and /models as the source of truth for what is up right now.
"""
import base64
import io
import json
import os
import pathlib
import re
import time

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

_HERE = pathlib.Path(__file__).resolve().parent
# Search order: an explicit OVERSHOOT_ENV_FILE path, then this project's own .env.
_ENV_CANDIDATES = [p for p in (
    pathlib.Path(os.environ["OVERSHOOT_ENV_FILE"]).expanduser()
    if os.environ.get("OVERSHOOT_ENV_FILE") else None,
    _HERE / ".env",
) if p is not None]
ENV_PATH = next((p for p in _ENV_CANDIDATES if p.exists()), None)
if ENV_PATH:
    load_dotenv(ENV_PATH)
else:
    load_dotenv()

API = "https://api.overshoot.ai/v1"
KEY = os.environ.get("OVERSHOOT_API_KEY", "")
REQUEST_TIMEOUT = 75
BODY_BUDGET = 900_000  # Overshoot's nginx 413s bodies over ~1 MB

# Fallback chains, best-first. Overridable via env (comma-separated model ids).
INSPECT_CHAIN = [m.strip() for m in os.environ.get(
    "OVERSHOOT_INSPECT_MODELS",
    "gemini-3-flash-preview,claude-sonnet-4-6,Qwen/Qwen3.6-27B-FP8").split(",") if m.strip()]
SUMMARY_CHAIN = [m.strip() for m in os.environ.get(
    "OVERSHOOT_SUMMARY_MODELS",
    "claude-sonnet-4-6,gemini-3-flash-preview,Qwen/Qwen3.6-27B-FP8").split(",") if m.strip()]

client = OpenAI(base_url=API, api_key=KEY or "missing-key",
                max_retries=0, timeout=REQUEST_TIMEOUT)

_models_cache = {"at": 0.0, "ready": []}


def key_ok():
    return bool(KEY)


def ready_models(max_age=300):
    """Ready model ids from GET /models (no auth), cached briefly."""
    now = time.time()
    if now - _models_cache["at"] > max_age:
        try:
            r = httpx.get(f"{API}/models", timeout=12)
            r.raise_for_status()
            _models_cache["ready"] = [m["id"] for m in r.json().get("data", [])
                                      if m.get("status") == "ready"]
            _models_cache["at"] = now
        except Exception:
            pass  # keep stale cache; chains will just try their preferences blind
    return _models_cache["ready"]


def _order_chain(chain):
    """Prefer chain models that are currently ready; keep the rest as blind fallbacks."""
    ready = ready_models()
    if not ready:
        return list(chain)
    up = [m for m in chain if m in ready]
    down = [m for m in chain if m not in ready]
    return up + down


def image_to_data_url(pil_img: Image.Image):
    """Resize/recompress the upload to fit Overshoot's request-body budget."""
    img = pil_img.convert("RGB")
    for max_side, quality in ((1280, 88), (1024, 85), (896, 78), (768, 70), (640, 60)):
        im = img
        if max(im.size) > max_side:
            r = max_side / max(im.size)
            im = im.resize((max(1, int(im.width * r)), max(1, int(im.height * r))),
                           Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        if len(url) <= BODY_BUDGET:
            return url
    return url  # smallest attempt


def _loose_json(text):
    t = (text or "").strip()
    try:
        return json.loads(t)
    except (ValueError, TypeError):
        pass
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.IGNORECASE | re.MULTILINE).strip()
    m = re.search(r"\{.*\}", t, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except (ValueError, TypeError):
            pass
    return None


_INSPECT_SCHEMA = {
    "type": "object",
    "properties": {
        # NOTE: no minimum/maximum - Anthropic passthrough rejects integer bounds in
        # strict mode; the value is clamped in code after parsing.
        "ai_probability": {"type": "integer"},
        "verdict": {"type": "string", "enum": ["ai_generated", "real", "uncertain"]},
        "description": {"type": "string"},
        "observations": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "element": {"type": "string"},
                "finding": {"type": "string"},
                "leans": {"type": "string", "enum": ["ai", "real", "neutral"]},
            },
            "required": ["element", "finding", "leans"],
            "additionalProperties": False,
        }},
    },
    "required": ["ai_probability", "verdict", "description", "observations"],
    "additionalProperties": False,
}

_INSPECT_SYSTEM = (
    "You are a forensic image analyst specialising in detecting AI-generated imagery "
    "(GAN, diffusion, autoregressive generators). Examine the image closely for tells: "
    "anatomy errors (hands, teeth, ears, eyes), impossible or inconsistent lighting and "
    "reflections, garbled or pseudo-text, melted/incoherent background objects, "
    "physically impossible geometry, over-smooth waxy skin, repeating texture patterns, "
    "nonsensical logos or writing, inconsistent shadows and perspective, and the overly "
    "clean 'rendered' aesthetic of diffusion models. Also note evidence of authenticity: "
    "sensor grain, natural imperfections, coherent fine text, consistent physics. "
    "Be balanced - many real photos look polished and many AI images look mundane. "
    "Report 3-8 concrete observations about specific elements you can actually see."
)

_SUMMARY_SYSTEM = (
    "You are the explanation layer of an AI-image-detection tool. You receive (a) the "
    "numeric outputs of classical forensic algorithms (frequency-domain analysis, noise "
    "statistics, metadata forensics, etc.), (b) a vision-language model's own visual "
    "inspection of the image, and (c) the fused final probability. Write a plain-English "
    "analysis for a non-technical user in 2-3 short paragraphs (under 220 words total): "
    "state the overall conclusion and confidence in the first sentence, then explain in "
    "everyday language WHICH specific elements and measurements drive the verdict and "
    "why they matter, mentioning both the strongest algorithmic evidence and what the "
    "visual inspection saw. If evidence conflicts, say so honestly and explain the "
    "uncertainty. No markdown headers, no bullet lists, no jargon without a short "
    "explanation in parentheses."
)


def _chat(model, messages, response_format=None, max_tokens=1200):
    kwargs = {}
    if response_format is not None:
        kwargs["response_format"] = response_format
    r = client.chat.completions.create(
        model=model, messages=messages, max_completion_tokens=max_tokens,
        timeout=REQUEST_TIMEOUT, **kwargs)
    return r.choices[0].message.content or ""


def inspect_image(pil_img):
    """VLM looks at the image. Returns dict with model, verdict, ai_probability,
    description, observations - or {'error': ...} if every model in the chain failed."""
    if not KEY:
        return {"error": "No OVERSHOOT_API_KEY configured."}
    data_url = image_to_data_url(pil_img)
    user = [
        {"type": "text", "text":
            "Analyse this image. Is it AI-generated or a real photograph/scan? "
            "Give your probability (0 = certainly real, 100 = certainly AI-generated), "
            "a one-sentence description of the image, and concrete per-element "
            "observations with which way each leans."},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]
    rf = {"type": "json_schema",
          "json_schema": {"name": "inspection", "schema": _INSPECT_SCHEMA, "strict": True}}
    last_err = "no model attempted"
    for model in _order_chain(INSPECT_CHAIN):
        for attempt_rf in (rf, None):  # some passthrough models reject json_schema
            try:
                text = _chat(model, [
                    {"role": "system", "content": _INSPECT_SYSTEM},
                    {"role": "user", "content": user},
                ], response_format=attempt_rf)
                parsed = _loose_json(text)
                if parsed and "ai_probability" in parsed:
                    obs = [o for o in parsed.get("observations", [])
                           if isinstance(o, dict) and o.get("finding")]
                    return {
                        "model": model,
                        "ai_probability": max(0, min(100, int(parsed["ai_probability"]))),
                        "verdict": parsed.get("verdict", "uncertain"),
                        "description": str(parsed.get("description", "")).strip(),
                        "observations": obs[:10],
                    }
                last_err = f"{model}: unparseable reply"
            except Exception as e:
                last_err = f"{model}: {type(e).__name__}: {e}"
    return {"error": last_err}


def synthesize(algorithm_result, vlm_inspection, final_probability):
    """Text-only call: turn the numbers into the user-facing plain-English analysis."""
    if not KEY:
        return {"error": "No OVERSHOOT_API_KEY configured."}
    compact_signals = [
        {"name": s["name"], "category": s["category"], "score_0to1": s["score"],
         "weight": s["weight"], "verdict": s["verdict"], "raw": s["raw"],
         "explanation": s["explanation"]}
        for s in algorithm_result["signals"]]
    payload = {
        "final_ai_probability_percent": final_probability,
        "detector_branch_used": algorithm_result["branch"],
        "branch_reason": algorithm_result["branch_reason"],
        "algorithm_score_percent": algorithm_result["score"],
        "hard_metadata_evidence": algorithm_result["hard_evidence"],
        "algorithm_signals": compact_signals,
        "vlm_visual_inspection": vlm_inspection if "error" not in vlm_inspection
        else {"unavailable": vlm_inspection["error"]},
    }
    user = ("Here are the detection results as JSON. Write the plain-English analysis "
            "for the user.\n\n" + json.dumps(payload, ensure_ascii=False))
    last_err = "no model attempted"
    for model in _order_chain(SUMMARY_CHAIN):
        try:
            text = _chat(model, [
                {"role": "system", "content": _SUMMARY_SYSTEM},
                {"role": "user", "content": user},
            ], max_tokens=600).strip()
            if text:
                return {"model": model, "text": text}
            last_err = f"{model}: empty reply"
        except Exception as e:
            last_err = f"{model}: {type(e).__name__}: {e}"
    return {"error": last_err}
