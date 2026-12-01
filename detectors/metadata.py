"""Metadata / provenance branch - EXIF, embedded generator tags, C2PA markers.

The strongest possible evidence lives here: many generators stamp their name into the
file (PNG tEXt "parameters" from Stable Diffusion WebUI, ComfyUI "prompt" chunks,
XMP `trainedAlgorithmicMedia` from C2PA-signed generators). Camera EXIF is
authentic-leaning but spoofable, so it only nudges the score.
"""
from PIL import Image
from PIL.ExifTags import Base as ExifBase

from .common import make_signal

# byte markers searched in the raw file (case-insensitive)
_GENERATOR_MARKERS = [
    "midjourney", "stable diffusion", "stable-diffusion", "sdxl", "comfyui",
    "invokeai", "novelai", "dall-e", "dalle", "adobe firefly", "firefly image",
    "flux.1", "black forest labs", "leonardo.ai", "runwayml", "ideogram",
    "recraft", "gpt-image", "grok imagine", "imagen", "nano banana", "dreamstudio",
    "trainedalgorithmicmedia",  # C2PA digital-source-type for AI generation
]
_EDITOR_MARKERS = ["adobe photoshop", "lightroom", "gimp", "affinity photo", "snapseed"]

_PROMPT_KEYS = {"parameters", "prompt", "workflow", "sd-metadata", "generation_data",
                "dream", "invokeai_metadata"}


def analyze(pil_img: Image.Image, raw_bytes: bytes):
    head = raw_bytes[:4_000_000].lower()

    found_generators = sorted({m for m in _GENERATOR_MARKERS if m.encode() in head})
    found_editors = sorted({m for m in _EDITOR_MARKERS if m.encode() in head})

    info_keys = {str(k).lower() for k in (pil_img.info or {})}
    prompt_chunks = sorted(info_keys & _PROMPT_KEYS)

    exif = pil_img.getexif()
    make = str(exif.get(ExifBase.Make, "")).strip()
    model = str(exif.get(ExifBase.Model, "")).strip()
    software = str(exif.get(ExifBase.Software, "")).strip()
    datetime_tag = str(exif.get(ExifBase.DateTime, "")).strip()
    try:
        exif_ifd = exif.get_ifd(0x8769)  # Exif sub-IFD: exposure, aperture, ISO...
        has_capture_params = any(t in exif_ifd for t in (0x829A, 0x829D, 0x8827))
    except Exception:
        has_capture_params = False
    has_gps = False
    try:
        has_gps = bool(exif.get_ifd(0x8825))
    except Exception:
        pass

    has_camera_exif = bool((make or model) and (has_capture_params or datetime_tag))

    raw = {
        "generator_markers": found_generators,
        "prompt_chunks": prompt_chunks,
        "editor_markers": found_editors,
        "camera_make": make or None,
        "camera_model": model or None,
        "software": software or None,
        "capture_datetime": datetime_tag or None,
        "has_exposure_params": has_capture_params,
        "has_gps": has_gps,
        "format": pil_img.format,
    }

    hard_evidence = bool(found_generators or prompt_chunks)

    if hard_evidence:
        what = ", ".join(found_generators + [f"'{k}' chunk" for k in prompt_chunks])
        return [make_signal(
            "metadata", "Metadata & provenance", "Provenance",
            1.0, raw,
            f"The file itself declares an AI origin: {what} found embedded in the "
            "metadata. This is near-conclusive evidence of generation.",
        )], True

    if has_camera_exif:
        score = 0.12 if (has_capture_params and has_gps) else 0.2
        expl = (f"Camera EXIF is present ({make} {model}".strip() +
                (f", captured {datetime_tag}" if datetime_tag else "") +
                (", with GPS" if has_gps else "") +
                "). Genuine capture metadata leans authentic, though EXIF can be "
                "spoofed, so it only nudges the verdict.")
    elif exif or pil_img.info:
        score, expl = 0.5, ("Some metadata exists but no camera capture record - "
                            "consistent with re-saving, screenshotting, or generation. "
                            "Neutral evidence.")
    else:
        score, expl = 0.58, ("The file carries no metadata at all. Generators and "
                             "social-media re-encoding both strip metadata, so this is "
                             "weakly suspicious at most.")

    if found_editors:
        expl += f" Editing-software traces found ({', '.join(found_editors)})."

    return [make_signal("metadata", "Metadata & provenance", "Provenance",
                        score, raw, expl)], False
