"""Calibration harness: run the algorithmic pipeline (no VLM calls) over labelled
sample images and print per-signal scores, so detector thresholds can be sanity-checked.

Usage:  python calibrate.py <image-or-folder> [more...]
"""
import io
import pathlib
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

from detectors import router


def run(path):
    raw = pathlib.Path(path).read_bytes()
    pil0 = Image.open(io.BytesIO(raw))
    pil0.load()
    fmt = (pil0.format or "?").upper()
    rgb = ImageOps.exif_transpose(pil0).convert("RGB")
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    res = router.run_all(bgr, pil0, raw, is_jpeg=(fmt in ("JPEG", "MPO")))
    name = pathlib.Path(path).name
    print(f"\n=== {name}  [{fmt} {rgb.width}x{rgb.height}]  branch={res['branch']}  "
          f"SCORE={res['score']}%  hard_evidence={res['hard_evidence']}")
    for s in sorted(res["signals"], key=lambda x: -x["score"]):
        print(f"  {s['score']:.2f} w={s['weight']:<4} {s['id']:<16} {s['raw']}")


if __name__ == "__main__":
    targets = []
    for a in sys.argv[1:]:
        p = pathlib.Path(a)
        if p.is_dir():
            targets += sorted(q for q in p.iterdir()
                              if q.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"))
        else:
            targets.append(p)
    for t in targets:
        try:
            run(t)
        except Exception as e:
            print(f"\n=== {t}: FAILED {type(e).__name__}: {e}")
