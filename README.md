# AI-Generated Image Detector

**Upload an image, find out if it was made by AI, and see exactly why.**

[![CI](https://github.com/Bhooorya/ai-gen-image-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Bhooorya/ai-gen-image-detection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

Most detectors hand you a number and no reasoning. This one runs a set of classical
forensic tests on the actual pixels, shows you each measurement it took, and then has
a vision-language model look at the picture and explain the verdict in plain English.
When the evidence disagrees, it says so instead of pretending to be sure.

It is a local web app. Drop in an image, get a verdict in a few seconds.

## Run it in 3 steps

You need Python 3.10 or newer. Nothing else.

**1. Get the code and install**

```bash
git clone https://github.com/Bhooorya/ai-gen-image-detection.git
cd ai-gen-image-detection
pip install -r requirements.txt
```

**2. Start it**

```bash
python app.py
```

On Windows you can also just double-click `run.bat`.

**3. Use it**

Your browser opens at http://127.0.0.1:5001 on its own. Drop an image in. Done.

### About the API key

The app works with no key at all. You get every forensic detector, all the raw
measurements, and a score.

Adding an [Overshoot.ai](https://overshoot.ai/) key turns on two extra things: an AI
model that visually inspects the image, and the plain-English write-up. To add one,
copy `.env.example` to `.env` and paste your key in:

```bash
cp .env.example .env
```

The `.env` file is gitignored, so your key never gets uploaded anywhere.

## How it decides

```
                        ┌──────────────────────────────────────────────┐
 upload ──► branch      │  faces     - face symmetry, skin texture     │
            router ───► │  scenes    - general profile                 │──┐
            (OpenCV)    │  documents - metadata/noise weighted profile │  │
                        └──────────────────────────────────────────────┘  │
                                                                          ▼
   signals (all branches):                                     damped log-odds
     - FFT spectral decay slope + periodic grid peaks  (GAN)      ensemble
     - noise residual statistics: level, airbrushed               (0-100%)
       regions, uniformity, RGB correlation      (diffusion)          │
     - Benford's law test on block DCT coefficients                   ▼
     - color saturation / sharpness statistics            ┌──────────────────────┐
     - EXIF / PNG chunk / C2PA provenance forensics       │ fusion: 0.6 x algo   │
                                                          │       + 0.4 x VLM    │──► verdict
   Overshoot.ai VLM layer:                                └──────────────────────┘
     1. a VLM examines the image itself (structured JSON:            │
        verdict, confidence, per element observations)               ▼
     2. a second call reads all the numbers and writes      plain-English analysis
        the plain-English analysis shown to the user           shown to the user
```

The idea behind the design: rather than one blanket model for every image, the picture
is routed to a specialised detector profile first, because the tells differ. A GAN face
gives itself away through unnatural symmetry, a diffusion landscape through its noise
signature, a fake document through metadata and flat texture.

### The three detector families

| Family | Target | Signals |
|---|---|---|
| **Frequency domain** ([`detectors/frequency.py`](detectors/frequency.py)) | GAN and upsampler fingerprints | Radially averaged FFT power spectrum decay slope (natural photos are close to 1/f^2; measured real images land around -2.6 to -3.2, the AI set around -1.6 to -2.4), high frequency energy share, periodic grid peak detection with JPEG harmonic masking |
| **Noise pattern** ([`detectors/noise.py`](detectors/noise.py)) | Diffusion outputs | High pass residual sigma (cameras: 1.5 to 6), fraction of zero-noise "airbrushed" blocks, block variance uniformity, and **RGB residual correlation**. Painted-on grain is about 0.98 correlated across channels while real demosaiced sensor noise is not, which was the strongest single cue in calibration |
| **Faces** ([`detectors/faces.py`](detectors/faces.py)) | GAN faces, physical consistency | A Haar cascade routes the image to the face branch, then left/right mirror correlation (GAN faces are unnaturally symmetric) and skin-region noise compared against frame noise (the porcelain skin tell) |

Two more feed every branch: [`detectors/texture.py`](detectors/texture.py) runs a
Benford's law chi-squared test on block DCT first digits plus saturation and sharpness
statistics, and [`detectors/metadata.py`](detectors/metadata.py) reads camera EXIF and
generator tags such as Stable Diffusion `parameters` chunks, ComfyUI `prompt` chunks,
and C2PA `trainedAlgorithmicMedia`. Metadata is hard evidence and overrides the
ensemble.

### How the signals are combined

Signals are fused per branch with damped log-odds pooling in
[`detectors/router.py`](detectors/router.py). An artifact that is **found** counts
fully, while an artifact that is **absent** counts only 20 percent. That asymmetry is
deliberate: different generators leave different tells, so not finding one particular
artifact is weak evidence of authenticity, not proof of it.

Metadata is the exception and works both ways, since genuine camera EXIF actively
lowers the score. The final verdict is 0.6 times the algorithm ensemble plus 0.4 times
the vision model's opinion.

## What the results mean

| Score | Label |
|---|---|
| 80 to 100 | Very likely AI-generated |
| 60 to 79 | Likely AI-generated |
| 45 to 59 | Uncertain |
| 25 to 44 | Probably real |
| 1 to 24 | Likely real |

## Tuning the thresholds yourself

```bash
python calibrate.py path/to/folder-of-images
```

That runs the algorithmic pipeline only, with no API calls, and prints every raw
metric for each image so you can see where the thresholds should sit for your own data.

## Calibration snapshot

The current thresholds were tuned on a small labelled set of known AI-generated images
against camera-shot reference images. After tuning, the AI set scored 54 to 84 percent
while camera-like reference images scored 11 to 23 percent.

Obvious 3D renders flagged high, which is correct: they genuinely are synthetic, and
the vision layer is what separates "synthetic" from "AI-generated". One case is worth
repeating because it shows the design working. An image labelled AI turned out to be a
real photo of a screen, complete with moire and a mouse cursor. The algorithms said 83
percent, the vision model said 5 percent, and the fused verdict honestly reported the
conflict as "Uncertain" rather than picking a side.

## Project layout

| Path | What it is |
|---|---|
| `app.py` | Flask server, the `/api/analyze` endpoint, and the fusion step |
| `detectors/router.py` | Branch routing and the log-odds ensemble |
| `detectors/frequency.py` | FFT spectral analysis, the GAN branch |
| `detectors/noise.py` | Noise residual statistics, the diffusion branch |
| `detectors/faces.py` | Face detection, symmetry, and skin texture |
| `detectors/texture.py` | Benford's law, saturation, sharpness |
| `detectors/metadata.py` | EXIF, PNG chunk, and C2PA provenance forensics |
| `overshoot_client.py` | Overshoot.ai client: visual inspection and the summary layer |
| `calibrate.py` | Prints raw metrics over a folder, used for threshold tuning |
| `static/index.html` | The whole front end, one file, no build step |
| `tests/` | Offline tests that need no API key and no network |

## Troubleshooting

**`ModuleNotFoundError: No module named 'cv2'`**
The install did not finish. Run `pip install -r requirements.txt` again and read the
output for errors.

**`ImportError: libGL.so.1` on Linux**
OpenCV needs system graphics libraries. Install them with
`sudo apt-get install -y libgl1 libglib2.0-0`.

**The page does not open, or the port is busy**
Something else is on port 5001. The app detects an instance already running and just
opens your browser to it. If that is not what you want, stop the other process, or
change the port at the bottom of `app.py`.

**The analysis appears but there is no plain-English write-up**
No API key was found. Check http://127.0.0.1:5001/api/health, which reports whether the
key loaded and which file it came from. Everything else still works without it.

**"No model attempted" or a model error in the results**
The Overshoot models in the fallback chain were all unavailable. Check
https://api.overshoot.ai/v1/models for what is live, then set
`OVERSHOOT_INSPECT_MODELS` in your `.env` to a model that is ready.

## Honest limitations

- The classical signals are heuristics with hand-tuned thresholds calibrated on a small
  sample. They are the explainable layer, not a benchmark-grade classifier, and you
  should not treat any single score as proof.
- Heavy JPEG recompression and social media re-encoding wash out the frequency and
  noise evidence. Metadata is trivially strippable. The vision model partially
  compensates for both.
- Highly stylised real photography, 3D renders, and heavy retouching can all read as
  synthetic, because in a real sense they are.

Planned next: a learned CNN and Vision Transformer ensemble per branch, trained and
benchmarked on FaceForensics++ and GenImage, with these classical signals kept as
auxiliary input features.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
