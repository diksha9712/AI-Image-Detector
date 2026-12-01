# Contributing

Issues and pull requests are welcome.

## Set up

```bash
git clone https://github.com/Bhooorya/ai-gen-image-detection.git
cd ai-gen-image-detection
python -m venv .venv
```

Activate the environment, then install both the app and the test dependencies:

```bash
pip install -r requirements.txt -r requirements-dev.txt
```

Run the tests. They need no API key and no network:

```bash
pytest -q
```

## How the pieces fit together

`app.py` is thin on purpose. It decodes the upload, calls
`detectors/router.py:run_all`, calls the two Overshoot functions, fuses the numbers,
and returns JSON. All the actual detection logic lives in `detectors/`.

Every detector module exposes an `analyze(...)` function that returns a list of signal
dicts. `detectors/common.py` has the shared helpers: `make_signal` builds the dict,
`sigmoid_score` maps a raw measurement onto a 0 to 1 AI likelihood, and `clamp01`
bounds it.

A signal dict carries its own raw measurement and a human-readable explanation, which
is what makes the output auditable. Do not add a signal that cannot explain itself.

## Adding a new signal

1. Compute your raw measurement inside the relevant module in `detectors/`, or add a
   new module if it is a genuinely new family.
2. Convert it to a 0 to 1 score with `sigmoid_score`, and wrap it with `make_signal`,
   giving it a stable `id`, a `category`, a plain-English `explanation`, and a
   `weight_hint`.
3. Add that `id` to the per-branch weight tables in `detectors/router.py`. A signal
   with no entry silently falls back to a weight of 0.5, so do not skip this.
4. Add a test in `tests/`. Synthetic numpy images are usually enough, and they keep the
   suite offline.
5. Run `python calibrate.py <folder>` on real images before and after to confirm your
   thresholds separate the two classes rather than just moving every score.

## Things to be careful about

- Guard against degenerate inputs. Tiny, blank, and single-color images have already
  caused divide-by-zero and empty-fit crashes, so check array sizes before fitting or
  dividing.
- Keep the app usable with no API key. Anything requiring Overshoot must degrade to a
  clear message, never an exception.
- Never commit a real key. `.env` is gitignored, `.env.example` is the template.
- Do not use em dashes in code, comments, or documentation in this repo.

## Pull requests

Say what you tested on. If you retuned any threshold, include the calibration numbers
before and after. CI runs the tests on Ubuntu and Windows across Python 3.10 and 3.12.
