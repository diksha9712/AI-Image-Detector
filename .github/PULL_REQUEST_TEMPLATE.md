## What this changes

## How it was tested

- [ ] `pytest -q` passes
- [ ] The app still starts and analyzes an image with no API key set
- [ ] If a threshold changed, calibration numbers before and after are below

## Calibration numbers, if thresholds moved

| Image set | Score before | Score after |
|---|---|---|
| | | |

## Checklist

- [ ] Any new signal is registered in the branch weight tables in `detectors/router.py`
- [ ] Any new signal has a plain-English explanation string
- [ ] Degenerate inputs (tiny, blank, single-color images) do not crash
- [ ] No API key or secret is included in the diff
