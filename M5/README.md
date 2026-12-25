# M5 final report and reproducibility

From the repository root, use Python 3.11 or 3.12:

```bash
pip install -r requirements.txt
python run_all.py
python run_all.py --image path/to/cropped_ultrasound.png
python run_all.py --metrics-only
```

Default inference uses a synthetic gray image solely to test execution. Supply a lesion crop for meaningful research inference. The model is not clinically validated. The downloaded checkpoint is checked against the original SHA-256 before loading. Saved-prediction verification is not a fresh test evaluation. M4 notebooks are optional research experiments and may require original data, GPU and their documented directory layout.
