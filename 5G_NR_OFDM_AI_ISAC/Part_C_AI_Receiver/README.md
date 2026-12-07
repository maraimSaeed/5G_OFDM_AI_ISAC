# Part C - AI-native channel estimator

## Setup (Windows PowerShell)
```powershell
cd Part_C_AI_Receiver
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Optional longer run:
```powershell
python main.py --epochs 20 --train-samples 5000 --test-samples 300
```

## What it does
- Creates LS pilot estimates on a 14 x 72 time-frequency resource grid.
- Trains a small CNN using representative TDL-A and TDL-C fading profiles.
- Tests generalisation on unseen TDL-B and TDL-D profiles.
- Compares LS interpolation, profile-aware LMMSE, and CNN using channel MSE and equalized QPSK BER.
- Reports trainable parameter count and saves model/metrics/plots in `results/`.

## Important scope note
This is a self-contained educational TDL-style simulator with representative PDPs.
It is not a bit-exact 3GPP TR 38.901 or Sionna implementation. If the assignment
requires exact standardized TDL profiles, replace the profile tables and channel
generation with the official Sionna TDL implementation and document its version.
