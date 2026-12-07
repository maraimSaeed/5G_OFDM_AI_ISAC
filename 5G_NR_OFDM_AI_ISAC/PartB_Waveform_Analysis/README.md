# Part B - Waveform Analysis

This is a standalone Part B implementation. It does not modify Part A.

## Requirements
- Python 3.10+
- NumPy
- Matplotlib

Install once:
```bash
python -m pip install numpy matplotlib
```

## Run
Open this folder in VS Code, open Terminal in this folder, then run:
```bash
python run_all.py
```

The program displays and saves:
- `results/partB_papr_ccdf.png`
- `results/partB_cfo_ber.png`
- `results/partB_cfo_constellation.png`

## What is demonstrated?

### 1. PAPR CCDF
The CCDF is the probability that PAPR exceeds a given threshold. DFT-s-OFDM applies DFT spreading before subcarrier mapping, making its waveform more single-carrier-like and generally reducing envelope peaks compared with CP-OFDM. Lower PAPR allows a handset power amplifier to operate more efficiently with less back-off, improving uplink power efficiency and potentially coverage at the cell edge. 5G NR supports transform-precoded (DFT-s-OFDM) uplink transmissions. For 6G, low-PAPR waveforms remain a relevant design option for coverage- and energy-limited uplinks; this is a design motivation, not a claim that a final 6G standard has already mandated DFT-s-OFDM.

### 2. Carrier-frequency offset
The normalized CFO is `epsilon = CFO / subcarrier spacing`. CFO introduces a phase rotation over time and destroys subcarrier orthogonality, causing inter-carrier interference (ICI). As normalized CFO increases from 0 to 0.05 and 0.1, constellation points spread/rotate and BER generally increases.

### Why wider subcarrier spacing at mmWave?
For the same absolute oscillator frequency error in Hz, a wider subcarrier spacing makes the normalized CFO smaller. This reduces the relative CFO impairment and helps preserve subcarrier orthogonality. Wider spacing can also be useful at high carrier frequencies where phase noise and Doppler effects become more challenging. Actual numerology selection depends on the deployment and channel conditions; not every mmWave system uses one identical spacing.

## Notes
- PAPR uses 4x oversampling to better capture inter-sample peaks.
- The CFO experiment uses QPSK, AWGN, and a CP-OFDM receiver without CFO correction, so it isolates the effect of residual CFO.
- BER values are simulation results for the configured seed and SNR, not universal constants.
