# Part A — Baseline 5G-NR-style OFDM link

## Setup
Open PowerShell in this folder and run:

```powershell
python -m pip install -r requirements.txt
```

## Run everything
```powershell
python run_all.py
```

Every plot is saved in `results/` and also displayed with `plt.show()`.

## Included experiments
- TX/RX bit-exact loopback for μ = 0, 1, 3 and QPSK/16-QAM/64-QAM.
- AWGN BER.
- Project tapped-delay-line multipath BER with perfect CSI equalization.
- CP-length comparison showing the impact of insufficient CP.
- Comb-pilot channel estimation: frequency spacing 4 and time spacing 7, LS interpolation and an LMMSE-inspired covariance-weighted smoother.
- Sionna 3GPP TDL-C channel configurations: 100/300 ns and 3/120 km/h, loaded from `tdlc_channel_data.npz`.

## TDL-C data file
Place `tdlc_channel_data.npz` in the same folder as `simulation.py`. The file should contain:
`tdlc_100ns_3kmh`, `tdlc_100ns_3kmh_delays`,
`tdlc_100ns_120kmh`, `tdlc_100ns_120kmh_delays`,
`tdlc_300ns_3kmh`, `tdlc_300ns_3kmh_delays`,
`tdlc_300ns_120kmh`, `tdlc_300ns_120kmh_delays`.

The TDL-C BER experiment uses Sionna path gains and continuous path delays to build a per-subcarrier channel response, then applies perfect-CSI one-tap equalization. This is a frequency-domain block-fading approximation using the exported path-gain samples; it does not model intra-symbol Doppler ICI.

## Important engineering notes
- This is a reproducible educational baseline, not a certified 3GPP NR PHY implementation.
- The normal CP length is approximated as a fixed fraction of FFT size for this project baseline; exact NR normal-CP symbol-dependent lengths are not implemented.
- The LMMSE estimator is implemented as a covariance-weighted 2-D smoother, not a full matrix-inversion LMMSE solution. It is labelled accordingly in output.
- The CP experiment compares a CP longer than the channel memory against a deliberately short CP.
