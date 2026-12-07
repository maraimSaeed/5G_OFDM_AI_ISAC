"""PAPR CCDF comparison of CP-OFDM and DFT-s-OFDM."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from config import N_USED, N_PAPR_SYMBOLS, OVERSAMPLING, SEED
from modulation import qpsk_modulate
from waveform import ofdm_modulate, dft_s_ofdm_modulate, papr_db

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

def run_papr():
    rng = np.random.default_rng(SEED)
    papr_cp, papr_dft = [], []
    for _ in range(N_PAPR_SYMBOLS):
        bits = rng.integers(0, 2, 2 * N_USED, dtype=np.uint8)
        symbols = qpsk_modulate(bits)
        papr_cp.append(papr_db(ofdm_modulate(symbols, OVERSAMPLING)))
        papr_dft.append(papr_db(dft_s_ofdm_modulate(symbols, OVERSAMPLING)))

    papr_cp = np.asarray(papr_cp)
    papr_dft = np.asarray(papr_dft)
    thresholds = np.linspace(0, 13, 131)
    ccdf_cp = np.array([np.mean(papr_cp > x) for x in thresholds])
    ccdf_dft = np.array([np.mean(papr_dft > x) for x in thresholds])

    RESULTS.mkdir(exist_ok=True)
    plt.figure(figsize=(8.5, 5.5))
    plt.semilogy(thresholds, np.maximum(ccdf_cp, 1/N_PAPR_SYMBOLS),
                 label="CP-OFDM", linewidth=2)
    plt.semilogy(thresholds, np.maximum(ccdf_dft, 1/N_PAPR_SYMBOLS),
                 label="DFT-s-OFDM", linewidth=2)
    plt.xlabel("PAPR threshold (dB)")
    plt.ylabel("CCDF = P(PAPR > threshold)")
    plt.title("PAPR CCDF: CP-OFDM vs DFT-s-OFDM")
    plt.grid(True, which="both", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    path = RESULTS / "partB_papr_ccdf.png"
    plt.savefig(path, dpi=300)
    print(f"Average PAPR | CP-OFDM: {papr_cp.mean():.2f} dB")
    print(f"Average PAPR | DFT-s-OFDM: {papr_dft.mean():.2f} dB")
    print(f"Saved: {path}")
    plt.show()
    plt.close()

if __name__ == "__main__":
    run_papr()
