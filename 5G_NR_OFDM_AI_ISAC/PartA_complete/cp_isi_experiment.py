"""Demonstrate the ISI error floor caused by an insufficient cyclic prefix."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from config import OFDMConfig
from transmitter import make_grid, ofdm_modulate
from modulation import demodulate, bit_errors

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def run_cp_experiment(
    snr_db=(0, 5, 10, 15, 20, 25, 30),
    n_symbols=1200,
    seed=11,
):
    cfg = OFDMConfig(
        n_symbols=n_symbols,
        modulation="QPSK",
        n_fft=256,
        n_used=200,
    )

    rng = np.random.default_rng(seed)
    grid, bits = make_grid(cfg, rng)

    # Same multipath TDL channel for both CP experiments.
    delays = np.array([0, 5, 10, 16])
    powers_db = np.array([0, -3, -6, -9], dtype=float)

    powers = 10 ** (powers_db / 10)
    powers /= powers.sum()

    taps = (
        rng.standard_normal(len(delays))
        + 1j * rng.standard_normal(len(delays))
    ) * np.sqrt(powers / 2)

    # Required comparison: sufficient CP versus insufficient CP.
    cp_settings = {
        "CP=16 (sufficient)": 16,
        "CP=4 (short)": 4,
    }

    curves = {name: [] for name in cp_settings}

    active = cfg.used_bins

    # Perfect channel knowledge.
    frequencies = np.fft.fftshift(np.fft.fftfreq(cfg.n_fft))

    channel_response = np.zeros(cfg.n_fft, dtype=complex)

    for delay, tap in zip(delays, taps):
        channel_response += tap * np.exp(
            -2j * np.pi * frequencies * delay
        )

    # Use the same reference received-signal power for both CP cases.
    reference_received = grid[:, active] * channel_response[active]
    signal_power = np.mean(np.abs(reference_received) ** 2)

    for label, cp in cp_settings.items():

        # Generate the complete transmitted OFDM stream.
        tx, _ = ofdm_modulate(grid, cfg, cp_len=cp)

        # Apply the channel to the complete continuous stream.
        rx = np.zeros(
            len(tx) + int(delays.max()),
            dtype=complex,
        )

        for delay, tap in zip(delays, taps):
            rx[delay:delay + len(tx)] += tap * tx

        # Keep the received samples corresponding to the transmitted frame.
        rx = rx[:len(tx)]

        # Separate the received stream into OFDM blocks.
        blocks = rx.reshape(n_symbols, cfg.n_fft + cp)

        # Remove the cyclic prefix.
        useful = blocks[:, cp:]

        # OFDM demodulation.
        received_grid = (
            np.fft.fftshift(
                np.fft.fft(useful, axis=1),
                axes=1,
            ) / np.sqrt(cfg.n_fft)
        )

        for snr_index, snr in enumerate(snr_db):

            noise_variance = signal_power / (10 ** (snr / 10))

            # Use reproducible noise for a fair comparison.
            noise_rng = np.random.default_rng(seed + 1000 + snr_index)

            noise = np.sqrt(noise_variance / 2) * (
                noise_rng.standard_normal(received_grid.shape)
                + 1j * noise_rng.standard_normal(received_grid.shape)
            )

            noisy_grid = received_grid + noise

            # Perfect CSI frequency-domain equalization.
            equalized = (
                noisy_grid[:, active]
                / (channel_response[active] + 1e-12)
            )

            detected_bits = demodulate(
                equalized.reshape(-1),
                "QPSK",
            )

            errors, total = bit_errors(bits, detected_bits)
            ber = errors / total

            curves[label].append(ber)

            print(
                f"{label:22s} | SNR={snr:2d} dB | "
                f"Errors={errors} | BER={ber:.6g}"
            )

    # Plot BER versus SNR.
    plt.figure(figsize=(8, 5))

    for label, values in curves.items():
        plt.plot(
            snr_db,
            values,
            marker="o",
            label=label,
        )

    plt.yscale("log")
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title("Effect of Cyclic Prefix Length on BER")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output_path = RESULTS / "cp_length_ber_comparison.png"

    plt.savefig(output_path, dpi=180)
    plt.show()
    plt.close()

    print(f"Saved: {output_path}")

    return curves


if __name__ == "__main__":
    run_cp_experiment()