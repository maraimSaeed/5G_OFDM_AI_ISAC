"""CFO impact on QPSK constellation and BER for CP-OFDM."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from config import NFFT, N_USED, CP_LEN, SNR_DB, N_BER_BITS, SEED
from modulation import qpsk_modulate, qpsk_demodulate

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def add_awgn(x, snr_db, rng):
    power = np.mean(np.abs(x) ** 2)
    noise_power = power / (10 ** (snr_db / 10))

    noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(x.shape)
        + 1j * rng.standard_normal(x.shape)
    )
    return x + noise


def create_ofdm_blocks(symbols):
    """Create separate CP-OFDM blocks."""
    symbols = np.asarray(symbols).reshape(-1, N_USED)

    blocks = []
    start_used = (NFFT - N_USED) // 2

    for block in symbols:
        grid = np.zeros(NFFT, dtype=complex)
        grid[start_used:start_used + N_USED] = block

        useful = np.fft.ifft(np.fft.ifftshift(grid)) * np.sqrt(NFFT)
        cp = useful[-CP_LEN:]

        blocks.append(np.concatenate([cp, useful]))

    return np.asarray(blocks)


def apply_cfo_per_symbol(blocks, epsilon):
    """
    Apply normalized CFO independently to each OFDM block.
    Phase is reset at each block to isolate within-symbol ICI.
    """
    sample_index = np.arange(NFFT + CP_LEN)

    cfo_rotation = np.exp(
        1j * 2 * np.pi * epsilon * sample_index / NFFT
    )

    return blocks * cfo_rotation[np.newaxis, :]


def receive_ofdm_blocks(received_blocks):
    """Remove CP and demodulate each OFDM block."""
    start_used = (NFFT - N_USED) // 2
    received_symbols = []

    for block in received_blocks:
        useful = block[CP_LEN:CP_LEN + NFFT]

        grid = np.fft.fftshift(
            np.fft.fft(useful) / np.sqrt(NFFT)
        )

        received_symbols.append(
            grid[start_used:start_used + N_USED]
        )

    return np.asarray(received_symbols)


def compensate_common_phase(rx_blocks, tx_symbols):
    """
    Ideal pilot-assisted common phase correction.
    This isolates the residual ICI caused by CFO.
    """
    corrected = np.empty_like(rx_blocks)

    for k in range(len(rx_blocks)):
        phase_error = np.angle(
            np.sum(rx_blocks[k] * np.conj(tx_symbols[k]))
        )

        corrected[k] = rx_blocks[k] * np.exp(-1j * phase_error)

    return corrected


def run_cfo():

    print("\n========== CARRIER FREQUENCY OFFSET EXPERIMENT ==========")
    print(f"FFT size: {NFFT}")
    print(f"Used subcarriers: {N_USED}")
    print(f"SNR: {SNR_DB} dB")

    rng = np.random.default_rng(SEED + 1)

    bits = rng.integers(
        0, 2, N_BER_BITS, dtype=np.uint8
    )

    bits_per_block = 2 * N_USED
    bits = bits[:(len(bits) // bits_per_block) * bits_per_block]

    tx_symbols = qpsk_modulate(bits)
    tx_symbols = tx_symbols.reshape(-1, N_USED)

    tx_blocks = create_ofdm_blocks(tx_symbols)

    epsilons = [0.0, 0.05, 0.1]

    ber = {}
    constellations = {}

    # Use the same random noise realization for fair comparison.
    clean_reference = tx_blocks
    signal_power = np.mean(np.abs(clean_reference) ** 2)
    noise_power = signal_power / (10 ** (SNR_DB / 10))

    noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(tx_blocks.shape)
        + 1j * rng.standard_normal(tx_blocks.shape)
    )

    for epsilon in epsilons:

        impaired = apply_cfo_per_symbol(tx_blocks, epsilon)
        noisy = impaired + noise

        rx_symbols = receive_ofdm_blocks(noisy)

        # Ideal common phase tracking to isolate ICI.
        rx_corrected = compensate_common_phase(
            rx_symbols, tx_symbols
        )

        rx_bits = qpsk_demodulate(rx_corrected.reshape(-1))

        errors = np.count_nonzero(bits != rx_bits)
        ber[epsilon] = errors / len(bits)

        constellations[epsilon] = rx_corrected.reshape(-1)

        print(
            f"CFO = {epsilon:.2f} x SCS | "
            f"Errors = {errors} | "
            f"BER = {ber[epsilon]:.6e}"
        )

    RESULTS.mkdir(exist_ok=True)

    # -----------------------------------------------------
    # BER PLOT
    # -----------------------------------------------------

    plt.figure(figsize=(8, 5))

    labels = ["0", "0.05", "0.1"]
    values = [ber[x] for x in epsilons]

    plt.bar(labels, values)

    plt.xlabel("Normalized CFO (CFO / Subcarrier Spacing)")
    plt.ylabel("Bit Error Rate (BER)")
    plt.title(f"CFO Effect on BER (SNR = {SNR_DB} dB)")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    path = RESULTS / "partB_cfo_ber.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")

    print(f"Saved: {path}")

    plt.show()
    plt.close()

    # -----------------------------------------------------
    # CONSTELLATION PLOT
    # -----------------------------------------------------

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, epsilon in zip(axes, epsilons):

        points = constellations[epsilon][:2000]

        ax.scatter(
            points.real,
            points.imag,
            s=8,
            alpha=0.5
        )

        ax.set_title(f"CFO = {epsilon:.2f} x SCS")
        ax.set_xlabel("In-phase")
        ax.set_ylabel("Quadrature")
        ax.grid(True)
        ax.set_aspect("equal", adjustable="box")

    fig.suptitle(
        "QPSK Constellation Under CFO (After Common Phase Correction)"
    )

    fig.tight_layout()

    path = RESULTS / "partB_cfo_constellation.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")

    print(f"Saved: {path}")

    plt.show()
    plt.close()

    print("\nCFO experiment completed.")


if __name__ == "__main__":
    run_cfo()