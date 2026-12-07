"""OFDM BER simulation: AWGN, Project 1 TDL, 3GPP TDL-C and Perfect CSI."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from config import OFDMConfig
from modulation import demodulate, bit_errors
from transmitter import make_grid
from channels import add_awgn, TDL_Channel, load_sionna_tdl


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SNR_DB = np.arange(0, 21, 5)


def calculate_ber(tx_bits, rx_symbols, modulation):
    rx_bits = demodulate(rx_symbols, modulation)
    errors, total = bit_errors(tx_bits, rx_bits)
    return errors / total if total else 0.0


def plot_results(results, title, filename):
    plt.figure(figsize=(9, 5))

    for label, values in results.items():
        plt.semilogy(
            SNR_DB,
            np.maximum(values, 1e-6),
            marker="o",
            label=label
        )

    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title(title)
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    output = RESULTS_DIR / filename
    plt.savefig(output, dpi=200)

    print(f"\nImage saved: {output}")
    plt.show()
    plt.close()


def run_awgn():
    print("\n========== AWGN CHANNEL ==========")

    cfg = OFDMConfig()
    rng = np.random.default_rng(cfg.seed)

    grid, bits = make_grid(cfg, rng)
    results = []

    tx = grid[:, cfg.used_bins]

    for snr in SNR_DB:
        rx = add_awgn(tx, snr, rng)
        ber = calculate_ber(
            bits, rx.reshape(-1), cfg.modulation
        )
        results.append(ber)
        print(f"SNR={snr:2d} dB | BER={ber:.6g}")

    plot_results(
        {"AWGN": results},
        "OFDM BER over AWGN",
        "awgn_ber_vs_snr.png"
    )


def run_tapped():
    print("\n========== PROJECT 1 TDL CHANNEL ==========")

    cfg = OFDMConfig()
    rng = np.random.default_rng(cfg.seed)
    grid, bits = make_grid(cfg, rng)

    results = {}

    for speed in (3, 60, 120):
        channel = TDL_Channel(
            speed_kmh=speed,
            seed=cfg.seed
        )

        H, _ = channel.frequency_response(cfg)
        ber_values = []

        for snr in SNR_DB:
            noise_rng = np.random.default_rng(
                cfg.seed + int(snr) + speed
            )

            received = add_awgn(
                (grid * H)[:, cfg.used_bins],
                snr,
                noise_rng
            )

            H_used = H[:, cfg.used_bins]
            equalized = received / (H_used + 1e-12)

            ber = calculate_ber(
                bits,
                equalized.reshape(-1),
                cfg.modulation
            )

            ber_values.append(ber)

            print(
                f"Speed={speed:3d} km/h | "
                f"SNR={snr:2d} dB | BER={ber:.6g}"
            )

        results[f"TDL {speed} km/h"] = ber_values

    max_delay_samples = channel.max_delay * cfg.sample_rate

    print(f"\nMaximum delay: {channel.max_delay * 1e6:.2f} us")
    print(f"Delay in samples: {max_delay_samples:.2f}")
    print(f"CP length: {cfg.cp_len} samples")

    if cfg.cp_len < np.ceil(max_delay_samples):
        print("WARNING: CP may be too short.")
    else:
        print("CP covers the maximum channel delay.")

    plot_results(
        results,
        "Project 1 TDL: BER vs SNR",
        "project1_tdl_ber_vs_snr.png"
    )


def run_tdlc():
    print("\n========== 3GPP TDL-C CHANNEL ==========")

    cfg = OFDMConfig()
    npz_path = BASE_DIR / "tdlc_channel_data.npz"

    if not npz_path.exists():
        print(f"TDL-C file not found: {npz_path}")
        return

    keys = [
        "tdlc_100ns_3kmh",
        "tdlc_100ns_120kmh",
        "tdlc_300ns_3kmh",
        "tdlc_300ns_120kmh",
    ]

    rng = np.random.default_rng(cfg.seed)
    grid, bits = make_grid(cfg, rng)
    results = {}

    # Shifted frequencies to match the centered OFDM grid.
    frequencies = (
        np.fft.fftshift(
            np.fft.fftfreq(cfg.n_fft, d=1 / cfg.sample_rate)
        )
    )

    for key in keys:
        gains, delays = load_sionna_tdl(npz_path, key)

        gains = np.asarray(gains).squeeze()

        if gains.ndim == 1:
            gains = gains[None, :]

        if gains.ndim > 2:
            gains = gains.reshape(-1, gains.shape[-1])

        n_paths = gains.shape[0]

        if delays is None:
            delay_values = np.zeros(n_paths)
        else:
            delay_values = np.asarray(delays).reshape(-1)

        if len(delay_values) != n_paths:
            delay_values = np.resize(delay_values, n_paths)

        H = np.zeros(
            (cfg.n_symbols, cfg.n_fft),
            dtype=np.complex128
        )

        for symbol in range(cfg.n_symbols):
            sample = min(symbol, gains.shape[-1] - 1)

            for path in range(n_paths):
                H[symbol] += (
                    gains[path, sample]
                    * np.exp(
                        -2j * np.pi
                        * frequencies
                        * delay_values[path]
                    )
                )

        ber_values = []

        for snr in SNR_DB:
            noise_rng = np.random.default_rng(
                cfg.seed + int(snr) + len(key)
            )

            received = add_awgn(
                (grid * H)[:, cfg.used_bins],
                snr,
                noise_rng
            )

            H_used = H[:, cfg.used_bins]
            equalized = received / (H_used + 1e-12)

            ber = calculate_ber(
                bits,
                equalized.reshape(-1),
                cfg.modulation
            )

            ber_values.append(ber)

            print(
                f"{key} | SNR={snr:2d} dB | BER={ber:.6g}"
            )

        results[key] = ber_values

    plot_results(
        results,
        "3GPP TDL-C: BER vs SNR",
        "tdlc_ber_vs_snr.png"
    )


def run_perfect_csi_theory():
    print("\n========== PERFECT CSI vs THEORETICAL BER ==========")

    cfg = OFDMConfig(modulation="QPSK", n_symbols=1000)
    rng = np.random.default_rng(cfg.seed)

    grid, bits = make_grid(cfg, rng)
    tx = grid[:, cfg.used_bins]

    # Four-tap Rayleigh multipath channel.
    delays = np.array([0, 2, 5, 9])
    powers_db = np.array([0, -3, -6, -9])
    powers = 10 ** (powers_db / 10)
    powers = powers / np.sum(powers)

    # Frequencies aligned with the centered OFDM grid.
    frequencies = (
        np.fft.fftshift(np.fft.fftfreq(cfg.n_fft))
        * cfg.sample_rate
    )

    H = np.zeros(
        (cfg.n_symbols, cfg.n_fft),
        dtype=np.complex128
    )

    for path in range(len(delays)):
        tap = (
            rng.standard_normal(cfg.n_symbols)
            + 1j * rng.standard_normal(cfg.n_symbols)
        ) * np.sqrt(powers[path] / 2)

        H += tap[:, None] * np.exp(
            -2j * np.pi
            * frequencies[None, :]
            * delays[path] / cfg.sample_rate
        )

    H_used = H[:, cfg.used_bins]

    simulated_ber = []
    theoretical_ber = []

    per_subcarrier_errors = np.zeros(cfg.n_used)
    per_subcarrier_total = np.zeros(cfg.n_used)

    selected_snr = 10

    for snr in SNR_DB:
        esn0 = 10 ** (snr / 10)
        noise_variance = 1 / esn0

        noise_rng = np.random.default_rng(
            cfg.seed + int(snr) + 100
        )

        noise = np.sqrt(noise_variance / 2) * (
            noise_rng.standard_normal(tx.shape)
            + 1j * noise_rng.standard_normal(tx.shape)
        )

        received = tx * H_used + noise

        # Perfect Channel State Information.
        equalized = received / (H_used + 1e-12)

        ber = calculate_ber(
            bits,
            equalized.reshape(-1),
            cfg.modulation
        )

        # Analytical average QPSK BER in Rayleigh fading.
        ebn0 = esn0 / cfg.bits_per_symbol

        theory = 0.5 * (
            1 - np.sqrt(ebn0 / (1 + ebn0))
        )

        simulated_ber.append(ber)
        theoretical_ber.append(theory)

        print(
            f"SNR={snr:2d} dB | "
            f"Simulated BER={ber:.6g} | "
            f"Theoretical BER={theory:.6g}"
        )

        if snr == selected_snr:
            rx_bits = demodulate(
                equalized.reshape(-1),
                cfg.modulation
            )

            tx_matrix = bits.reshape(
                cfg.n_symbols,
                cfg.n_used,
                cfg.bits_per_symbol
            )

            rx_matrix = rx_bits.reshape(
                cfg.n_symbols,
                cfg.n_used,
                cfg.bits_per_symbol
            )

            per_subcarrier_errors = np.sum(
                tx_matrix != rx_matrix,
                axis=(0, 2)
            )

            per_subcarrier_total[:] = (
                cfg.n_symbols * cfg.bits_per_symbol
            )

    # Figure 1: Simulated BER vs theoretical BER.
    plt.figure(figsize=(9, 5))

    plt.semilogy(
        SNR_DB,
        simulated_ber,
        "o-",
        label="OFDM Simulation (Perfect CSI)"
    )

    plt.semilogy(
        SNR_DB,
        theoretical_ber,
        "s--",
        label="Theoretical Rayleigh BER"
    )

    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title("Perfect CSI: Simulation vs Theory")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()

    output = RESULTS_DIR / "perfect_csi_vs_theory.png"
    plt.savefig(output, dpi=200)
    print(f"Image saved: {output}")
    plt.show()
    plt.close()

    # Figure 2: BER per subcarrier at 10 dB.
    per_subcarrier_ber = (
        per_subcarrier_errors / per_subcarrier_total
    )

    theory_10db = theoretical_ber[
        list(SNR_DB).index(selected_snr)
    ]

    plt.figure(figsize=(10, 5))

    plt.plot(
        np.arange(1, cfg.n_used + 1),
        per_subcarrier_ber,
        ".",
        label="Simulated BER per Subcarrier"
    )

    plt.axhline(
        theory_10db,
        linestyle="--",
        label="Theoretical Average BER"
    )

    plt.xlabel("Used Subcarrier Index")
    plt.ylabel("BER")
    plt.title("Per-Subcarrier BER with Perfect CSI (10 dB)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    output = RESULTS_DIR / "perfect_csi_per_subcarrier.png"
    plt.savefig(output, dpi=200)
    print(f"Image saved: {output}")
    plt.show()
    plt.close()


def main():
    run_awgn()
    run_tapped()
    run_tdlc()
    run_perfect_csi_theory()

    print("\nAll simulations completed.")
    print(f"Results folder: {RESULTS_DIR}")


if __name__ == "__main__":
    main()