"""2-D comb-pilot channel estimation: LS interpolation vs LMMSE."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def correlation_matrices(n_sym, n_sc):
    # Correlation model used both to generate and estimate the channel.
    df = np.abs(np.arange(n_sc)[:, None] - np.arange(n_sc)[None, :])
    dt = np.abs(np.arange(n_sym)[:, None] - np.arange(n_sym)[None, :])

    r_f = np.exp(-df / 40.0)
    r_t = np.exp(-dt / 25.0)
    return r_t, r_f


def generate_channel(rng, r_t, r_f):
    lt = np.linalg.cholesky(r_t + 1e-10 * np.eye(len(r_t)))
    lf = np.linalg.cholesky(r_f + 1e-10 * np.eye(len(r_f)))

    w = (
        rng.standard_normal((len(r_t), len(r_f)))
        + 1j * rng.standard_normal((len(r_t), len(r_f)))
    ) / np.sqrt(2.0)

    return lt @ w @ lf.T


def ls_interpolation(y_pilot, pilot_symbols, pilot_sc, n_sym, n_sc):
    """LS at pilot REs, followed by linear interpolation in frequency/time."""
    all_sc = np.arange(n_sc)
    all_sym = np.arange(n_sym)

    at_pilot_times = np.empty((len(pilot_symbols), n_sc), dtype=complex)

    for i in range(len(pilot_symbols)):
        at_pilot_times[i] = (
            np.interp(all_sc, pilot_sc, y_pilot[i].real)
            + 1j * np.interp(all_sc, pilot_sc, y_pilot[i].imag)
        )

    estimate = np.empty((n_sym, n_sc), dtype=complex)

    for k in range(n_sc):
        estimate[:, k] = (
            np.interp(all_sym, pilot_symbols, at_pilot_times[:, k].real)
            + 1j * np.interp(all_sym, pilot_symbols, at_pilot_times[:, k].imag)
        )

    return estimate


def lmmse_estimation(
    y_pilot,
    pilot_symbols,
    pilot_sc,
    r_t,
    r_f,
    noise_variance,
):
    """
    Separable 2-D LMMSE estimator for a rectangular comb-pilot grid.
    """
    r_t_pp = r_t[np.ix_(pilot_symbols, pilot_symbols)]
    r_f_pp = r_f[np.ix_(pilot_sc, pilot_sc)]

    # Eigen-decomposition of the time and frequency pilot covariances.
    eig_t, u_t = np.linalg.eigh(r_t_pp)
    eig_f, u_f = np.linalg.eigh(r_f_pp)

    # LMMSE shrinkage in the joint eigen-domain.
    y_transformed = u_t.T @ y_pilot @ u_f
    variance_grid = eig_t[:, None] * eig_f[None, :]
    shrinkage = variance_grid / (variance_grid + noise_variance)

    pilot_estimate = u_t @ (shrinkage * y_transformed) @ u_f.T

    # Conditional LMMSE interpolation from pilot positions to all REs.
    r_t_all_p = r_t[:, pilot_symbols]
    r_f_p_all = r_f[np.ix_(pilot_sc, np.arange(r_f.shape[0]))]

    temp = np.linalg.solve(r_t_pp, pilot_estimate)
    temp = r_t_all_p @ temp

    estimate = np.linalg.solve(r_f_pp, temp.T).T @ r_f_p_all
    return estimate


def qpsk_ber(received, h_est, bit_grid, data_mask):
    equalized = received / (h_est + 1e-12)

    detected = np.empty_like(bit_grid)
    detected[:, :, 0] = (equalized.real < 0).astype(np.uint8)
    detected[:, :, 1] = (equalized.imag < 0).astype(np.uint8)

    errors = np.count_nonzero(detected[data_mask] != bit_grid[data_mask])
    total = 2 * np.count_nonzero(data_mask)
    return errors / total


def run_channel_estimation(
    snr_db=(0, 5, 10, 15, 20, 25),
    n_sym=140,
    n_sc=200,
    pilot_freq_spacing=4,
    pilot_time_spacing=7,
    seed=7,
):
    rng = np.random.default_rng(seed)

    pilot_sc = np.arange(0, n_sc, pilot_freq_spacing)
    pilot_symbols = np.arange(0, n_sym, pilot_time_spacing)

    r_t, r_f = correlation_matrices(n_sym, n_sc)
    h = generate_channel(rng, r_t, r_f)

    # Random QPSK information bits.
    bits = rng.integers(0, 2, n_sym * n_sc * 2, dtype=np.uint8)
    bit_grid = bits.reshape(n_sym, n_sc, 2)

    data = (
        (1 - 2 * bit_grid[:, :, 0].astype(float))
        + 1j * (1 - 2 * bit_grid[:, :, 1].astype(float))
    ) / np.sqrt(2.0)

    pilot_value = (1 + 1j) / np.sqrt(2.0)
    tx = data.copy()
    tx[np.ix_(pilot_symbols, pilot_sc)] = pilot_value

    noiseless_received = h * tx

    data_mask = np.ones((n_sym, n_sc), dtype=bool)
    data_mask[np.ix_(pilot_symbols, pilot_sc)] = False

    ber_ls, ber_lmmse, ber_perfect = [], [], []
    mse_ls, mse_lmmse = [], []

    # Reuse the same noise realization for all three receivers at each SNR.
    for snr in snr_db:
        noise_variance = (
            np.mean(np.abs(noiseless_received) ** 2)
            / (10.0 ** (snr / 10.0))
        )

        noise = np.sqrt(noise_variance / 2.0) * (
            rng.standard_normal((n_sym, n_sc))
            + 1j * rng.standard_normal((n_sym, n_sc))
        )
        received = noiseless_received + noise

        y_pilot = (
            received[np.ix_(pilot_symbols, pilot_sc)] / pilot_value
        )

        h_ls = ls_interpolation(
            y_pilot, pilot_symbols, pilot_sc, n_sym, n_sc
        )

        h_lmmse = lmmse_estimation(
            y_pilot,
            pilot_symbols,
            pilot_sc,
            r_t,
            r_f,
            noise_variance,
        )

        ber_ls.append(qpsk_ber(received, h_ls, bit_grid, data_mask))
        ber_lmmse.append(qpsk_ber(received, h_lmmse, bit_grid, data_mask))
        ber_perfect.append(qpsk_ber(received, h, bit_grid, data_mask))

        mse_ls.append(np.mean(np.abs(h_ls - h) ** 2))
        mse_lmmse.append(np.mean(np.abs(h_lmmse - h) ** 2))

        print(
            f"SNR={snr:2d} dB | "
            f"BER LS={ber_ls[-1]:.6g} | "
            f"BER LMMSE={ber_lmmse[-1]:.6g} | "
            f"BER Perfect={ber_perfect[-1]:.6g} | "
            f"MSE LS={mse_ls[-1]:.6g} | "
            f"MSE LMMSE={mse_lmmse[-1]:.6g}"
        )

    def save_plot(x, curves, title, ylabel, filename):
        plt.figure(figsize=(8, 5))

        for label, values in curves.items():
            plt.plot(x, values, marker="o", label=label)

        plt.yscale("log")
        plt.xlabel("SNR (dB)")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()

        path = RESULTS / filename
        plt.savefig(path, dpi=180)
        plt.show()
        plt.close()
        print(f"Saved: {path}")

    save_plot(
        snr_db,
        {
            "LS interpolation": ber_ls,
            "LMMSE": ber_lmmse,
            "Perfect CSI": ber_perfect,
        },
        "Channel Estimation BER vs SNR",
        "BER",
        "channel_estimation_ber_vs_snr.png",
    )

    save_plot(
        snr_db,
        {
            "LS interpolation": mse_ls,
            "LMMSE": mse_lmmse,
        },
        "Channel Estimation MSE vs SNR",
        "MSE",
        "channel_estimation_mse_vs_snr.png",
    )

    return {
        "ber_ls": ber_ls,
        "ber_lmmse": ber_lmmse,
        "ber_perfect": ber_perfect,
        "mse_ls": mse_ls,
        "mse_lmmse": mse_lmmse,
    }


if __name__ == "__main__":
    run_channel_estimation()