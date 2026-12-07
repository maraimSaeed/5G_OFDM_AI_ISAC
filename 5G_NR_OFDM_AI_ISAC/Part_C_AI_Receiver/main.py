"""
Part C - AI-native OFDM Channel Estimator

Training: representative TDL-A and TDL-C profiles
Testing:  representative TDL-B and TDL-D profiles

CNN input:
    LS pilot observations (real, imaginary), pilot mask,
    and a noise-variance map.

CNN output:
    Full time-frequency channel grid (real, imaginary).

Comparisons:
    LS bilinear-style separable linear interpolation,
    profile-aware LMMSE, and CNN.

Important:
    The TDL profiles are representative teaching approximations,
    not bit-exact 3GPP TDL implementations.
    LMMSE is given the test profile and speed, so it is a
    profile-aware/model-aware benchmark rather than a blind method.
"""

from pathlib import Path
import argparse
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

T = 14
F = 72

PILOT_T = 2
PILOT_F = 6

SCS_HZ = 30e3
CARRIER_HZ = 3.5e9
SYMBOL_SECONDS = 1.0 / SCS_HZ

SNR_DB = 15.0
NOISE_VAR = 10 ** (-SNR_DB / 10)
SEED = 7

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. REPRESENTATIVE TDL PROFILES
# ============================================================

PROFILES = {
    "A": (
        np.array([0, 30, 70, 90, 110, 190, 410, 730]),
        np.array([0.0, -1.5, -4.5, -7.0, -8.0, -9.5, -13.0, -18.0])
    ),
    "B": (
        np.array([0, 100, 200, 300, 500, 800, 1200, 1800]),
        np.array([0.0, -2.0, -4.0, -6.0, -8.0, -10.0, -13.0, -17.0])
    ),
    "C": (
        np.array([0, 20, 50, 80, 120, 200, 350, 600, 900]),
        np.array([-1.0, 0.0, -2.0, -4.0, -6.0, -8.0, -10.0, -14.0, -18.0])
    ),
    "D": (
        np.array([0, 50, 100, 200, 400, 700, 1100, 1600, 2200]),
        np.array([0.0, -1.0, -3.0, -5.0, -7.0, -9.0, -11.0, -14.0, -18.0])
    )
}


def get_profile(name):
    delays_ns, powers_db = PROFILES[name]
    delays = delays_ns * 1e-9
    powers = 10 ** (powers_db / 10)
    powers = powers / np.sum(powers)
    return delays, powers


# ============================================================
# 3. PILOT GRID
# ============================================================

def pilot_mask():
    mask = np.zeros((T, F), dtype=bool)
    mask[::PILOT_T, ::PILOT_F] = True
    return mask


MASK = pilot_mask()
PILOT_IDX = np.flatnonzero(MASK.reshape(-1))


# ============================================================
# 4. CHANNEL GENERATION
# ============================================================

def make_channel(name, rng, speed_kmh):
    delays, powers = get_profile(name)

    fd = (speed_kmh / 3.6) * CARRIER_HZ / 3e8

    h = np.zeros((T, F), dtype=np.complex128)
    times = np.arange(T) * SYMBOL_SECONDS
    freqs = (np.arange(F) - F / 2) * SCS_HZ
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)

    for delay, power in zip(delays, powers):
        phases = rng.uniform(0, 2 * np.pi, len(angles))
        tap_signal = np.zeros(T, dtype=np.complex128)

        for phase, angle in zip(phases, angles):
            tap_signal += np.exp(
                1j * (
                    2 * np.pi * fd * np.cos(angle) * times
                    + phase
                )
            )

        tap_signal /= np.sqrt(len(angles))

        frequency_response = np.exp(-2j * np.pi * freqs * delay)

        h += (
            np.sqrt(power)
            * tap_signal[:, None]
            * frequency_response[None, :]
        )

    return h.astype(np.complex64)


# ============================================================
# 5. LS OBSERVATION AND CNN INPUT
# ============================================================

def observe(h, rng):
    noise_var = NOISE_VAR
    noise = np.sqrt(noise_var / 2) * (
        rng.standard_normal(h.shape)
        + 1j * rng.standard_normal(h.shape)
    )

    received = h + noise

    ls = np.zeros_like(h)
    ls[MASK] = received[MASK]

    return ls, noise_var


def make_cnn_input(ls, noise_var):
    """Four channels: LS real, LS imag, pilot mask, noise variance."""
    noise_map = np.full((T, F), noise_var, dtype=np.float32)

    return np.stack([
        ls.real.astype(np.float32),
        ls.imag.astype(np.float32),
        MASK.astype(np.float32),
        noise_map
    ])


# ============================================================
# 6. DATASET
# ============================================================

class ChannelDataset(Dataset):
    def __init__(self, count, profiles, seed):
        self.count = count
        self.profiles = profiles
        self.seed = seed

    def __len__(self):
        return self.count

    def __getitem__(self, idx):
        rng = np.random.default_rng(self.seed + idx)
        name = self.profiles[idx % len(self.profiles)]
        speed = float(rng.choice([3, 60, 120]))

        h = make_channel(name, rng, speed)
        ls, noise_var = observe(h, rng)

        x = make_cnn_input(ls, noise_var)
        y = np.stack([h.real, h.imag]).astype(np.float32)

        return (
            torch.from_numpy(x),
            torch.from_numpy(y)
        )


# ============================================================
# 7. CNN MODEL
# ============================================================

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 2, kernel_size=3, padding=1)
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 8. LS INTERPOLATION
# ============================================================

def interp_axis(values, known, axis, size):
    arr = np.moveaxis(values, axis, -1)

    output = np.empty(
        arr.shape[:-1] + (size,),
        dtype=np.complex64
    )

    xp = np.asarray(known, dtype=float)
    xnew = np.arange(size)

    flat_arr = arr.reshape(-1, arr.shape[-1])
    flat_out = output.reshape(-1, size)

    for i, row in enumerate(flat_arr):
        flat_out[i] = (
            np.interp(xnew, xp, row.real)
            + 1j * np.interp(xnew, xp, row.imag)
        )

    return np.moveaxis(output, -1, axis)


def ls_interpolate(ls):
    t_known = np.arange(0, T, PILOT_T)
    f_known = np.arange(0, F, PILOT_F)

    rows = ls[t_known][:, f_known]

    freq_full = interp_axis(
        rows,
        f_known,
        axis=1,
        size=F
    )

    return interp_axis(
        freq_full,
        t_known,
        axis=0,
        size=T
    )


# ============================================================
# 9. LMMSE COVARIANCE
# ============================================================

def covariance(name, speed_kmh):
    delays, powers = get_profile(name)

    fd = (speed_kmh / 3.6) * CARRIER_HZ / 3e8

    times = np.arange(T) * SYMBOL_SECONDS
    freqs = (np.arange(F) - F / 2) * SCS_HZ

    dt = times[:, None] - times[None, :]
    df = freqs[:, None] - freqs[None, :]

    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)

    temporal = np.mean(
        np.exp(
            1j * 2 * np.pi
            * fd
            * dt[..., None]
            * np.cos(angles)
        ),
        axis=-1
    )

    frequency = np.zeros((F, F), dtype=np.complex128)

    for delay, power in zip(delays, powers):
        frequency += power * np.exp(-2j * np.pi * df * delay)

    # Correct Kronecker ordering for flattened (time, frequency) grids:
    # R[(t,f),(t',f')] = temporal[t,t'] * frequency[f,f'].
    return np.einsum(
        "ab,cd->acbd",
        temporal,
        frequency
    ).reshape(T * F, T * F)


def lmmse_estimate(ls, noise_var, name, speed_kmh):
    R = covariance(name, speed_kmh)

    Rpp = R[np.ix_(PILOT_IDX, PILOT_IDX)]
    Rhp = R[:, PILOT_IDX]

    regularized = (
        Rpp
        + noise_var * np.eye(len(PILOT_IDX))
    )

    pilot_values = ls.reshape(-1)[PILOT_IDX]

    # Solve A.T @ W.T = R_hp.T to avoid explicitly inverting A.
    weights = np.linalg.solve(
        regularized.T,
        Rhp.T
    ).T

    estimate = weights @ pilot_values
    return estimate.reshape(T, F).astype(np.complex64)


# ============================================================
# 10. METRICS AND FAIR BER COMPARISON
# ============================================================

def complex_mse(reference, estimate):
    return float(np.mean(np.abs(reference - estimate) ** 2))


def generate_qpsk_test(h_true, rng):
    bits = rng.integers(0, 2, (T, F, 2))

    tx = (
        (1 - 2 * bits[..., 0])
        + 1j * (1 - 2 * bits[..., 1])
    ) / np.sqrt(2)

    noise = np.sqrt(NOISE_VAR / 2) * (
        rng.standard_normal((T, F))
        + 1j * rng.standard_normal((T, F))
    )

    rx = h_true * tx + noise
    return bits, rx


def ber_from_shared_observation(bits, rx, h_est):
    eq = rx / (h_est + 1e-8)

    estimated_bits = np.stack([
        eq.real < 0,
        eq.imag < 0
    ], axis=-1).astype(int)

    return float(np.mean(estimated_bits != bits))


# ============================================================
# 11. TRAINING WITH VALIDATION
# ============================================================

def train(args, device):
    train_ds = ChannelDataset(
        args.train_samples,
        ["A", "C"],
        SEED
    )

    val_ds = ChannelDataset(
        args.val_samples,
        ["A", "C"],
        SEED + 100_000
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=0
    )

    model = SmallCNN().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    loss_fn = nn.MSELoss()

    train_history = []
    val_history = []

    for epoch in range(args.epochs):
        model.train()
        total_train_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            prediction = model(x)
            loss = loss_fn(prediction, y)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * x.size(0)

        average_train_loss = total_train_loss / len(train_ds)
        train_history.append(average_train_loss)

        model.eval()
        total_val_loss = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                prediction = model(x)
                loss = loss_fn(prediction, y)
                total_val_loss += loss.item() * x.size(0)

        average_val_loss = total_val_loss / len(val_ds)
        val_history.append(average_val_loss)

        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} "
            f"| Training MSE: {average_train_loss:.6e} "
            f"| Validation MSE: {average_val_loss:.6e}"
        )

    return model, train_history, val_history


# ============================================================
# 12. TESTING ON TDL-B AND TDL-D
# ============================================================

def evaluate(model, device, args):
    model.eval()
    rows = []
    rng = np.random.default_rng(SEED + 999)

    for name in ["B", "D"]:
        print(f"\nTesting TDL-{name}...")

        for _ in range(args.test_samples):
            speed = float(rng.choice([3, 60, 120]))

            h = make_channel(name, rng, speed)
            ls, noise_var = observe(h, rng)

            ls_est = ls_interpolate(ls)

            lm_est = lmmse_estimate(
                ls,
                noise_var,
                name,
                speed
            )

            x = make_cnn_input(ls, noise_var)[None, ...]

            with torch.no_grad():
                prediction = model(
                    torch.from_numpy(x).to(device)
                )

            prediction = prediction.cpu().numpy()[0]
            cnn_est = prediction[0] + 1j * prediction[1]

            # Generate one common QPSK bit grid and one common
            # received noisy observation for all three estimators.
            bits, rx = generate_qpsk_test(h, rng)

            rows.append({
                "profile": name,
                "speed_kmh": speed,
                "mse_ls": complex_mse(h, ls_est),
                "mse_lmmse": complex_mse(h, lm_est),
                "mse_cnn": complex_mse(h, cnn_est),
                "ber_ls": ber_from_shared_observation(bits, rx, ls_est),
                "ber_lmmse": ber_from_shared_observation(bits, rx, lm_est),
                "ber_cnn": ber_from_shared_observation(bits, rx, cnn_est)
            })

    return rows


# ============================================================
# 13. SAVE RESULTS
# ============================================================

def save_results(model, train_history, val_history, rows, args):
    metrics = {}

    for name in ["B", "D"]:
        subset = [row for row in rows if row["profile"] == name]
        metrics[name] = {}

        for key in [
            "mse_ls",
            "mse_lmmse",
            "mse_cnn",
            "ber_ls",
            "ber_lmmse",
            "ber_cnn"
        ]:
            metrics[name][key] = float(
                np.mean([row[key] for row in subset])
            )

    nparams = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    torch.save(
        model.state_dict(),
        OUT / "cnn_channel_estimator.pt"
    )

    result = {
        "training_profiles": ["TDL-A", "TDL-C"],
        "test_profiles": ["TDL-B", "TDL-D"],
        "train_samples": args.train_samples,
        "validation_samples": args.val_samples,
        "test_samples_per_profile": args.test_samples,
        "epochs": args.epochs,
        "snr_db": SNR_DB,
        "network_trainable_parameters": int(nparams),
        "training_mse_per_epoch": train_history,
        "validation_mse_per_epoch": val_history,
        "metrics": metrics,
        "comparison_notes": [
            "The same QPSK bits and received noise realization are used for LS, LMMSE, and CNN BER on each test example.",
            "LMMSE is profile-aware and uses the test profile and speed to construct its covariance.",
            "TDL profiles are representative teaching approximations, not bit-exact 3GPP implementations."
        ]
    }

    with open(OUT / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    return metrics, nparams


# ============================================================
# 14. PLOTS
# ============================================================

def make_plots(train_history, val_history, metrics):
    plt.figure(figsize=(8, 5))
    epochs = np.arange(1, len(train_history) + 1)

    plt.plot(epochs, train_history, marker="o", label="Training")
    plt.plot(epochs, val_history, marker="s", label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("CNN Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    loss_path = OUT / "training_loss.png"
    plt.savefig(loss_path, dpi=200)
    plt.close()
    print(f"Image saved: {loss_path}")

    labels = ["LS", "LMMSE", "CNN"]

    for metric, title, filename in [
        ("mse", "Channel Estimation MSE", "mse_comparison.png"),
        ("ber", "Equalized QPSK BER (Shared Test Data)", "ber_comparison.png")
    ]:
        x = np.arange(2)
        width = 0.23

        plt.figure(figsize=(9, 5))

        for j, method in enumerate(["ls", "lmmse", "cnn"]):
            values = [
                metrics[p][f"{metric}_{method}"]
                for p in ["B", "D"]
            ]

            plt.bar(
                x + (j - 1) * width,
                values,
                width,
                label=labels[j]
            )

        plt.xticks(x, ["TDL-B", "TDL-D"])
        plt.ylabel(metric.upper())
        plt.title(title)
        plt.legend()
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()

        path = OUT / filename
        plt.savefig(path, dpi=200)
        plt.close()
        print(f"Image saved: {path}")


# ============================================================
# 15. MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--train-samples", type=int, default=1200)
    parser.add_argument("--val-samples", type=int, default=200)
    parser.add_argument("--test-samples", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)

    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("PART C - AI-NATIVE CHANNEL ESTIMATION")
    print(
        f"Device: {device} "
        "| Training: TDL-A / TDL-C "
        "| Testing: TDL-B / TDL-D"
    )
    print("=" * 60)

    model, train_history, val_history = train(args, device)

    print("\nTraining completed.")

    rows = evaluate(model, device, args)

    metrics, nparams = save_results(
        model,
        train_history,
        val_history,
        rows,
        args
    )

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"\nTrainable CNN parameters: {nparams:,}")

    for name, values in metrics.items():
        print(f"\nTDL-{name}")
        for key, value in values.items():
            print(f"{key:12s}: {value:.6e}")

    make_plots(train_history, val_history, metrics)

    print("\nAll results saved in:")
    print(OUT)
    print("\nPart C experiment finished successfully.")


if __name__ == "__main__":
    main()