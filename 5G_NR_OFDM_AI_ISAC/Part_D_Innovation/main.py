"""
Part D2 - ISAC (Integrated Sensing and Communications)

OFDM-based sensing simulation:
- Two point targets with different ranges and velocities
- Channel estimation using received/transmitted symbol division
- 2D FFT Range-Doppler processing
- Range resolution verification: c / (2B)

Dependencies: numpy, matplotlib
"""

from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

C = 3e8
NFFT = 256
N_USED = 200
DELTA_F = 15e3
CP_LEN = 18
FC = 3.5e9
SNR_DB = 25
N_SYMBOLS = 256

RANGE_ZERO_PADDING = 4
DOPPLER_ZERO_PADDING = 4

RNG = np.random.default_rng(42)

SAMPLE_RATE = NFFT * DELTA_F
USEFUL_SYMBOL_TIME = 1.0 / DELTA_F
CP_TIME = CP_LEN / SAMPLE_RATE
SYMBOL_TIME = USEFUL_SYMBOL_TIME + CP_TIME

BANDWIDTH = N_USED * DELTA_F
THEORETICAL_RANGE_RESOLUTION = C / (2.0 * BANDWIDTH)

# Centered active-subcarrier frequencies: -100*df ... +99*df
SUBCARRIER_INDEX = np.arange(N_USED) - N_USED // 2
SUBCARRIER_FREQ = SUBCARRIER_INDEX * DELTA_F


# ============================================================
# 2. TARGET DEFINITIONS
# ============================================================

TARGETS = [
    {"name": "Target 1", "range_m": 150.0,
     "velocity_mps": 12.0, "amplitude": 1.0},
    {"name": "Target 2", "range_m": 350.0,
     "velocity_mps": -18.0, "amplitude": 0.75},
]


# ============================================================
# 3. GENERATE TRANSMITTED OFDM SYMBOLS
# ============================================================

def generate_ofdm_symbols():
    """Generate random QPSK symbols on the active subcarriers."""
    bits_i = RNG.integers(0, 2, size=(N_SYMBOLS, N_USED))
    bits_q = RNG.integers(0, 2, size=(N_SYMBOLS, N_USED))
    symbols = ((1 - 2 * bits_i) + 1j * (1 - 2 * bits_q)) / np.sqrt(2)
    return symbols.astype(np.complex128)


# ============================================================
# 4. TARGET CHANNEL MODEL
# ============================================================

def apply_target_channel(transmitted):
    """Apply two-way propagation delay and Doppler for each target."""
    symbol_indices = np.arange(N_SYMBOLS)
    channel = np.zeros((N_SYMBOLS, N_USED), dtype=np.complex128)

    for target in TARGETS:
        delay = 2.0 * target["range_m"] / C
        doppler_frequency = 2.0 * target["velocity_mps"] * FC / C

        delay_response = np.exp(
            -1j * 2.0 * np.pi * SUBCARRIER_FREQ * delay
        )
        doppler_response = np.exp(
            1j * 2.0 * np.pi * doppler_frequency
            * symbol_indices * SYMBOL_TIME
        )

        channel += (
            target["amplitude"]
            * doppler_response[:, np.newaxis]
            * delay_response[np.newaxis, :]
        )

    received_clean = transmitted * channel

    signal_power = np.mean(np.abs(received_clean) ** 2)
    noise_power = signal_power / (10 ** (SNR_DB / 10))
    noise = np.sqrt(noise_power / 2.0) * (
        RNG.standard_normal(received_clean.shape)
        + 1j * RNG.standard_normal(received_clean.shape)
    )
    return received_clean + noise, channel


# ============================================================
# 5. CHANNEL ESTIMATION
# ============================================================

def estimate_channel(transmitted, received):
    """Element-wise division: H_est = Y / X."""
    epsilon = 1e-12
    return received / (transmitted + epsilon)


# ============================================================
# 6. RANGE-DOPPLER PROCESSING
# ============================================================

def calculate_range_doppler_map(estimated_channel):
    """
    Convert centered subcarrier ordering to standard FFT ordering,
    then perform IFFT over frequency and FFT over OFDM symbols.

    IMPORTANT:
    The range data and range axis are both kept in unshifted FFT order.
    Therefore zero delay is at index 0 and positive ranges follow it.
    """
    range_window = np.hanning(N_USED)
    doppler_window = np.hanning(N_SYMBOLS)

    windowed = estimated_channel * (
        doppler_window[:, np.newaxis] * range_window[np.newaxis, :]
    )

    # The input subcarriers are centered (-100 ... +99).
    # Move them to FFT order (0 ... +99, -100 ... -1).
    fft_order_channel = np.fft.ifftshift(windowed, axes=1)

    # Range processing: IFFT over subcarriers.
    range_profiles = np.fft.ifft(
        fft_order_channel,
        n=RANGE_ZERO_PADDING * N_USED,
        axis=1,
    )

    # Doppler processing: FFT over OFDM symbols.
    range_doppler = np.fft.fft(
        range_profiles,
        n=DOPPLER_ZERO_PADDING * N_SYMBOLS,
        axis=0,
    )
    range_doppler = np.fft.fftshift(range_doppler, axes=0)

    magnitude = np.abs(range_doppler)
    magnitude_db = 20.0 * np.log10(
        magnitude / (np.max(magnitude) + 1e-12) + 1e-12
    )

    # Do NOT fftshift the range axis: data is in unshifted IFFT order.
    delay_axis = np.fft.fftfreq(
        RANGE_ZERO_PADDING * N_USED,
        d=DELTA_F,
    )
    range_axis = C * delay_axis / 2.0

    doppler_axis = np.fft.fftfreq(
        DOPPLER_ZERO_PADDING * N_SYMBOLS,
        d=SYMBOL_TIME,
    )
    doppler_axis = np.fft.fftshift(doppler_axis)
    velocity_axis = C * doppler_axis / (2.0 * FC)

    return magnitude_db, range_axis, velocity_axis


# ============================================================
# 7. TARGET PEAK DETECTION
# ============================================================

def detect_targets(magnitude_db, range_axis, velocity_axis,
                   number_of_targets=2):
    """Detect strongest peaks in the physically valid positive-range region."""
    detection_map = magnitude_db.copy()
    detections = []

    valid_range_indices = np.where(
        (range_axis >= 0.0)
        & (range_axis <= 1000.0)
    )[0]

    if len(valid_range_indices) == 0:
        raise RuntimeError("No valid positive range bins were generated.")

    for _ in range(number_of_targets):
        # Restrict peak search to non-negative, useful ranges.
        search_region = detection_map[:, valid_range_indices]
        doppler_idx, local_range_idx = np.unravel_index(
            np.argmax(search_region),
            search_region.shape,
        )
        range_idx = valid_range_indices[local_range_idx]

        detections.append({
            "range_m": float(range_axis[range_idx]),
            "velocity_mps": float(velocity_axis[doppler_idx]),
            "peak_db": float(magnitude_db[doppler_idx, range_idx]),
        })

        # Suppress the detected peak neighborhood before finding next target.
        d_start = max(0, doppler_idx - 5)
        d_end = min(detection_map.shape[0], doppler_idx + 6)
        r_start = max(0, range_idx - 5)
        r_end = min(detection_map.shape[1], range_idx + 6)
        detection_map[d_start:d_end, r_start:r_end] = -1e9

    return detections


# ============================================================
# 8. PLOT RANGE-DOPPLER MAP
# ============================================================

def plot_range_doppler_map(magnitude_db, range_axis, velocity_axis):
    """Save the Range-Doppler heatmap and mark the actual targets."""
    range_limit = 1000.0
    velocity_limit = 60.0

    range_mask = (range_axis >= 0.0) & (range_axis <= range_limit)
    velocity_mask = (
        (velocity_axis >= -velocity_limit)
        & (velocity_axis <= velocity_limit)
    )

    plot_data = magnitude_db[np.ix_(velocity_mask, range_mask)]

    plt.figure(figsize=(11, 7))
    plt.imshow(
        plot_data,
        extent=[
            range_axis[range_mask][0],
            range_axis[range_mask][-1],
            velocity_axis[velocity_mask][0],
            velocity_axis[velocity_mask][-1],
        ],
        origin="lower",
        aspect="auto",
        cmap="jet",
        vmin=-45,
        vmax=0,
    )

    plt.colorbar(label="Normalized Magnitude (dB)")
    plt.xlabel("Range (m)")
    plt.ylabel("Radial Velocity (m/s)")
    plt.title("Part D2 - OFDM ISAC Range-Doppler Map")
    plt.grid(alpha=0.2)

    for target in TARGETS:
        plt.scatter(
            target["range_m"],
            target["velocity_mps"],
            marker="x",
            s=100,
            color="white",
            linewidths=2,
            label=f'Actual {target["name"]}',
        )

    plt.legend(loc="upper right")
    plt.tight_layout()

    output_path = RESULTS_DIR / "range_doppler_map.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"\nImage saved: {output_path}")


# ============================================================
# 9. SAVE NUMERICAL RESULTS
# ============================================================

def save_results(detections):
    results = {
        "innovation_track": "D2 - ISAC",
        "fft_size": NFFT,
        "used_subcarriers": N_USED,
        "subcarrier_spacing_hz": DELTA_F,
        "bandwidth_hz": BANDWIDTH,
        "carrier_frequency_hz": FC,
        "number_of_ofdm_symbols": N_SYMBOLS,
        "snr_db": SNR_DB,
        "theoretical_range_resolution_m": THEORETICAL_RANGE_RESOLUTION,
        "actual_targets": TARGETS,
        "detected_targets": detections,
        "note": (
            "Ideal frequency-domain point-target model with additive "
            "complex Gaussian noise. Range zero-padding improves display "
            "grid spacing but does not improve physical range resolution."
        ),
    }

    output_path = RESULTS_DIR / "isac_metrics.json"
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)
    print(f"Metrics saved: {output_path}")


# ============================================================
# 10. MAIN
# ============================================================

def main():
    print("=" * 65)
    print("PART D2 - ISAC OFDM SENSING SIMULATION")
    print("=" * 65)
    print(f"FFT size                 : {NFFT}")
    print(f"Used subcarriers         : {N_USED}")
    print(f"Subcarrier spacing       : {DELTA_F / 1e3:.2f} kHz")
    print(f"Bandwidth                : {BANDWIDTH / 1e6:.2f} MHz")
    print(f"Carrier frequency        : {FC / 1e9:.2f} GHz")
    print(f"Number of OFDM symbols   : {N_SYMBOLS}")
    print(f"SNR                      : {SNR_DB} dB")

    print("\nActual targets:")
    for target in TARGETS:
        print(
            f'{target["name"]}: Range = {target["range_m"]:.2f} m, '
            f'Velocity = {target["velocity_mps"]:.2f} m/s'
        )

    transmitted = generate_ofdm_symbols()
    received, _ = apply_target_channel(transmitted)
    estimated_channel = estimate_channel(transmitted, received)

    rd_map, range_axis, velocity_axis = calculate_range_doppler_map(
        estimated_channel
    )
    detections = detect_targets(
        rd_map, range_axis, velocity_axis,
        number_of_targets=len(TARGETS),
    )

    print("\n" + "=" * 65)
    print("RANGE RESOLUTION VERIFICATION")
    print("=" * 65)
    print(f"Bandwidth B = {BANDWIDTH / 1e6:.3f} MHz")
    print("Formula: Range Resolution = c / (2B)")
    print(f"Calculated resolution = {THEORETICAL_RANGE_RESOLUTION:.2f} m")

    print("\n" + "=" * 65)
    print("DETECTED TARGETS")
    print("=" * 65)
    for index, detection in enumerate(detections, start=1):
        print(
            f'Target {index}: Range = {detection["range_m"]:.2f} m, '
            f'Velocity = {detection["velocity_mps"]:.2f} m/s'
        )

    plot_range_doppler_map(rd_map, range_axis, velocity_axis)
    save_results(detections)

    print("\n" + "=" * 65)
    print("PART D2 SIMULATION COMPLETED")
    print("=" * 65)
    print(f"All results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()