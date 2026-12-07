"""OFDM channel models: AWGN, Project 1 TDL and Sionna TDL-C."""

from pathlib import Path
import numpy as np


def add_awgn(x, snr_db, rng=None):
    """Add complex AWGN at the requested SNR."""
    rng = rng if rng is not None else np.random.default_rng()

    x = np.asarray(x, dtype=np.complex128)
    signal_power = np.mean(np.abs(x) ** 2)

    if signal_power == 0:
        return x.copy()

    noise_power = signal_power / (10 ** (snr_db / 10))

    noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(x.shape)
        + 1j * rng.standard_normal(x.shape)
    )

    return x + noise


class TDL_Channel:
    """
    Project 1 six-tap TDL channel using a Jakes sum-of-sinusoids model.
    Delays are in seconds and tap powers follow an exponential PDP.
    """

    def __init__(
        self,
        speed_kmh=3,
        fc=3.5e9,
        delays=None,
        decay=0.5e-6,
        n_sinusoids=32,
        seed=42,
    ):
        self.fc = float(fc)
        self.speed_kmh = float(speed_kmh)
        self.decay = float(decay)
        self.n_sinusoids = int(n_sinusoids)
        self.rng = np.random.default_rng(seed)

        if delays is None:
            delays = np.array(
                [0, 0.2, 0.5, 0.8, 1.2, 1.8]
            ) * 1e-6

        self.delays = np.asarray(delays, dtype=float)

        powers = np.exp(-self.delays / self.decay)
        self.powers = powers / np.sum(powers)

        self.max_delay = float(np.max(self.delays))

        self.phases = self.rng.uniform(
            0,
            2 * np.pi,
            (len(self.delays), self.n_sinusoids)
        )

        angles = (
            2 * np.pi
            * np.arange(self.n_sinusoids)
            / self.n_sinusoids
        )

        self.doppler_hz = (
            self.speed_kmh * 1000 / 3600
        ) * self.fc / 3e8

        self.doppler_angles = np.cos(angles)

    def tap_gains(self, times):
        """Return time-varying complex gain for every tap."""
        times = np.asarray(times, dtype=float).reshape(-1)

        gains = np.zeros(
            (len(times), len(self.delays)),
            dtype=np.complex128
        )

        for tap in range(len(self.delays)):
            phase = (
                2 * np.pi * self.doppler_hz
                * np.outer(times, self.doppler_angles)
                + self.phases[tap]
            )

            fading = np.sum(
                np.exp(1j * phase),
                axis=1
            )

            fading /= np.sqrt(self.n_sinusoids)

            gains[:, tap] = (
                fading * np.sqrt(self.powers[tap])
            )

        return gains

    def frequency_response(self, cfg, n_symbols=None):
        """
        Calculate channel frequency response at OFDM symbol centers.

        Returns:
            H: channel response, shape (n_symbols, n_fft)
            gains: time-varying tap gains
        """
        if n_symbols is None:
            n_symbols = cfg.n_symbols

        symbol_duration = (
            cfg.n_fft + cfg.cp_len
        ) / cfg.sample_rate

        times = (
            np.arange(n_symbols) + 0.5
        ) * symbol_duration

        gains = self.tap_gains(times)

        # IMPORTANT:
        # The OFDM grid uses centered frequency ordering.
        frequencies = np.fft.fftshift(
            np.fft.fftfreq(
                cfg.n_fft,
                d=1 / cfg.sample_rate
            )
        )

        H = np.zeros(
            (n_symbols, cfg.n_fft),
            dtype=np.complex128
        )

        for tap, delay in enumerate(self.delays):
            response = np.exp(
                -2j * np.pi * frequencies * delay
            )

            H += (
                gains[:, tap, None]
                * response[None, :]
            )

        return H, gains


def load_sionna_tdl(npz_path, key):
    """Load one channel realization from the supplied Sionna NPZ file."""
    path = Path(npz_path)

    if not path.exists():
        raise FileNotFoundError(
            f"TDL-C file not found: {path}"
        )

    with np.load(path) as data:
        if key not in data:
            available = list(data.files)

            raise KeyError(
                f"Key '{key}' not found. "
                f"Available keys: {available}"
            )

        gains = np.asarray(data[key])

        delay_key = key + "_delays"

        delays = (
            np.asarray(data[delay_key])
            if delay_key in data
            else None
        )

    return gains, delays


def apply_tdlc_ofdm(grid, cfg, npz_path, key, rng=None):
    """
    Apply a Sionna TDL-C frequency response to an OFDM grid.

    Stored path gains are used as OFDM-symbol channel samples.
    """
    rng = (
        rng
        if rng is not None
        else np.random.default_rng()
    )

    gains, delays = load_sionna_tdl(
        npz_path,
        key
    )

    gains = np.asarray(gains).squeeze()

    if gains.ndim == 1:
        gains = gains[None, :]

    if gains.ndim > 2:
        gains = gains.reshape(
            -1,
            gains.shape[-1]
        )

    n_symbols = grid.shape[0]
    n_paths = gains.shape[0]

    if delays is None:
        delay_values = np.zeros(n_paths)
    else:
        delay_values = np.asarray(
            delays
        ).reshape(-1)

        if len(delay_values) != n_paths:
            delay_values = np.resize(
                delay_values,
                n_paths
            )

    # Match the centered OFDM grid frequency ordering.
    frequencies = np.fft.fftshift(
        np.fft.fftfreq(
            cfg.n_fft,
            d=1 / cfg.sample_rate
        )
    )

    H = np.zeros(
        (n_symbols, cfg.n_fft),
        dtype=np.complex128
    )

    for symbol in range(n_symbols):
        sample_index = min(
            symbol,
            gains.shape[-1] - 1
        )

        for path in range(n_paths):
            H[symbol] += (
                gains[path, sample_index]
                * np.exp(
                    -2j * np.pi
                    * frequencies
                    * delay_values[path]
                )
            )

    received = grid * H

    received = add_awgn(
        received,
        20,
        rng
    )

    return received, H