"""Configuration for the Part A OFDM baseline simulation."""
from dataclasses import dataclass
import numpy as np

@dataclass
class OFDMConfig:
    mu: int = 0
    n_fft: int = 256
    n_used: int = 200
    modulation: str = "QPSK"
    n_symbols: int = 140
    cp_fraction: float = 1/16
    pilot_frequency_spacing: int = 4
    pilot_time_spacing: int = 7
    seed: int = 42

    @property
    def scs_hz(self):
        if self.mu not in (0, 1, 3):
            raise ValueError("mu must be one of 0, 1, 3")
        return 15_000 * (2 ** self.mu)

    @property
    def sample_rate(self):
        return self.n_fft * self.scs_hz

    @property
    def cp_len(self):
        # Normal-CP approximation for the baseline numerologies.
        return max(1, int(round(self.n_fft * self.cp_fraction)))

    @property
    def bits_per_symbol(self):
        return {"QPSK": 2, "16QAM": 4, "64QAM": 6}[self.modulation]

    @property
    def used_bins(self):
        # Centered, contiguous active subcarriers excluding DC.
        half = self.n_used // 2
        bins = np.r_[np.arange(-half, 0), np.arange(1, self.n_used-half+1)]
        return bins.astype(int) % self.n_fft
