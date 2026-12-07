"""OFDM transmitter with configurable numerology and modulation."""
import numpy as np
from config import OFDMConfig
from modulation import modulate

def make_grid(cfg: OFDMConfig, rng=None, bits=None):
    rng = rng or np.random.default_rng(cfg.seed)
    n_data = cfg.n_used * cfg.n_symbols
    if bits is None:
        bits = rng.integers(0, 2, n_data*cfg.bits_per_symbol, dtype=np.uint8)
    data = modulate(bits, cfg.modulation).reshape(cfg.n_symbols, cfg.n_used)
    grid = np.zeros((cfg.n_symbols, cfg.n_fft), dtype=np.complex128)
    grid[:, cfg.used_bins] = data
    return grid, bits

def ofdm_modulate(grid, cfg: OFDMConfig, cp_len=None):
    cp = cfg.cp_len if cp_len is None else int(cp_len)
    time = np.fft.ifft(np.fft.ifftshift(grid, axes=1), axis=1) * np.sqrt(cfg.n_fft)
    with_cp = np.concatenate([time[:, -cp:], time], axis=1)
    return with_cp.reshape(-1), time

def transmit(cfg: OFDMConfig, rng=None, bits=None, cp_len=None):
    grid, bits = make_grid(cfg, rng, bits)
    waveform, useful = ofdm_modulate(grid, cfg, cp_len)
    return waveform, grid, bits, useful
