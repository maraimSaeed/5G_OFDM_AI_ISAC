"""CP-OFDM and DFT-s-OFDM baseband waveform generation."""
import numpy as np
from config import NFFT, N_USED, CP_LEN, OVERSAMPLING

def map_subcarriers(symbols, nfft=NFFT):
    grid = np.zeros(nfft, dtype=complex)
    start = (nfft - len(symbols)) // 2
    grid[start:start + len(symbols)] = symbols
    return grid

def ofdm_modulate(symbols, oversampling=1):
    nfft_os = NFFT * oversampling
    grid = map_subcarriers(symbols, NFFT)
    # Preserve centered-subcarrier placement when increasing IFFT size.
    grid_os = np.zeros(nfft_os, dtype=complex)
    start_os = (nfft_os - N_USED) // 2
    start = (NFFT - N_USED) // 2
    grid_os[start_os:start_os + N_USED] = grid[start:start + N_USED]
    useful = np.fft.ifft(np.fft.ifftshift(grid_os)) * np.sqrt(nfft_os)
    cp_len_os = CP_LEN * oversampling
    return np.concatenate([useful[-cp_len_os:], useful])

def dft_s_ofdm_modulate(symbols, oversampling=1):
    spread = np.fft.fft(symbols) / np.sqrt(len(symbols))
    return ofdm_modulate(spread, oversampling)

def papr_db(signal):
    p = np.abs(signal) ** 2
    return float(10 * np.log10(np.max(p) / np.mean(p)))
