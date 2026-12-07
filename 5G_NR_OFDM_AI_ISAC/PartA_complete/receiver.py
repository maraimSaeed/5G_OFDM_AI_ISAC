"""OFDM receiver, one-tap equalizer and hard-decision demodulator."""
import numpy as np
from modulation import demodulate

def ofdm_demodulate(waveform, n_fft, cp_len, n_symbols):
    block = n_fft + cp_len
    x = np.asarray(waveform).reshape(n_symbols, block)
    useful = x[:, cp_len:]
    return np.fft.fftshift(np.fft.fft(useful, axis=1), axes=1) / np.sqrt(n_fft)

def equalize(received_grid, channel_grid, eps=1e-10):
    return received_grid * np.conj(channel_grid) / (np.abs(channel_grid)**2 + eps)

def recover_bits(received_grid, channel_grid, used_bins, scheme):
    eq = equalize(received_grid[:, used_bins], channel_grid[:, used_bins])
    return demodulate(eq.reshape(-1), scheme)
