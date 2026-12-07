"""QPSK modulation and hard-decision demodulation."""
import numpy as np

def qpsk_modulate(bits):
    bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if len(bits) % 2:
        raise ValueError("QPSK requires an even number of bits.")
    pairs = bits.reshape(-1, 2)
    i = 1 - 2 * pairs[:, 0].astype(float)
    q = 1 - 2 * pairs[:, 1].astype(float)
    return (i + 1j * q) / np.sqrt(2)

def qpsk_demodulate(symbols):
    z = np.asarray(symbols).reshape(-1)
    out = np.empty((len(z), 2), dtype=np.uint8)
    out[:, 0] = (z.real < 0).astype(np.uint8)
    out[:, 1] = (z.imag < 0).astype(np.uint8)
    return out.reshape(-1)
