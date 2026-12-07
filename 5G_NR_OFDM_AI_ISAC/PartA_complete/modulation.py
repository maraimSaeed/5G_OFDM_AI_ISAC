"""Gray-coded QPSK, 16-QAM and 64-QAM mapping/demapping."""
import numpy as np

def _gray_to_binary(g):
    b = g.copy()
    shift = 1
    while shift < 32:
        b ^= (b >> shift)
        shift <<= 1
    return b

def _binary_to_gray(x):
    return x ^ (x >> 1)

def modulate(bits, scheme="QPSK"):
    bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
    m = {"QPSK": 2, "16QAM": 4, "64QAM": 6}.get(scheme)
    if m is None:
        raise ValueError("scheme must be QPSK, 16QAM or 64QAM")
    if len(bits) % m:
        raise ValueError("Number of bits must be divisible by bits per symbol")
    groups = bits.reshape(-1, m)
    if scheme == "QPSK":
        i = 1 - 2*groups[:, 0].astype(float)
        q = 1 - 2*groups[:, 1].astype(float)
        return (i + 1j*q) / np.sqrt(2)
    b = m // 2
    levels = 2**b
    def axis(bb):
        weights = 2**np.arange(b-1, -1, -1)
        binary = (bb * weights).sum(axis=1).astype(int)
        gray = _binary_to_gray(binary)
        vals = 2*gray - (levels-1)
        return vals.astype(float)
    i = axis(groups[:, :b])
    q = axis(groups[:, b:])
    norm = np.sqrt((2/3)*(levels**2-1))
    return (i + 1j*q) / norm

def demodulate(symbols, scheme="QPSK"):
    z = np.asarray(symbols).reshape(-1)
    m = {"QPSK": 2, "16QAM": 4, "64QAM": 6}.get(scheme)
    if m is None:
        raise ValueError("scheme must be QPSK, 16QAM or 64QAM")
    if scheme == "QPSK":
        out = np.empty((len(z), 2), dtype=np.uint8)
        out[:, 0] = (z.real < 0).astype(np.uint8)
        out[:, 1] = (z.imag < 0).astype(np.uint8)
        return out.reshape(-1)
    b = m // 2
    levels = 2**b
    norm = np.sqrt((2/3)*(levels**2-1))
    def bits_axis(v):
        # Nearest odd-integer PAM level, then Gray decode.
        idx = np.rint((v*norm + (levels-1))/2).astype(int)
        idx = np.clip(idx, 0, levels-1)
        binary = _gray_to_binary(idx)
        return ((binary[:, None] >> np.arange(b-1, -1, -1)) & 1).astype(np.uint8)
    return np.concatenate([bits_axis(z.real), bits_axis(z.imag)], axis=1).reshape(-1)

def bit_errors(a, b):
    a = np.asarray(a, dtype=np.uint8).reshape(-1)
    b = np.asarray(b, dtype=np.uint8).reshape(-1)
    n = min(len(a), len(b))
    return int(np.count_nonzero(a[:n] != b[:n])), n
