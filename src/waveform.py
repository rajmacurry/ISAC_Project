"""Transmit frame, target echoes and noise on the NR resource grid."""
import numpy as np
from .nr_params import C, NRParams


def qpsk_frame(p: NRParams, rng):
    """Random unit-power QPSK symbol on every resource element, shape (N, M)."""
    bits = rng.integers(0, 2, size=(p.N, p.M, 2))
    return ((2 * bits[..., 0] - 1) + 1j * (2 * bits[..., 1] - 1)) / np.sqrt(2)


def echo(p: NRParams, Tx, targets):
    """Sum of point-target echoes. targets = [(range m, velocity m/s, amplitude), ...]."""
    n = np.arange(p.N)[:, None]
    m = np.arange(p.M)[None, :]
    Rx = np.zeros_like(Tx)
    for R, v, b in targets:
        tau = 2 * R / C
        fD = 2 * v * p.fc / C
        Rx += b * Tx * np.exp(-1j * 2 * np.pi * n * p.df * tau) \
                     * np.exp(1j * 2 * np.pi * m * p.Tsym * fD)
    return Rx


def add_awgn(x, snr_db, rng):
    """Complex AWGN at the given per-RE SNR (signal power 1 assumed)."""
    var = 10 ** (-snr_db / 10)
    return x + np.sqrt(var / 2) * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
