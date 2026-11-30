"""OFDM radar processing: range-Doppler map and peak readout."""
import numpy as np
from .nr_params import C, NRParams


def range_doppler_map(p: NRParams, Rx, Tx, pad=4, window=True):
    """Return (P_dB, r_axis, v_axis). P_dB is normalised to 0 dB peak, shape (pad*N, pad*M)."""
    F = Rx / Tx
    wn = np.hanning(p.N)[:, None] if window else 1
    wm = np.hanning(p.M)[None, :] if window else 1
    Nfft, Mfft = pad * p.N, pad * p.M
    rp = np.fft.ifft(F * wn, n=Nfft, axis=0)
    rdm = np.fft.fftshift(np.fft.fft(rp * wm, n=Mfft, axis=1), axes=1)
    P = 20 * np.log10(np.abs(rdm) / np.abs(rdm).max() + 1e-12)
    r_axis = np.arange(Nfft) * C / (2 * p.df * Nfft)
    v_axis = np.fft.fftshift(np.fft.fftfreq(Mfft, d=p.Tsym)) * C / (2 * p.fc)
    return P, r_axis, v_axis


def local_peak(P, r_axis, v_axis, R_guess, v_guess, half=8):
    """Strongest cell in a small window around a guess. Returns (R_est, v_est)."""
    i = np.argmin(abs(r_axis - R_guess)); j = np.argmin(abs(v_axis - v_guess))
    i0, j0 = max(i - half, 0), max(j - half, 0)
    sl = P[i0:i + half + 1, j0:j + half + 1]
    ii, jj = np.unravel_index(sl.argmax(), sl.shape)
    return r_axis[i0 + ii], v_axis[j0 + jj]
