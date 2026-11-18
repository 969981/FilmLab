"""Spectral toolkit: wavelength grid, CIE observer, illuminants, spectral upsampling.

All spectra live on a 10 nm grid from 380 to 780 nm (41 samples). This is enough for
the smooth absorption / sensitivity curves involved in photographic emulsions.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear

WL = np.arange(380.0, 781.0, 10.0)
NW = WL.size

# CIE standard illuminant D65, 10 nm, 380..780 (relative SPD)
D65 = np.array([
    49.98, 54.65, 82.75, 91.49, 93.43, 86.68, 104.86, 117.01, 117.81, 114.86,
    115.92, 108.81, 109.35, 107.80, 104.79, 107.69, 104.41, 104.05, 100.00, 96.33,
    95.79, 88.69, 90.01, 89.60, 87.70, 83.29, 83.70, 80.03, 80.21, 82.28,
    78.28, 69.72, 71.61, 74.35, 61.60, 69.89, 75.09, 63.59, 46.42, 66.81, 63.38,
])

M_XYZ_TO_SRGB = np.array([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
])


def _g(x, mu, s1, s2):
    s = np.where(x < mu, s1, s2)
    return np.exp(-0.5 * ((x - mu) / s) ** 2)


def cie1931_cmf(wl=WL):
    """Wyman, Sloan & Shirley (2013) multi-lobe fit of the CIE 1931 2deg observer."""
    x = (1.056 * _g(wl, 599.8, 37.9, 31.0) + 0.362 * _g(wl, 442.0, 16.0, 26.7)
         - 0.065 * _g(wl, 501.1, 20.4, 26.2))
    y = 0.821 * _g(wl, 568.8, 46.9, 40.5) + 0.286 * _g(wl, 530.9, 16.3, 31.1)
    z = 1.217 * _g(wl, 437.0, 11.8, 36.0) + 0.681 * _g(wl, 459.0, 26.0, 13.8)
    return np.stack([x, y, z], axis=1)


CMF = cie1931_cmf()


def blackbody(T, wl=WL):
    lam = wl * 1e-9
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    spd = 1.0 / (lam ** 5 * (np.exp(h * c / (lam * k * T)) - 1.0))
    return spd / spd[np.argmin(np.abs(wl - 560))] * 100.0


ILLUMINANTS = {
    "daylight": D65,
    "tungsten": blackbody(3200.0),
    "halogen": blackbody(3050.0),
}


def skew_gauss(center, width_left, width_right, wl=WL):
    return _g(wl, center, width_left, width_right)


def logistic_edge(cut, slope, wl=WL, rising=True):
    t = 1.0 / (1.0 + np.exp(-(wl - cut) / slope))
    return t if rising else 1.0 - t


# ---------------------------------------------------------------------------
# Spectrum -> display linear sRGB, with an exact white normalisation so that a
# perfect reflector under D65 maps to (1, 1, 1).
# ---------------------------------------------------------------------------
_K = 1.0 / np.sum(CMF[:, 1] * D65)
_WHITE_RGB = M_XYZ_TO_SRGB @ (CMF.T @ D65 * _K)


def spectrum_to_rgb_matrix(illum=D65):
    """Returns a (NW, 3) matrix W so that rgb = refl_spectrum @ W (reflectance under illum,
    observed and white-normalised for D65 viewing)."""
    W = (CMF * (illum * _K)[:, None]) @ M_XYZ_TO_SRGB.T
    return W / _WHITE_RGB[None, :]


SPEC2RGB = spectrum_to_rgb_matrix(D65)


def _upsampling_basis():
    """Three smooth, non-negative reflectance basis spectra B (NW x 3) with
    sum_i B[:, i] == 1 (white is flat) and SPEC2RGB^T B == I (each basis spectrum
    reproduces its sRGB primary). Similar in spirit to Mallett & Yuksel (2019)."""
    n = NW
    D2 = np.zeros((n - 2, n))
    for i in range(n - 2):
        D2[i, i:i + 3] = [1, -2, 1]
    rows, rhs = [], []
    smooth = 0.6
    for k in range(3):
        blk = np.zeros((n - 2, 3 * n))
        blk[:, k * n:(k + 1) * n] = D2 * smooth
        rows.append(blk)
        rhs.append(np.zeros(n - 2))
    wsum = 60.0
    blk = np.zeros((n, 3 * n))
    for k in range(3):
        blk[:, k * n:(k + 1) * n] = np.eye(n) * wsum
    rows.append(blk)
    rhs.append(np.full(n, wsum))
    wcol = 400.0
    for i in range(3):          # basis index
        for c in range(3):      # rgb output channel
            r = np.zeros(3 * n)
            r[i * n:(i + 1) * n] = SPEC2RGB[:, c] * wcol
            rows.append(r[None, :])
            rhs.append(np.array([wcol * (1.0 if i == c else 0.0)]))
    A = np.vstack(rows)
    b = np.concatenate(rhs)
    res = lsq_linear(A, b, bounds=(0.0, 1.0), lsmr_tol="auto", max_iter=5000)
    return res.x.reshape(3, n).T


BASIS = _upsampling_basis()


def rgb_to_spectrum(rgb):
    """Linear sRGB (..., 3) -> reflectance-like spectrum (..., NW)."""
    return np.asarray(rgb) @ BASIS.T
