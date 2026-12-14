"""Laser fields and units."""

from collections.abc import Callable

import numpy as np

__all__ = ["FS", "N2_PULSES", "gaussian_pulse"]

FS = 41.341374575751                    # atomic units of time per femtosecond


def gaussian_pulse(E0: float, omega: float, sigma: float, t0: float) -> Callable:
    """``E0 exp(-((t-t0)/sigma)^2 / 2) cos(omega (t-t0))``, the pulse of Ref. [1]."""
    def f(t):
        return E0 * np.exp(-0.5 * ((t - t0) / sigma) ** 2) * np.cos(omega * (t - t0))
    return f


# The pulses of the N2+ study: Gaussian envelope centred at 5 fs, FWHM 3.5 fs,
# E0 = 0.05 a.u. (8.8e13 W/cm^2); "ir" is 800 nm, "uv" about 8 eV.
N2_PULSES = {"ir": dict(E0=0.05, omega=0.057, sigma=1.5 * FS, t0=5.0 * FS),
             "uv": dict(E0=0.05, omega=0.30, sigma=1.5 * FS, t0=5.0 * FS)}
