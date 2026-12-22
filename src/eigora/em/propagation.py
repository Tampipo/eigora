# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Propagation of a wave in vacuum, from its values on the plane z = 0.

Any such wave is a sum of plane waves exp(i(alpha x + beta y + gamma z)), with
gamma = sqrt(k^2 - alpha^2 - beta^2). Knowing the field on one plane fixes their
amplitudes, hence the field everywhere after it. Fresnel and Fraunhofer are two
successive approximations of that sum.

Units: c = 1, so the wavenumber k and omega are the same number.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import hankel1

from eigora.em.fields import Field
from eigora.grids import Axis, GridND


def angular_spectrum(field: Field, *wavenumbers: ArrayLike) -> NDArray[np.complex128]:
    """
    Fourier transform of the field, at any wavenumbers.

        F(alpha, beta) = integral of f(x, y) exp(-i(alpha x + beta y)) dx dy

    F is the amplitude of the plane wave that leaves with these wavenumbers, so
    the light sent far away at an angle theta is read at alpha = k sin(theta).

    Parameters
    ----------
    field : Field
    *wavenumbers : array
        One array per axis of the grid. The result has one axis for each.
    """
    if len(wavenumbers) != field.grid.ndim:
        raise ValueError(f"expected {field.grid.ndim} arrays of wavenumbers, got {len(wavenumbers)}")
    values = field.values
    first = values.ndim - field.grid.ndim
    for axis, k in zip(field.grid.axes, wavenumbers):
        waves = np.exp(-1j * np.outer(axis.values, k)) * axis.spacing
        # Consumes the first remaining axis of space and appends its wavenumbers.
        values = np.tensordot(values, waves, axes=(first, 0))
    return values


def propagate(field: Field, distance: "float | Axis") -> Field:
    """
    Exact field at a distance from the plane where it is known.

    Detail finer than the wavelength makes gamma imaginary: these waves are
    evanescent and fade with distance instead of travelling.

    Parameters
    ----------
    field : Field
        Wave on a plane of constant z, going towards positive z.
    distance : float or Axis
        One distance gives the field on that plane. An axis gives the map of the
        whole region, with that axis added last to the grid.

    Notes
    -----
    Light that leaves the sides of the window is lost, not reflected back in.
    """
    k = field.omega

    def wavelet(r_squared, z):
        r = np.sqrt(r_squared + z**2)
        if field.grid.ndim == 1:
            return 0.5j * k * z / r * hankel1(1, k * r)
        return z / (2 * np.pi * r**2) * (1 / r - 1j * k) * np.exp(1j * k * r)

    def slope(alpha):
        return alpha / np.sqrt(k**2 - alpha**2) if alpha < k else np.inf

    return _propagate_with(field, distance, lambda q: np.sqrt(k**2 - q + 0j), wavelet, slope)


def fresnel(field: Field, distance: "float | Axis") -> Field:
    """
    Field at a distance, for waves close to the z axis.

    Keeps gamma to second order, k - (alpha^2 + beta^2) / 2k. This is the
    Schrodinger equation of a free particle, with z in the role of time.
    Parameters are those of `propagate`.
    """
    k, half_ndim = field.omega, field.grid.ndim / 2

    def wavelet(r_squared, z):
        return (k / (2j * np.pi * z)) ** half_ndim * np.exp(1j * k * (z + r_squared / (2 * z)))

    return _propagate_with(field, distance, lambda q: k - q / (2 * k), wavelet, lambda alpha: alpha / k)


def fraunhofer(field: Field, distance: float) -> Field:
    """
    Field at a distance large compared with L^2 / wavelength, L being the size
    of the lit region, and still close to the z axis.

    It is then the Fourier transform of the starting field, read at
    alpha = k x / z: the pattern no longer changes, it only gets wider.
    """
    grid, k = field.grid, field.omega
    _check_plane(grid)
    if distance <= 0:
        raise ValueError(f"distance must be positive, got {distance}")
    spectrum = angular_spectrum(field, *(k * axis.values / distance for axis in grid.axes))
    r_squared = sum(x**2 for x in grid.coordinates(sparse=True))
    spreading = (k / (2j * np.pi * distance)) ** (grid.ndim / 2)
    return Field(spreading * np.exp(1j * k * (distance + r_squared / (2 * distance))) * spectrum, grid, k)


def _propagate_with(
    field: Field, distance: "float | Axis", gamma: Callable, wavelet: Callable, slope: Callable
) -> Field:
    """
    Carry a field forward, by whichever of two equal formulas is well sampled.

    - Plane waves: multiply the spectrum by exp(i gamma z). The Fourier sum is
      periodic, so this fails once the most tilted wave has crossed the window
      and comes back in on the other side.
    - Huygens wavelets: convolve the field with the wave sent by one point, the
      Fourier transform of exp(i gamma z). The empty margin of the padded arrays
      keeps anything from coming back, but the wavelet has to be wider than the
      samples, so this fails very close to the plane.

    gamma takes alpha^2 + beta^2, wavelet takes x^2 + y^2 and z, and slope gives
    dx/dz for a wave of transverse wavenumber alpha.
    """
    grid = field.grid
    _check_plane(grid)
    distances = distance.values if isinstance(distance, Axis) else np.array([distance])
    if distances.min() < 0:
        raise ValueError(f"distance must not be negative, got {distances.min()}")

    space = tuple(range(-grid.ndim, 0))
    padded = [2 * n for n in grid.shape]
    # Wavenumbers, and distances to the emitting point, in FFT order.
    alphas = [2 * np.pi * np.fft.fftfreq(n, axis.spacing) for n, axis in zip(padded, grid.axes)]
    offsets = [np.fft.fftfreq(n, 1 / n) * axis.spacing for n, axis in zip(padded, grid.axes)]
    alpha_squared = sum(a**2 for a in np.meshgrid(*alphas, indexing="ij", sparse=True))
    r_squared = sum(x**2 for x in np.meshgrid(*offsets, indexing="ij", sparse=True))
    spectrum = np.fft.fftn(field.values, s=padded, axes=space)
    window = (..., *(slice(n) for n in grid.shape))
    # Two samples are enough for the wavelet: its error there is exp(-2 pi z / dx).
    # shortcut: one switch for all axes, needs one per axis if x is sampled finer
    # than half a wavelength and y is not.
    switch = min(
        max(2 * axis.spacing, axis.length / slope(np.pi / axis.spacing)) for axis in grid.axes
    )

    def at(z):
        if z <= switch:
            transfer = np.exp(1j * gamma(alpha_squared) * z)
        else:
            transfer = np.fft.fftn(wavelet(r_squared, z)) * grid.volume_element
        return np.fft.ifftn(spectrum * transfer, axes=space)[window]

    if isinstance(distance, Axis):
        region = GridND((*grid.axes, distance))
        return Field(np.stack([at(z) for z in distances], axis=-1), region, field.omega)
    return Field(at(distances[0]), grid, field.omega)


def _check_plane(grid: GridND) -> None:
    if not set(grid.names) <= {"x", "y"}:
        raise ValueError(f"the field must be known on a plane, with axes x and y, got {list(grid.names)}")


__all__ = ["angular_spectrum", "propagate", "fresnel", "fraunhofer"]
