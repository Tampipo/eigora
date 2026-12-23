# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Propagation of a wave in vacuum, from its values on the plane z = 0.

Any such wave is a sum of plane waves exp(i(alpha x + beta y + gamma z)), with
gamma = sqrt(k^2 - alpha^2 - beta^2). Knowing the field on one plane fixes their
amplitudes, hence the field everywhere after it. Fresnel and Fraunhofer are two
successive approximations of that sum.

Light being a vector, `propagate` and `magnetic_field` give the E and B that obey
Maxwell's equations, from E_x and E_y on the plane. Fresnel and Fraunhofer follow
each component on its own, which is enough close to the z axis.

Units: c = 1, so the wavenumber k and omega are the same number.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import czt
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
        Wave on a plane of constant z, going towards positive z. Of a polarised
        one, only E_x and E_y are used: div E = 0 gives E_z.
    distance : float or Axis
        One distance gives the field on that plane. An axis gives the map of the
        whole region, with that axis added last to the grid.

    Notes
    -----
    Light that leaves the sides of the window is lost, not reflected back in.
    """
    if _is_vector(field):
        return _solve_maxwell(field, distance, magnetic=False)
    k = field.omega

    def wavelet(r_squared, z):
        return _point_wave(r_squared, z, k, field.grid.ndim)[1]

    return _propagate_with(field, distance, lambda q: np.sqrt(k**2 - q + 0j), wavelet, _slope(k))


def magnetic_field(field: Field, distance: "float | Axis") -> Field:
    """
    Exact magnetic field at a distance from the plane where E_x and E_y are known.

    Parameters are those of `propagate`, which gives the electric field there.
    """
    if not _is_vector(field):
        raise ValueError("a scalar wave has no magnetic field: give it a polarisation")
    return _solve_maxwell(field, distance, magnetic=True)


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
    coordinates = grid.coordinates(sparse=True)
    spectrum = field.values
    for i, (axis, x) in enumerate(zip(grid.axes, coordinates), start=spectrum.ndim - grid.ndim):
        # Same sum as angular_spectrum, done with FFTs because alpha is evenly spaced:
        # with x' = x_min + n dx, exp(-i alpha x') = exp(-i alpha x_min) (a w^-j)^-n.
        step = k * axis.spacing / distance
        a, w = np.exp(1j * step * axis.min), np.exp(-1j * step * axis.spacing)
        start = np.exp(-1j * k * x * axis.min / distance)
        # Past pi / dx the samples know nothing of the field, and the sum repeats itself.
        known = np.abs(k * x / distance) <= np.pi / axis.spacing
        spectrum = czt(spectrum, w=w, a=a, axis=i) * start * known * axis.spacing
    r_squared = sum(x**2 for x in coordinates)
    spreading = (k / (2j * np.pi * distance)) ** (grid.ndim / 2)
    return Field(spreading * np.exp(1j * k * (distance + r_squared / (2 * distance))) * spectrum, grid, k)


class _PaddedPlane:
    """
    A field on its plane, with an empty margin as wide as the window, so that
    what a Fourier sum brings back from the other side falls in the margin.

    Attributes
    ----------
    alphas, offsets : list of arrays
        Wavenumbers, and distances to the emitting point, in FFT order.
    switch : float
        Distance up to which plane waves are well sampled, and from which Huygens
        wavelets are.
    """

    def __init__(self, field: Field, slope: Callable) -> None:
        grid = field.grid
        _check_plane(grid)
        self.grid, self.space = grid, tuple(range(-grid.ndim, 0))
        padded = [2 * n for n in grid.shape]
        alphas = [2 * np.pi * np.fft.fftfreq(n, axis.spacing) for n, axis in zip(padded, grid.axes)]
        offsets = [np.fft.fftfreq(n, 1 / n) * axis.spacing for n, axis in zip(padded, grid.axes)]
        self.alphas = np.meshgrid(*alphas, indexing="ij", sparse=True)
        self.offsets = np.meshgrid(*offsets, indexing="ij", sparse=True)
        self.spectrum = np.fft.fftn(field.values, s=padded, axes=self.space)
        # Three samples are enough for the wavelet: its error is exp(-2 pi z / dx),
        # times 1 / dx for the magnetic one.
        # shortcut: one switch for all axes, needs one per axis if x is sampled finer
        # than half a wavelength and y is not.
        self.switch = min(
            max(3 * axis.spacing, axis.length / slope(np.pi / axis.spacing)) for axis in grid.axes
        )

    def along_x_and_y(self, values: list) -> tuple[ArrayLike, ArrayLike]:
        """The alphas or offsets along x, then y: 0 along an axis the grid does not have."""
        named = dict(zip(self.grid.names, values))
        return named.get("x", 0.0), named.get("y", 0.0)

    def transform(self, wavelet: NDArray) -> NDArray[np.complex128]:
        """Fourier transform of what one point sends to every offset."""
        return np.fft.fftn(wavelet) * self.grid.volume_element

    def values(self, spectrum: NDArray) -> NDArray[np.complex128]:
        """The field of a given spectrum, in the window."""
        window = (..., *(slice(n) for n in self.grid.shape))
        return np.fft.ifftn(spectrum, axes=self.space)[window]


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
    plane = _PaddedPlane(field, slope)
    alpha_squared = sum(a**2 for a in plane.alphas)
    r_squared = sum(x**2 for x in plane.offsets)

    def at(z):
        if z <= plane.switch:
            transfer = np.exp(1j * gamma(alpha_squared) * z)
        else:
            transfer = plane.transform(wavelet(r_squared, z))
        return plane.values(plane.spectrum * transfer)

    return _at_each(distance, field, at)


def _solve_maxwell(field: Field, distance: "float | Axis", magnetic: bool) -> Field:
    """
    E or B after a plane, from E_x and E_y on it.

    As in `_propagate_with`, two equal formulas are used.

    - Beyond the distance `switch`: Huygens wavelets.
    - Closer, where wavelets are narrower than the samples: plane waves. Each obeys

          E_z = -(alpha E_x + beta E_y) / gamma,    B = (alpha, beta, gamma) x E / k

      The division diverges for the waves that graze the plane, gamma = 0. So we
      start from the wavelets at `switch`, and only add what changes from there:

          (gamma E) * (exp(i gamma z) - exp(i gamma switch)) / gamma

      which tends to a finite limit.
    """
    k = field.omega
    plane = _PaddedPlane(field, _slope(k))
    wavelets = _magnetic_wavelets if magnetic else _electric_wavelets
    at_switch = wavelets(plane, plane.switch, k)

    e_x, e_y = plane.spectrum[:2]
    alpha, beta = plane.along_x_and_y(plane.alphas)
    gamma = np.sqrt(k**2 - alpha**2 - beta**2 + 0j)
    gamma[gamma == 0] = 1e-8 * k  # small enough for the change below to have its limit
    times_gamma = np.stack([gamma * e_x, gamma * e_y, -(alpha * e_x + beta * e_y)])
    if magnetic:
        wavevector = np.stack(np.broadcast_arrays(alpha, beta, gamma))
        times_gamma = np.cross(wavevector, times_gamma, axis=0) / k

    def at(z):
        if z > plane.switch:
            return plane.values(wavelets(plane, z, k))
        change = (np.exp(1j * gamma * z) - np.exp(1j * gamma * plane.switch)) / gamma
        return plane.values(at_switch + times_gamma * change)

    return _at_each(distance, field, at)


def _electric_wavelets(plane: _PaddedPlane, z: float, k: float) -> NDArray[np.complex128]:
    """
    Spectrum of E at a distance z, as the sum of what every point of the plane sends.

    From a point where the field is (E_x, E_y), one receives at (x, y, z) from it

        wavelet * (E_x, E_y, -(x E_x + y E_y) / z)

    The last component makes E perpendicular to the direction that goes from the
    emitting point to the observed one.
    """
    x, y = plane.along_x_and_y(plane.offsets)
    e_x, e_y = plane.spectrum[:2]
    _, wavelet = _point_wave(sum(r**2 for r in plane.offsets), z, k, plane.grid.ndim)
    straight = plane.transform(wavelet)
    e_z = -plane.transform(x / z * wavelet) * e_x - plane.transform(y / z * wavelet) * e_y
    return np.stack([straight * e_x, straight * e_y, e_z])


def _magnetic_wavelets(plane: _PaddedPlane, z: float, k: float) -> NDArray[np.complex128]:
    """
    Spectrum of B at a distance z, as the sum of what every point of the plane sends.

    A point where the field is (E_x, E_y) acts as a small magnetic dipole
    m = (-E_y, E_x, 0), and sends, g being the wave of a point,

        B = [k^2 g m + grad(div(g m))] / ik

    As g depends only on the distance r, its second derivatives are

        d^2 g / dr_i dr_j = first * (1 if i = j) - second * r_i r_j

    with first = g'(r) / r and second = (k^2 g + (n + 1) first) / r^2, n being the
    number of axes of the grid.
    """
    x, y = plane.along_x_and_y(plane.offsets)
    e_x, e_y = plane.spectrum[:2]
    r_squared = sum(r**2 for r in plane.offsets)
    g, wavelet = _point_wave(r_squared, z, k, plane.grid.ndim)
    first = -wavelet / z
    second = (k**2 * g + (plane.grid.ndim + 1) * first) / (r_squared + z**2)
    position = {"x": x, "y": y, "z": z}

    def from_dipole(j, i):
        """Component i of B, for a dipole along j."""
        received = -second * position[i] * position[j]
        if i == j:
            received += k**2 * g
            # Nothing varies along an axis the grid does not have.
            received += first if j in plane.grid.names else 0
        return plane.transform(received / (1j * k))

    return np.stack([from_dipole("y", i) * e_x - from_dipole("x", i) * e_y for i in "xyz"])


def _at_each(distance: "float | Axis", field: Field, at: Callable) -> Field:
    """The field `at(z)` for one distance, or the map for an axis of distances."""
    distances = distance.values if isinstance(distance, Axis) else np.array([distance])
    if distances.min() < 0:
        raise ValueError(f"distance must not be negative, got {distances.min()}")
    if isinstance(distance, Axis):
        region = GridND((*field.grid.axes, distance))
        return Field(np.stack([at(z) for z in distances], axis=-1), region, field.omega)
    return Field(at(distance), field.grid, field.omega)


def _point_wave(r_squared: NDArray, z: float, k: float, ndim: int) -> tuple[NDArray, NDArray]:
    """
    Wave g sent by a point of the plane, or by a line if the grid has one axis,
    and the wavelet of Huygens, -dg/dz: what a field of 1 at that point becomes at
    a distance z. Its Fourier transform is exp(i gamma z).
    """
    r = np.sqrt(r_squared + z**2)
    if ndim == 1:
        return 0.5j * hankel1(0, k * r), 0.5j * k * z / r * hankel1(1, k * r)
    g = np.exp(1j * k * r) / (2 * np.pi * r)
    return g, z / r * (1 / r - 1j * k) * g


def _slope(k: float) -> Callable:
    """dx/dz of a plane wave of transverse wavenumber alpha."""
    return lambda alpha: alpha / np.sqrt(k**2 - alpha**2) if alpha < k else np.inf


def _is_vector(field: Field) -> bool:
    return field.values.ndim > field.grid.ndim


def _check_plane(grid: GridND) -> None:
    if not set(grid.names) <= {"x", "y"}:
        raise ValueError(f"the field must be known on a plane, with axes x and y, got {list(grid.names)}")


__all__ = ["angular_spectrum", "propagate", "magnetic_field", "fresnel", "fraunhofer"]
