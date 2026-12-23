# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
A wave at a single frequency, sampled on a grid.

Units: c = epsilon_0 = mu_0 = 1, so omega and the vacuum wavenumber are the
same number and a wavelength of 1 means omega = 2 pi.
Time convention: exp(-i omega t).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eigora.grids import GridND


@dataclass(frozen=True)
class Field:
    """
    Complex amplitude of a wave at angular frequency omega.

    The physical field is Re[values * exp(-i omega t)]: one array holds the
    whole motion, so a wave is animated without computing it again.

    Attributes
    ----------
    values : NDArray, complex
        Shape `grid.shape` for a scalar wave, `(3, *grid.shape)` for the x, y
        and z components of a vector one.
    grid : GridND
        Where the wave is sampled.
    omega : float
        Angular frequency.
    """

    values: NDArray[np.complex128]
    grid: GridND
    omega: float

    def __post_init__(self) -> None:
        if self.values.shape not in (self.grid.shape, (3, *self.grid.shape)):
            raise ValueError(
                f"values of shape {self.values.shape} do not fit a grid of shape {self.grid.shape}"
            )

    @property
    def period(self) -> float:
        """Duration of one oscillation."""
        return 2 * np.pi / self.omega

    def at(self, t: float) -> NDArray[np.float64]:
        """The real field at time t."""
        return np.real(self.values * np.exp(-1j * self.omega * t))

    def intensity(self) -> NDArray[np.float64]:
        """Time average of the squared field, summed over components."""
        squared = 0.5 * np.abs(self.values) ** 2
        return squared if squared.shape == self.grid.shape else squared.sum(axis=0)

    def __add__(self, other: "Field") -> "Field":
        """Superpose two waves, which interfere."""
        if other.omega != self.omega:
            raise ValueError(
                f"cannot add fields of different frequency ({self.omega} and {other.omega})"
            )
        if other.grid != self.grid:
            raise ValueError("cannot add fields sampled on a different grid")
        if other.values.shape != self.values.shape:
            raise ValueError("cannot add a scalar wave to a polarised one")
        return Field(self.values + other.values, self.grid, self.omega)


# Circular polarisations, named as in optics: LEFT turns counterclockwise for
# an observer who receives the light.
LEFT = (1 / np.sqrt(2), 1j / np.sqrt(2))
RIGHT = (1 / np.sqrt(2), -1j / np.sqrt(2))


def plane_wave(
    grid: GridND,
    omega: float,
    angle: float = 0.0,
    azimuth: float = 0.0,
    polarisation: "tuple[complex, complex] | None" = None,
) -> Field:
    """
    Wave travelling in any direction. Add several with `+`.

    Without a polarisation, it is a scalar wave of amplitude 1.

    Parameters
    ----------
    grid : GridND
    omega : float
    angle : float
        Between the direction and z.
    azimuth : float
        Side to which the wave is tilted: 0 towards x, pi/2 towards y.
    polarisation : (a, b), optional
        Complex amplitudes of the electric field along the two unit vectors
        perpendicular to the direction: the one in the plane of z and the
        direction, then the one perpendicular to z. For an azimuth of 0 they are
        (cos angle, 0, -sin angle) and y.

    Notes
    -----
    The magnetic field is the direction crossed with E: the same wave, with
    polarisation (-b, a).
    """
    x, y, z = space_coordinates(grid)
    cos, sin = np.cos(angle), np.sin(angle)
    cos_az, sin_az = np.cos(azimuth), np.sin(azimuth)
    phase = omega * (sin * cos_az * x + sin * sin_az * y + cos * z)
    wave = np.exp(1j * phase) * np.ones(grid.shape)
    if polarisation is not None:
        a, b = polarisation
        amplitude = [a * cos * cos_az - b * sin_az, a * cos * sin_az + b * cos_az, -a * sin]
        wave = np.multiply.outer(amplitude, wave)
    return Field(wave, grid, omega)


def space_coordinates(grid: GridND) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
    """x, y and z on the grid; an axis the grid does not have is at 0."""
    if not set(grid.names) <= {"x", "y", "z"}:
        raise ValueError(f"grid axes must be named among x, y, z, got {list(grid.names)}")
    named = dict(zip(grid.names, grid.coordinates()))
    return tuple(named.get(name, 0.0) for name in ("x", "y", "z"))


__all__ = ["Field", "LEFT", "RIGHT", "plane_wave"]
