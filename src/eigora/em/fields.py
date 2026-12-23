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


def plane_wave(
    grid: GridND, omega: float, direction: ArrayLike = (0, 0, 1), polarisation: "ArrayLike | None" = None
) -> Field:
    """
    Wave travelling in any direction. Add several with `+`.

    Without a polarisation, it is a scalar wave of amplitude 1.

    Parameters
    ----------
    grid : GridND
    omega : float
    direction : (u_x, u_y, u_z)
        Vector of length 1.
    polarisation : (e_x, e_y, e_z), optional
        Electric field at the origin, complex, perpendicular to the direction.

    Notes
    -----
    The magnetic field is the same wave, with polarisation
    `np.cross(direction, polarisation)`.
    """
    check_wave(direction, polarisation)
    path = sum(u * r for u, r in zip(direction, space_coordinates(grid), strict=True))
    wave = np.exp(1j * omega * path) * np.ones(grid.shape)
    if polarisation is not None:
        wave = np.multiply.outer(polarisation, wave)
    return Field(wave, grid, omega)


def check_wave(direction: ArrayLike, polarisation: "ArrayLike | None") -> None:
    """Refuse a direction and a polarisation that no plane wave can have."""
    if not np.isclose(np.linalg.norm(direction), 1):
        raise ValueError(f"direction must have length 1, got {direction}")
    if polarisation is None:
        return
    if abs(np.dot(direction, polarisation)) > 1e-6 * np.linalg.norm(polarisation):
        raise ValueError(f"polarisation {polarisation} must be perpendicular to the direction {direction}")


def poynting(electric: Field, magnetic: Field) -> NDArray[np.float64]:
    """
    Power that crosses a unit area, as a vector: time average of E x B.

    Its x, y and z components come first, as those of the two fields.
    """
    if electric.grid != magnetic.grid:
        raise ValueError("E and B must be sampled on the same grid")
    return 0.5 * np.cross(electric.values, magnetic.values.conj(), axis=0).real


def space_coordinates(grid: GridND) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
    """x, y and z on the grid; an axis the grid does not have is at 0."""
    if not set(grid.names) <= {"x", "y", "z"}:
        raise ValueError(f"grid axes must be named among x, y, z, got {list(grid.names)}")
    named = dict(zip(grid.names, grid.coordinates()))
    return tuple(named.get(name, 0.0) for name in ("x", "y", "z"))


__all__ = ["Field", "plane_wave", "poynting"]
