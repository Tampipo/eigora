# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Waves sent in vacuum by known currents.

Any distribution is a sum of small elements of current, wherever they are and
however they point, and the field is the sum of what each one sends. No direction
is special, unlike in `propagation`.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eigora.em.fields import Field, space_coordinates
from eigora.grids import GridND


@dataclass(frozen=True)
class Currents:
    """
    Small elements of current that oscillate at the same frequency.

    Attributes
    ----------
    positions : array (n, 3)
    elements : array (n, 3), complex
        Current density times volume, j dV, of each element. For a wire, it is
        the current times the length.
    omega : float
        Angular frequency.

    Example
    -------
    Two antennas half a wavelength apart, in phase:

    >>> pair = Currents([(-0.25, 0, 0), (0.25, 0, 0)], [(0, 1, 0), (0, 1, 0)], omega=2 * np.pi)
    """

    positions: NDArray[np.float64]
    elements: NDArray[np.complex128]
    omega: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "positions", np.asarray(self.positions, dtype=float))
        object.__setattr__(self, "elements", np.asarray(self.elements, dtype=complex))
        shape = self.positions.shape
        if len(shape) != 2 or shape[1] != 3 or self.elements.shape != shape:
            raise ValueError(
                f"positions and elements must both have shape (n, 3), got {shape} and {self.elements.shape}"
            )

    @classmethod
    def from_density(cls, density: Field) -> "Currents":
        """
        Currents of a density j sampled on a grid: a volume, a sheet or a wire,
        according to its number of axes.
        """
        if density.values.ndim == density.grid.ndim:
            raise ValueError("a current density needs its x, y and z components")
        positions = np.broadcast_arrays(*space_coordinates(density.grid))
        return cls(
            np.reshape(positions, (3, -1)).T,
            density.values.reshape(3, -1).T * density.grid.volume_element,
            density.omega,
        )

    def __add__(self, other: "Currents") -> "Currents":
        if other.omega != self.omega:
            raise ValueError(
                f"cannot add currents of different frequency ({self.omega} and {other.omega})"
            )
        return Currents(
            np.concatenate([self.positions, other.positions]),
            np.concatenate([self.elements, other.elements]),
            self.omega,
        )

    def fields(self, grid: GridND) -> tuple[Field, Field]:
        """Exact E and B on a grid."""
        electric, magnetic = self.fields_at(*np.broadcast_arrays(*space_coordinates(grid)))
        return Field(electric, grid, self.omega), Field(magnetic, grid, self.omega)

    def fields_at(
        self, x: ArrayLike, y: ArrayLike, z: ArrayLike
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        """
        Exact E and B at any points, x, y and z components first.

        With A the sum of j dV exp(ikR) / 4 pi R over the elements, R being the
        distance to each one,

            B = curl A,    E = i omega [A + grad(div A) / k^2]

        Both are infinite on an element itself, where the result is nan.
        """
        k = self.omega
        points = np.stack(np.broadcast_arrays(x, y, z)).astype(float)
        electric, magnetic = np.zeros((2, 3, points[0].size), dtype=complex)
        for element, gap, r in self._pairs(points):
            with np.errstate(divide="ignore", invalid="ignore"):
                direction, wave = gap / r, np.exp(1j * k * r) / (4 * np.pi * r)
                near = 1j / (k * r)  # small beyond a wavelength
                along = direction * np.sum(direction * element, axis=0)
                across = np.cross(direction, element, axis=0)
                electric += np.sum(
                    1j * k * wave * ((1 + near + near**2) * element - (1 + 3 * near + 3 * near**2) * along),
                    axis=1,
                )
                magnetic += np.sum(1j * k * wave * (1 + near) * across, axis=1)
        return electric.reshape(points.shape), magnetic.reshape(points.shape)

    def potential(self, grid: GridND) -> Field:
        """Exact vector potential A on a grid."""
        return Field(
            self.potential_at(*np.broadcast_arrays(*space_coordinates(grid))), grid, self.omega
        )

    def potential_at(self, x: ArrayLike, y: ArrayLike, z: ArrayLike) -> NDArray[np.complex128]:
        """
        Exact vector potential at any points, x, y and z components first.

        In the Lorenz gauge, where each element adds its own j dV exp(ikR) / 4 pi R:
        A points like the currents. E is -dA/dt less the gradient of the potential V
        of the charges, given by div A = i omega V.
        """
        points = np.stack(np.broadcast_arrays(x, y, z)).astype(float)
        total = np.zeros((3, points[0].size), dtype=complex)
        for element, _, r in self._pairs(points):
            with np.errstate(divide="ignore", invalid="ignore"):
                total += np.sum(np.exp(1j * self.omega * r) / (4 * np.pi * r) * element, axis=1)
        return total.reshape(points.shape)

    def _pairs(self, points: NDArray[np.float64]) -> Iterator[tuple[NDArray, NDArray, NDArray]]:
        """
        Elements, vectors from them to every point, and distances. The elements come
        in groups: many pairs at once for speed, but not all of them, for memory.
        """
        flat = points.reshape(3, 1, -1)
        n = len(self.positions)
        for some in np.array_split(np.arange(n), min(n, 1 + n * flat.shape[-1] // 100_000)):
            gap = flat - self.positions[some].T[..., None]
            yield self.elements[some].T[..., None], gap, np.sqrt(np.sum(gap**2, axis=0))

    def far_field(self, direction: ArrayLike) -> NDArray[np.complex128]:
        """
        Amplitude F of the wave far away: E = F exp(ikr) / r and B = direction x E.

        It is the Fourier transform of the currents, less its part along the
        direction. It holds for r much larger than the wavelength, the size L of
        the source and L^2 / wavelength. |F|^2 / 2 is the power per unit solid angle.

        Parameters
        ----------
        direction : array (3, ...)
            Unit vectors, x, y and z components first.
        """
        u = np.asarray(direction, dtype=float)
        if not np.allclose(np.linalg.norm(u, axis=0), 1):
            raise ValueError("directions must have length 1")
        phases = np.exp(-1j * self.omega * np.tensordot(self.positions, u, axes=1))
        transform = np.tensordot(self.elements.T, phases, axes=1)
        return 1j * self.omega / (4 * np.pi) * (transform - u * np.sum(u * transform, axis=0))

    def dipole_approximation(self) -> "Currents":
        """
        The whole source replaced by one electric dipole at its centre, of moment
        p = i / omega times the sum of j dV.

        It ignores the phase differences between the elements, so it needs a source
        much smaller than the wavelength, at any distance. It vanishes for a closed
        loop, whose wave comes from the next order, the magnetic dipole.
        """
        centre = np.average(self.positions, axis=0, weights=np.linalg.norm(self.elements, axis=1))
        return dipole(1j / self.omega * self.elements.sum(axis=0), self.omega, centre)


def dipole(moment: ArrayLike, omega: float, position: ArrayLike = (0, 0, 0)) -> Currents:
    """Oscillating electric dipole p: a single element of current, dp/dt = -i omega p."""
    return Currents([position], -1j * omega * np.asarray([moment]), omega)


__all__ = ["Currents", "dipole"]
