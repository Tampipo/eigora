# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Thin screens that let part of a wave through.
"""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from eigora.em.fields import Field
from eigora.grids import GridND


class Aperture(ABC):
    """
    Screen described by its transmission t(x, y): the wave just behind it is
    t times the wave just before.

    This ignores what the edges do to the wave, which is a good approximation
    for openings larger than the wavelength.
    """

    @abstractmethod
    def transmission(self, grid: GridND) -> NDArray[np.float64]:
        """t on a grid, 1 where the screen is open and 0 where it is opaque."""

    def transmit(self, field: Field) -> Field:
        """The wave just behind the screen."""
        return Field(self.transmission(field.grid) * field.values, field.grid, field.omega)

    def __add__(self, other: "Aperture") -> "CompositeAperture":
        return CompositeAperture(self, other)


class CompositeAperture(Aperture):
    """Two sets of openings, which must not overlap, in the same screen."""

    def __init__(self, a: Aperture, b: Aperture) -> None:
        self._a = a
        self._b = b

    def transmission(self, grid: GridND) -> NDArray[np.float64]:
        return self._a.transmission(grid) + self._b.transmission(grid)


class Slits(Aperture):
    """n identical slits, evenly spaced along x and infinite along y."""

    def __init__(self, n: int, width: float, spacing: float, x0: float = 0.0) -> None:
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        if width <= 0:
            raise ValueError(f"width must be positive, got {width}")
        if n > 1 and spacing < width:
            raise ValueError(f"slits of width {width} overlap when spaced by {spacing}")
        self.width = width
        self.centres = x0 + (np.arange(n) - (n - 1) / 2) * spacing

    def transmission(self, grid: GridND) -> NDArray[np.float64]:
        x = grid.coordinates()[grid.names.index("x")]
        dx = grid.axis("x").spacing
        return sum(_open_part(self.width / 2 - np.abs(x - centre), dx) for centre in self.centres)


class Slit(Slits):
    """A single slit."""

    def __init__(self, width: float, x0: float = 0.0) -> None:
        super().__init__(n=1, width=width, spacing=width, x0=x0)


class Stop(Aperture):
    """Round opening centred on the axis. On a grid with x alone, it is a slit."""

    def __init__(self, diameter: float) -> None:
        if diameter <= 0:
            raise ValueError(f"diameter must be positive, got {diameter}")
        self.diameter = diameter

    def transmission(self, grid: GridND) -> NDArray[np.float64]:
        r = np.sqrt(sum(x**2 for x in grid.coordinates()))
        return _open_part(self.diameter / 2 - r, max(grid.spacing))


def _open_part(depth: NDArray[np.float64], spacing: float) -> NDArray[np.float64]:
    """
    Fraction of each sample that is open, `depth` being its distance inside the
    edge. Without it a width would be rounded to a whole number of samples.
    """
    return np.clip(depth / spacing + 0.5, 0, 1)


__all__ = ["Aperture", "Slits", "Slit", "Stop"]
