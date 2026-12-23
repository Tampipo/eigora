# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Thin lenses, and benches that put elements one after the other on the z axis.

Everything here holds for waves close to the axis.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eigora.em.apertures import Aperture, Stop
from eigora.em.fields import Field
from eigora.em.polarisation import Polariser, WavePlate
from eigora.em.propagation import fresnel
from eigora.grids import Axis, GridND


class Lens:
    """
    Thin lens: it delays the wave by the phase k (x^2 + y^2) / 2f, which turns a
    plane wave into one converging on the focus.

    Parameters
    ----------
    focal : float
        Focal length, negative for a diverging lens.
    diameter : float, optional
        Size of the glass. Nothing passes outside. Unlimited by default.
    """

    def __init__(self, focal: float, diameter: "float | None" = None) -> None:
        if focal == 0:
            raise ValueError("focal must not be 0")
        self.focal = focal
        self.stop = None if diameter is None else Stop(diameter)

    def transmit(self, field: Field) -> Field:
        """The wave just behind the lens."""
        grid, k = field.grid, field.omega
        if self.stop is not None:
            field = self.stop.transmit(field)
        for axis in grid.axes:
            edge = np.abs(axis.values).max()
            if self.stop is not None:
                edge = min(edge, self.stop.diameter / 2)
            # Past this spacing the phase turns by more than pi between samples.
            largest = np.pi * abs(self.focal) / (k * edge)
            if axis.spacing > largest:
                raise ValueError(
                    f"the lens needs samples closer than {largest:.3g} along {axis.name}, got "
                    f"{axis.spacing:.3g}: use more points, a longer focal length or a smaller diameter"
                )
        r_squared = sum(x**2 for x in grid.coordinates(sparse=True))
        return Field(field.values * np.exp(-1j * k * r_squared / (2 * self.focal)), grid, k)


class Image(NamedTuple):
    """Where the image forms, and its size relative to the object."""

    position: float
    magnification: float


class OpticalBench:
    """
    Elements placed on the z axis, lit from the plane z = 0.

    The same bench is followed in two ways: with rays, which say where the image
    is and how large, and with waves, which say what it looks like.

    Parameters
    ----------
    elements : list of (position, element)
        Lenses, apertures, polarisers and plates, in the order light meets them.

    Example
    -------
    >>> bench = OpticalBench([(75.0, Lens(50.0))])
    >>> bench.image()
    Image(position=225.0, magnification=-2.0)
    """

    def __init__(self, elements: "Sequence[tuple[float, Lens | Aperture | Polariser | WavePlate]]") -> None:
        positions = [position for position, _ in elements]
        if positions != sorted(positions) or min(positions, default=0) < 0:
            raise ValueError(f"elements must be in order along z, from z = 0, got {positions}")
        self.elements = tuple(elements)

    def propagate(self, field: Field, distance: "float | Axis") -> Field:
        """
        The wave at a distance from z = 0, starting from `field` on that plane.

        An axis of distances gives the map along the bench, as `fresnel` does. On
        an element, the wave is the one just behind it.
        """
        distances = distance.values if isinstance(distance, Axis) else np.array([distance])
        _check_forwards(distances)
        # The wave just behind each element met so far, with its position.
        stages = [(0.0, field)]
        for position, element in self.elements:
            if position <= distances.max():
                start, wave = stages[-1]
                stages.append((position, element.transmit(fresnel(wave, position - start))))

        def at(z):
            start, wave = next(stage for stage in reversed(stages) if stage[0] <= z)
            return fresnel(wave, z - start).values

        if isinstance(distance, Axis):
            region = GridND((*field.grid.axes, distance))
            return Field(np.stack([at(z) for z in distances], axis=-1), region, field.omega)
        return Field(at(distance), field.grid, field.omega)

    def ray_matrix(self, distance: float) -> NDArray[np.float64]:
        """
        Matrix taking (height, slope) of a ray at z = 0 to its values at a distance.

        Free space adds slope * length to the height, a lens adds -height / focal
        to the slope.
        """
        matrix, reached = np.eye(2), 0.0
        for position, element in self.elements:
            if position <= distance:
                matrix = [[1, position - reached], [0, 1]] @ matrix
                reached = position
                if isinstance(element, Lens):
                    matrix = [[1, 0], [-1 / element.focal, 1]] @ matrix
        return [[1, distance - reached], [0, 1]] @ matrix

    def trace(self, height: ArrayLike, slope: ArrayLike, distance: ArrayLike) -> NDArray[np.float64]:
        """
        Heights of rays at a distance, from their height and slope at z = 0.

        With several rays and several distances, the result has the rays first.
        Apertures do not stop the rays.
        """
        distances = np.atleast_1d(distance)
        _check_forwards(distances)
        height, slope = np.broadcast_arrays(height, slope)
        rows = np.array([self.ray_matrix(z)[0] for z in distances])
        heights = np.multiply.outer(height, rows[:, 0]) + np.multiply.outer(slope, rows[:, 1])
        return heights if np.ndim(distance) else heights[..., 0]

    def image(self) -> Image:
        """
        Image of the plane z = 0 formed by the whole bench.

        It is virtual when its position is before the last element: light then
        seems to come from there. An object in the focal plane has its image at
        infinity.
        """
        last = self.elements[-1][0] if self.elements else 0.0
        (a, b), (c, d) = self.ray_matrix(last)
        if d == 0:
            return Image(np.inf, np.inf)
        # All the rays of a point meet where the height no longer depends on the slope.
        return Image(float(last - b / d), float(a - b / d * c))


def _check_forwards(distances: NDArray[np.float64]) -> None:
    if distances.min() < 0:
        raise ValueError(f"distance must not be negative, got {distances.min()}")


__all__ = ["Image", "Lens", "OpticalBench"]
