# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Thin lenses, for waves close to the axis.
"""

import numpy as np

from eigora.em.apertures import Stop
from eigora.em.fields import Field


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


__all__ = ["Lens"]
