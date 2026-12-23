# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Thin elements that change the polarisation of light travelling along z.

Each one treats differently the parts of E along two perpendicular axes. Angles go
from x towards y, counterclockwise for who receives the light.
"""

import numpy as np
from numpy.typing import NDArray

from eigora.em.fields import Field


class Polariser:
    """
    Lets through the part of E along its axis, and absorbs the other one.

    Parameters
    ----------
    angle : float
        Of its axis, in radians.
    """

    def __init__(self, angle: float) -> None:
        self.angle = angle

    def transmit(self, field: Field) -> Field:
        """The wave just behind the polariser."""
        return _transmit(field, self.angle, across=0.0)


class WavePlate:
    """
    Slab of birefringent crystal: light goes slower when E is perpendicular to its
    fast axis, and that part comes out late.

    Parameters
    ----------
    delay : float
        Phase lag between the two parts, in radians: pi / 2 for a quarter-wave
        plate, pi for a half-wave plate.
    angle : float
        Of its fast axis, in radians.
    """

    def __init__(self, delay: float, angle: float) -> None:
        self.delay = delay
        self.angle = angle

    def transmit(self, field: Field) -> Field:
        """The wave just behind the plate."""
        return _transmit(field, self.angle, across=np.exp(1j * self.delay))


def _transmit(field: Field, angle: float, across: complex) -> Field:
    """Keep the part of E along the axis, and multiply by `across` the one perpendicular to it."""
    if field.values.ndim == field.grid.ndim:
        raise ValueError("a scalar wave has no polarisation: give one to plane_wave")
    # E_z is left out: it vanishes for light along z, the only one these elements describe.
    e_x, e_y, _ = field.values
    c, s = np.cos(angle), np.sin(angle)
    along, perpendicular = c * e_x + s * e_y, across * (c * e_y - s * e_x)
    values: NDArray[np.complex128] = np.stack(
        [c * along - s * perpendicular, s * along + c * perpendicular, np.zeros_like(along)]
    )
    return Field(values, field.grid, field.omega)


__all__ = ["Polariser", "WavePlate"]
