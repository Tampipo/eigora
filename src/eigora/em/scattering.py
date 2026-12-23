# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Light scattered by objects much smaller than the wavelength.

The incoming wave makes each object an oscillating dipole, p = alpha E, and the
scattered wave is what these dipoles send: a `Currents`, with its exact fields and
its far field.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from eigora.em.fields import check_wave
from eigora.em.sources import Currents


def scatter(
    positions: ArrayLike,
    polarisability: ArrayLike,
    omega: float,
    direction: ArrayLike = (0, 0, 1),
    polarisation: ArrayLike = (1, 0, 0),
) -> Currents:
    """
    Currents that a plane wave induces in small objects, source of the scattered wave.

    Each object only feels the incoming wave, not what the others scatter (single
    scattering). This needs weak scatterers, or few of them.

    Parameters
    ----------
    positions : array (n, 3)
    polarisability : complex, or one per object
        alpha in p = alpha E, a volume. No object scatters more than it receives,
        so |alpha| cannot exceed 6 pi / k^3, or 0.076 wavelength^3.
    omega : float
    direction, polarisation : (x, y, z)
        Of the incoming wave, as in `plane_wave`.

    Notes
    -----
    The scattering amplitude of an object, S in S exp(ikr) / r, is k^2 alpha / 4 pi.

    For a polarisation of length 1, the power sent per unit solid angle, divided by
    the incoming power per unit area, is |F|^2, F being the `far_field`: this is the
    differential cross section.
    """
    check_wave(direction, polarisation)
    positions = np.asarray(positions, dtype=float)
    phases = np.exp(1j * omega * positions @ np.asarray(direction))
    moments = np.multiply.outer(polarisability * phases, polarisation)
    return Currents(positions, -1j * omega * moments, omega)


def bound_electron(
    omega: ArrayLike, resonance: float, damping: float = 0.0, strength: float = 1.0
) -> NDArray[np.complex128]:
    """
    Polarisability of an electron held by a spring.

        alpha = strength / (resonance^2 - omega^2 - i damping omega)

    strength is q^2 / (epsilon_0 m). A resonance of 0 is a free electron. The
    damping is at least strength * omega^2 / 6 pi, what its own radiation costs.
    """
    return strength / (resonance**2 - np.square(omega) - 1j * damping * np.asarray(omega))


__all__ = ["bound_electron", "scatter"]
