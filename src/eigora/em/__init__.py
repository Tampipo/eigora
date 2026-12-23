# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

from eigora.em.fields import Field, plane_wave, poynting
from eigora.em.propagation import (
    angular_spectrum,
    fraunhofer,
    fresnel,
    magnetic_field,
    propagate,
)
from eigora.em.apertures import Aperture, Slit, Slits, Stop
from eigora.em.optics import Image, Lens, OpticalBench
from eigora.em.sources import Currents, dipole

__all__ = [
    "Field",
    "plane_wave",
    "poynting",
    "angular_spectrum",
    "propagate",
    "magnetic_field",
    "fresnel",
    "fraunhofer",
    "Aperture",
    "Slit",
    "Slits",
    "Stop",
    "Lens",
    "OpticalBench",
    "Image",
    "Currents",
    "dipole",
]
