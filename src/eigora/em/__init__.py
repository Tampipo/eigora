# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

from eigora.em.fields import LEFT, RIGHT, Field, plane_wave
from eigora.em.propagation import angular_spectrum, fraunhofer, fresnel, propagate
from eigora.em.apertures import Aperture, Slit, Slits, Stop
from eigora.em.optics import Image, Lens, OpticalBench

__all__ = [
    "Field",
    "LEFT",
    "RIGHT",
    "plane_wave",
    "angular_spectrum",
    "propagate",
    "fresnel",
    "fraunhofer",
    "Aperture",
    "Slit",
    "Slits",
    "Stop",
    "Lens",
    "OpticalBench",
    "Image",
]
