# Copyright (C) 2026 Tanguy Marsault - Eigora
# SPDX-License-Identifier: AGPL-3.0-or-later

import numpy as np
import pytest

from eigora.em import Field
from eigora.grids import GridND

OMEGA = 2 * np.pi
GRID = GridND.line(0.0, 2.0, 41, name="z")


def plane_wave(k: float = OMEGA) -> Field:
    return Field(np.exp(1j * k * GRID.x), GRID, OMEGA)


def test_a_positive_wavenumber_travels_towards_positive_z():
    # The e^{-i omega t} convention: cos(kz - omega t).
    t = 0.13
    np.testing.assert_allclose(plane_wave().at(t), np.cos(OMEGA * (GRID.x - t)), atol=1e-12)


def test_the_field_repeats_after_one_period():
    field = plane_wave()
    np.testing.assert_allclose(field.at(0.2), field.at(0.2 + field.period), atol=1e-12)


def test_intensity_is_the_time_average_of_the_squared_field():
    amplitudes = np.stack([np.exp(1j * GRID.x), 0.5j * np.exp(-2j * GRID.x), np.zeros(41)])
    field = Field(amplitudes, GRID, OMEGA)
    times = np.linspace(0.0, field.period, 64, endpoint=False)
    average = np.mean([np.sum(field.at(t) ** 2, axis=0) for t in times], axis=0)
    np.testing.assert_allclose(field.intensity(), average, atol=1e-12)


def test_two_fields_interfere_when_added():
    total = plane_wave(OMEGA) + plane_wave(-OMEGA)
    np.testing.assert_allclose(total.intensity(), 2 * np.cos(OMEGA * GRID.x) ** 2, atol=1e-12)


def test_fields_at_different_frequencies_do_not_add():
    with pytest.raises(ValueError, match="frequency"):
        plane_wave() + Field(np.ones(41, complex), GRID, 2 * OMEGA)


def test_fields_on_different_grids_do_not_add():
    other = GridND.line(0.0, 3.0, 41, name="z")
    with pytest.raises(ValueError, match="grid"):
        plane_wave() + Field(np.ones(41, complex), other, OMEGA)


def test_values_must_fit_the_grid():
    with pytest.raises(ValueError, match="grid"):
        Field(np.ones(40, complex), GRID, OMEGA)
